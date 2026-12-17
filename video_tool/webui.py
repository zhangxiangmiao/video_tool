# -*- coding: utf-8 -*-
"""本地网页界面后端：零第三方依赖，仅用标准库 http.server。

只监听 127.0.0.1，不需要 tkinter，因此精简版 / 嵌入式 Python 也能提供图形界面。
前端页面位于 video_tool/web/index.html。

网页模式的行为约定（与命令行模式相互独立）：
  - 抽帧支持「每秒 N 张」与「每 N 秒一张」两种模式，N 支持小数（默认每秒 1 张 / jpg）；
  - 静止检测强制默认启用（8 帧快速采样），网页里完全不显示该项；
  - 输出保持视频原始分辨率；自动标注不生成 labels/，但手动标注写入 labels/，
    且抽帧不会删除已有 labels/（避免覆盖人工成果）；
  - 同步清理的路径由「输出文件夹」自动推导，且固定为彻底删除；
  - 人工复核为「单张大图 + 翻页 + 快捷删除」；在线标注按 labelImg 习惯，
    标签存 labels/<name>.txt（YOLO 格式），改动自动保存（auto 日志节流）；
    空标签 = 负样本，可一键批量写入空 txt；
  - 任务支持暂停 / 恢复 / 停止；表单与进度写入 .webui_state.json，
    关闭网页或重启服务后自动恢复；断点一律按本地文件校验（视频/图片
    被删、被替换时自动回退或失效），抽帧可从上次中断的视频/帧继续；
  - 类别名自动读取：ONNX 内置 names / 模型同目录 txt / 界面指定文件，
    /api/model-info 与 /api/classes 返回统一类别配色，画框按类别分色加粗；
  - /api/state 附带整机 CPU、内存与本进程内存占用（纯标准库采集）；
  - 允许跨域（CORS），使页面即使从其它本地端口/静态预览打开也能自动连上后端。
"""
from __future__ import annotations

import json
import os
import string
import tempfile
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

from . import annotator
from .cleaner import CleanConfig, apply as clean_apply, scan as clean_scan
from .detector import hex_for_cls, parse_names
from .processor import ExtractConfig, reconcile_checkpoint, run_extract
from .sysmon import SYSMON
from .utils import IMAGE_EXTS, VIDEO_EXTS, list_videos

APP_VERSION = "1.15.7"  # 供安装器 / 启动器识别并停止旧版本服务

HTML_FILE = Path(__file__).parent / "web" / "index.html"
DEFAULT_PORT = 8765
PORT_PROBE_RANGE = 10          # 与 launch() 的端口递增范围一致，供前端自动发现
PERSIST_FILE = Path(__file__).resolve().parent.parent / ".webui_state.json"
_AUTO_LOG_AT = [0.0]            # 自动保存日志节流时间戳（避免刷屏）
_PERSIST_ON = [False]           # 仅正式服务（launch）启用磁盘持久化，自测不落盘
_PERSIST_AT = [0.0]

# 表单默认值：抽帧每秒 1 张 / jpg，默认包含子文件夹
# v1.4.12：模型默认留空（仅抽帧），需要检测时再手动指定模型文件。
DEFAULT_CONFIG = {
    # v1.4.12：模型默认为空 = 仅抽帧，需检测时再手动指定
    "input": "", "output": "", "model": "", "classes": "",
    "frame_mode": "fps",                     # fps=每秒 N 张 | seconds=每 N 秒一张
    "frame_value": 1, "ext": ".jpg", "recursive": True,
    "export_infer_txt": True,               # v1.4.13 推理结果写 infer_label/（默认开启）
    "conf": 0.25, "iou": 0.45, "gpu": False, "cpu_limit": 60,
}
PATH_KEYS = ("input", "output", "model", "classes")


class PauseGate:
    """网页任务的暂停门：暂停时 wait() 阻塞，恢复或停止后返回。"""

    def __init__(self, state: "AppState"):
        self.state = state

    def wait(self) -> None:
        while self.state.paused and not self.state.stop_event.is_set():
            time.sleep(0.15)


class AppState:
    """供后台任务与 HTTP 轮询共享的状态。"""

    def __init__(self):
        self.lock = threading.RLock()
        self.logs: list[str] = []
        self.progress = 0.0
        self.status = "就绪"
        self.busy = False
        self.paused = False
        self.stop_event = threading.Event()
        self.gate = PauseGate(self)
        self.plan: dict | None = None
        self.stats: dict | None = None
        self.config: dict = dict(DEFAULT_CONFIG)
        self.task_kind = ""            # extract | clean
        self.task_data: dict | None = None
        self.checkpoint: dict | None = None
        self.checkpoint_note = ""      # 断点按本地文件校验后的说明
        self.resumable = False         # 存在未完成的抽帧断点
        self.started_at = 0.0         # 本次任务开始时间（用于显示耗时）
        self.elapsed = 0.0            # 最近一次任务耗时（秒）
        self.clean_stats: dict | None = None   # 复核清理：原有 / 保留 / 删除

    def log(self, msg: str) -> None:
        with self.lock:
            self.logs.append(str(msg))
        _persist_throttled()

    def on_progress(self, ratio: float, msg: str) -> None:
        with self.lock:
            self.progress = max(0.0, min(1.0, float(ratio)))
            self.status = str(msg)
        _persist_throttled()

    def on_live_stats(self, d: dict) -> None:
        """v1.3：抽帧过程中由 processor 实时回写的统计。

        直接写进 self.stats，/api/state 的每次轮询（500ms）都会带上最新值，
        因此「本次处理结果」里的视频总数 / 已处理 / 静止跳过 / 保存图片 /
        检测框在处理过程中就能逐项实时变化，而不是等任务结束才一次性出现。
        """
        with self.lock:
            self.stats = dict(d)

    def snapshot(self, since: int = 0) -> dict:
        with self.lock:
            return {
                "logs": self.logs[since:],
                "total": len(self.logs),
                "progress": self.progress,
                "status": self.status,
                "busy": self.busy,
                "paused": self.paused,
                "task_kind": self.task_kind,
                "resumable": self.resumable,
                "checkpoint": self.checkpoint,
                "checkpoint_note": self.checkpoint_note,
                "config": dict(self.config),
                "plan": _plan_brief(self.plan),
                "clean_stats": self.clean_stats,
                "stats": self.stats,
                "elapsed": (max(0.0, time.time() - self.started_at)
                            if (self.busy and self.started_at) else self.elapsed),
                "metrics": SYSMON.sample(),
            }

    def reset(self, task_kind: str = "", task_data: dict | None = None) -> None:
        with self.lock:
            self.logs = []
            self.progress = 0.0
            self.status = "运行中"
            self.busy = True
            self.paused = False
            self.plan = None
            self.stats = None
            self.task_kind = task_kind
            self.task_data = task_data
            self.started_at = time.time()
            self.elapsed = 0.0
        self.stop_event.clear()
        _persist(force=True)

    def finish(self, status: str = "完成", **extra) -> None:
        with self.lock:
            self.busy = False
            self.paused = False
            self.status = status
            self.progress = 1.0
            if self.started_at:
                self.elapsed = max(0.0, time.time() - self.started_at)
                self.started_at = 0.0
            for k, v in extra.items():
                setattr(self, k, v)
        _persist(force=True)


STATE = AppState()


# ---------------------------------------------------------------- 持久化
def _persist(force: bool = False) -> None:
    """把表单 / 日志 / 进度 / 断点写入磁盘（节流 1.5 秒，关键节点强制写）。"""
    if not _PERSIST_ON[0]:
        return
    now = time.time()
    if not force and now - _PERSIST_AT[0] < 1.5:
        return
    _PERSIST_AT[0] = now
    with STATE.lock:
        data = {
            "config": STATE.config,
            "logs": STATE.logs[-300:],
            "progress": STATE.progress,
            "status": STATE.status,
            "stats": STATE.stats,
            "plan": _plan_brief(STATE.plan),
            "clean_stats": STATE.clean_stats,
            "task_kind": STATE.task_kind,
            "task_data": STATE.task_data,
            "checkpoint": STATE.checkpoint,
            "resumable": STATE.resumable,
            "elapsed": STATE.elapsed,
            "saved_at": now,
        }
    try:
        tmp = PERSIST_FILE.with_name(PERSIST_FILE.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(PERSIST_FILE)
    except Exception:
        pass


def _persist_throttled() -> None:
    _persist(False)


def _load_persist() -> None:
    """服务启动时恢复上次的路径设置、日志、进度与抽帧断点。"""
    if not PERSIST_FILE.is_file():
        return
    try:
        d = json.loads(PERSIST_FILE.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(d, dict):
        return
    with STATE.lock:
        cfg = dict(DEFAULT_CONFIG)
        for k, v in (d.get("config") or {}).items():
            if k in DEFAULT_CONFIG:
                cfg[k] = v
        # v1.4.12：模型改为可选。旧版本默认写入过开发机路径（如 D:\video_cross\907.onnx），
        # 换机或升级后该文件并不存在；这里静默清空，避免界面自动勾选检测后一点就报错。
        m = str(cfg.get("model") or "").strip()
        if m and not Path(m).is_file():
            cfg["model"] = ""
        STATE.config = cfg
        STATE.logs = [str(x) for x in (d.get("logs") or [])][-300:]
        STATE.progress = float(d.get("progress") or 0.0)
        STATE.status = str(d.get("status") or "就绪")
        STATE.stats = d.get("stats")
        STATE.plan = d.get("plan")
        STATE.clean_stats = d.get("clean_stats") or _plan_brief(STATE.plan)
        STATE.task_kind = str(d.get("task_kind") or "")
        STATE.task_data = d.get("task_data")
        STATE.checkpoint = d.get("checkpoint")
        STATE.elapsed = float(d.get("elapsed") or 0.0)
        STATE.started_at = 0.0
        STATE.busy = False             # 进程已重启，后台任务不再存在
        STATE.paused = False
        cp0 = STATE.checkpoint
        kind = STATE.task_kind
        td = STATE.task_data
    # 服务启动时一律按本地文件校验断点：文件被删/被替换时自动回退或失效
    if cp0 and kind == TASK_EXTRACT:
        cp1, note = _checkpoint_reconcile(cp0, td or dict(STATE.config))
        with STATE.lock:
            STATE.checkpoint = cp1
            STATE.checkpoint_note = note
            STATE.resumable = bool(cp1)
            if cp1:
                STATE.status = ("上次抽帧未完成：视频 %s/%s · 已导出 %s 张，可一键继续"
                                % (cp1.get("video_index"), cp1.get("videos_total"),
                                   cp1.get("frames_saved")))
            else:
                STATE.status = "上次断点已失效：" + _short(note, 60)
    else:
        with STATE.lock:
            STATE.resumable = False
            STATE.checkpoint_note = ""
    STATE.log(LOG_SEP)
    STATE.log("已恢复上次的设置与运行进度（关闭网页无需重新选择路径）")
    with STATE.lock:
        note = STATE.checkpoint_note
        resumable = STATE.resumable
    if note:
        STATE.log("[断点校验] " + note)
    if resumable:
        STATE.log("检测到未完成的抽帧断点，点击「继续处理」可从上次位置接着跑")
    elif cp0 and kind == TASK_EXTRACT:
        STATE.log("上次断点已失效，点击「开始处理」将从头开始")


# ---------------------------------------------------------------- 配置
def _num(v, default, cast=float):
    try:
        return cast(v)
    except Exception:
        return default


def _fps(v, default: float = 1.0) -> float:
    """网页模式下抽帧频率支持小数（如 0.5 张/秒），默认 1 张/秒。

    processor._frame_step 以 float 计算帧间隔，因此这里保留小数，不再取整。
    """
    try:
        n = float(v)
    except Exception:
        n = default
    if not (n > 0):                              # 排除 0 / 负数 / NaN
        n = default
    return min(1000.0, n)                        # 上限保护，避免异常大值


def _frame_mode(v) -> str:
    """抽帧模式：fps=每秒 N 张（默认）| seconds=每 N 秒一张。"""
    s = str(v or "").strip().lower()
    return s if s in ("fps", "seconds") else "fps"


def _frame_desc_mv(mode, value) -> str:
    """把「模式 + 数值」转成可读描述。"""
    v = _fps(value, 1.0)
    txt = ("%g" % v)
    if _frame_mode(mode) == "seconds":
        return "每 %s 秒一张" % txt
    return "每秒 %s 张" % txt


def _frame_desc(data: dict) -> str:
    """把抽帧设置转成可读描述，用于日志与进度说明。"""
    return _frame_desc_mv(data.get("frame_mode"), data.get("frame_value"))


def _extract_cfg(data: dict) -> ExtractConfig:
    ext = str(data.get("ext") or ".jpg")
    return ExtractConfig(
        input_dir=data.get("input", ""),
        output_dir=data.get("output", ""),
        model_path=data.get("model", ""),
        classes_file=data.get("classes", ""),
        conf=_num(data.get("conf"), 0.25),
        iou=_num(data.get("iou"), 0.45),
        use_cuda=bool(data.get("gpu", False)),
        cpu_limit=_num(data.get("cpu_limit"), 60.0),
        frame_mode=_frame_mode(data.get("frame_mode")),   # fps | seconds
        frame_value=_fps(data.get("frame_value"), 1.0),
        static_check=True,                    # 强制默认启用，忽略前端传值
        static_threshold=2.0,                    # 内置默认，不暴露给界面
        static_change_ratio=0.10,
        static_samples=8,                        # 少采样 = 更快
        image_ext=ext if ext.startswith(".") else ".jpg",
        jpeg_quality=95,
        export_txt=False,                        # 自动标注不写 labels（人工标注另存于 labels/）
        infer_labels_folder="infer_label",       # v1.4.13 推理结果独立目录
        export_infer_txt=bool(data.get("export_infer_txt", True)),
        recursive=bool(data.get("recursive", True)),
    )


def _short(s: str, n: int = 46) -> str:
    s = str(s or "")
    return s if len(s) <= n else s[:n] + "…"


def _read_lines(p: Path) -> list[str]:
    try:
        return [n for n in (ln.strip() for ln in
                            p.read_text(encoding="utf-8").splitlines()) if n]
    except Exception:
        return []


def _model_classes(data: dict) -> list[str]:
    """在线标注的类别兜底：指定 classes 文件 > 模型同目录 txt > ONNX 内置 names。

    只在 <output>/labels/classes.txt 不存在时生效，绝不覆盖用户已有的类别表。
    """
    cf = str(data.get("classes") or "").strip()
    if cf:
        got = _read_lines(Path(cf))
        if got:
            return got
    mp = str(data.get("model") or "").strip()
    if not mp:
        return []
    p = Path(mp)
    for c in (p.parent / "class_names.txt", p.parent / "classes.txt"):
        got = _read_lines(c)
        if got:
            return got
    if p.is_file() and p.suffix.lower() == ".onnx":
        try:
            names = _model_info(p).get("names") or []
            if names:
                return [str(n) for n in names]
        except Exception:
            pass
    return []


def _checkpoint_reconcile(cp: dict | None, data: dict | None) -> tuple[dict | None, str]:
    """用本地文件校验断点（服务启动恢复 / 点击继续时调用）。"""
    if not cp:
        return None, ""
    d = dict(data or STATE.task_data or STATE.config or {})
    try:
        cfg = _extract_cfg(d)
        inp = str(cfg.input_dir or "")
        videos = (list_videos(Path(inp), recursive=cfg.recursive)
                  if inp and Path(inp).is_dir() else [])
        return reconcile_checkpoint(cp, cfg, videos)
    except Exception as e:
        return None, f"断点校验失败：{e}"


def _clean_cfg(data: dict) -> CleanConfig:
    """网页模式：路径由输出文件夹自动推导，处理方式固定为彻底删除。"""
    out = str(data.get("output") or "").strip()
    labeled = str(data.get("labeled") or "").strip()   # 兼容旧前端，正常流程不用
    images = str(data.get("images") or "").strip()
    if out:
        labeled = str(Path(out) / "labeled")
        images = str(Path(out) / "images")
    return CleanConfig(
        labeled_dir=labeled,
        images_dir=images,
        mode="delete",
        backup_root="",
        also_remove_orphan_labels=False,
    )


def _plan_dict(plan, cfg: CleanConfig | None = None) -> dict:
    d = {
        "to_remove": [str(f) for f in plan.to_remove],
        "kept": [str(f) for f in plan.kept],
        "orphan_labeled": [str(f) for f in plan.orphan_labeled],
        "labeled_count": plan.labeled_count,
        "images_count": plan.images_count,
        "summary": plan.summary,
    }
    if cfg is not None:
        d["labeled"] = cfg.labeled_dir
        d["images"] = cfg.images_dir
    return d


def _plan_brief(p) -> dict | None:
    """只保留统计数字：避免把几万条路径塞进 /api/state 轮询响应与持久化文件。

    同时兼容「完整 plan」与「已经是 brief」两种输入（持久化恢复时是后者）。
    """
    if not p:
        return None

    def _n(v, default=0):
        try:
            return int(v)
        except Exception:
            return default

    kept, removed = p.get("kept"), p.get("removed")
    if removed is None:
        removed = p.get("to_remove")      # 完整 plan 里叫 to_remove（列表）
    if isinstance(kept, (list, tuple)):
        kept = len(kept)
    if isinstance(removed, (list, tuple)):
        removed = len(removed)
    return {
        "total": _n(p.get("total"), _n(p.get("images_count"), 0)),
        "kept": _n(kept, 0),
        "removed": _n(removed, 0),
        "labeled": _n(p.get("labeled"), _n(p.get("labeled_count"), 0)),
        "summary": str(p.get("summary") or ""),
    }


def _validate_extract(data: dict) -> str | None:
    if not data.get("input") or not Path(data["input"]).is_dir():
        return "视频文件夹无效"
    if not data.get("output"):
        return "请填写输出文件夹"
    if data.get("model") and not Path(data["model"]).is_file():
        return "模型文件不存在（留空则仅抽帧）"
    return None


def _validate_clean(data: dict) -> str | None:
    cfg = _clean_cfg(data)
    if not cfg.labeled_dir or not Path(cfg.labeled_dir).is_dir():
        return "未找到 labeled 文件夹，请先设置输出文件夹并完成抽帧"
    if not cfg.images_dir or not Path(cfg.images_dir).is_dir():
        return "未找到 images 文件夹，请先设置输出文件夹并完成抽帧"
    if Path(cfg.labeled_dir).resolve() == Path(cfg.images_dir).resolve():
        return "两个文件夹不能是同一个目录"
    return None


def _stats_dict(stats) -> dict:
    return {
        "videos_total": stats.videos_total,
        "videos_processed": stats.videos_processed,
        "videos_static_skipped": stats.videos_static_skipped,
        "videos_failed": stats.videos_failed,
        "frames_saved": stats.frames_saved,
        "boxes_total": stats.boxes_total,
        "summary": stats.summary,
    }


def _on_checkpoint(st: dict) -> None:
    """抽帧每帧上报的断点，写盘由 _persist 节流。"""
    with STATE.lock:
        STATE.checkpoint = dict(st)
        STATE.task_kind = TASK_EXTRACT
        STATE.resumable = True
        STATE.checkpoint_note = ""     # 运行中由实时进度覆盖，旧校验说明不再适用
    _persist_throttled()


# ---------------------------------------------------------------- 后台任务
LOG_SEP = "=" * 46                 # 任务段落分隔线
TASK_EXTRACT = "extract"
TASK_CLEAN = "clean"


def _start_worker(fn) -> None:
    """统一启动后台任务线程（daemon，避免阻塞 HTTP 轮询）。"""
    threading.Thread(target=fn, daemon=True).start()


def _run_extract_async(data: dict, resume: bool = False) -> None:
    STATE.reset(task_kind=TASK_EXTRACT, task_data=data)
    # v1.3：任务一开始就给出全 0 的实时统计，结果卡片立即可见并逐项递增
    STATE.on_live_stats({
        "videos_total": 0, "videos_processed": 0,
        "videos_static_skipped": 0, "videos_failed": 0,
        "frames_saved": 0, "boxes_total": 0, "summary": "",
    })
    cp = None
    if resume:
        with STATE.lock:
            cp = dict(STATE.checkpoint) if STATE.checkpoint else None
            td = STATE.task_data or dict(STATE.config)
        if cp:
            # 点「继续」时再校验一次：网页开着期间用户也可能删了文件
            cp, note = _checkpoint_reconcile(cp, td)
            with STATE.lock:
                STATE.checkpoint = cp
                STATE.checkpoint_note = note
                STATE.resumable = bool(cp)
            if note:
                STATE.log("[断点校验] " + note)
            if not cp:
                STATE.log("[断点校验] 断点已失效，改为从头处理")
    # v1.4.12：断点里带着上次的抽帧设置，续跑时沿用同一步长，
    # 避免同一个视频里前半段每秒 1 张、后半段每 2 秒一张这种密度突变。
    if cp and ("frame_mode" in cp or "frame_value" in cp):
        cur_m = _frame_mode(data.get("frame_mode"))
        cur_v = _fps(data.get("frame_value"), 1.0)
        old_m = _frame_mode(cp.get("frame_mode") or cur_m)
        old_v = _fps(cp.get("frame_value"), cur_v)
        if old_m != cur_m or abs(old_v - cur_v) > 1e-9:
            data = dict(data)
            data["frame_mode"], data["frame_value"] = old_m, old_v
            with STATE.lock:
                STATE.task_data = data
            STATE.log("[断点续跑] 沿用上次的抽帧设置：%s（界面当前为 %s；"
                      "想改用新设置请点「从头开始」重新处理）"
                      % (_frame_desc(data), _frame_desc_mv(cur_m, cur_v)))
    STATE.log(LOG_SEP)
    if cp:
        STATE.log("断点续跑：第 %s/%s 个视频，第 %s 帧，已导出 %s 张"
                  % (cp.get("video_index"), cp.get("videos_total"),
                     cp.get("frame_index"), cp.get("frames_saved")))
        STATE.log("开始：视频抽帧 & 自动标注（从上次进度继续 / %s / 原分辨率 / 保留已有 labels）"
                  % _frame_desc(data))
    else:
        with STATE.lock:
            STATE.checkpoint = None
            STATE.resumable = False
        STATE.log("开始：视频抽帧 & 自动标注（%s / 原分辨率 / 保留已有 labels）"
                  % _frame_desc(data))

    def work():
        try:
            cfg = _extract_cfg(data)
            stats = run_extract(
                cfg, log=STATE.log, progress=STATE.on_progress,
                stop_event=STATE.stop_event, pause_gate=STATE.gate,
                checkpoint=_on_checkpoint, resume=cp,
                stats_cb=STATE.on_live_stats,      # v1.3 实时统计
            )
            stopped = STATE.stop_event.is_set()
            if not stopped:
                # 正常跑完才清除断点；被用户停止时保留，以便下次继续
                with STATE.lock:
                    STATE.checkpoint = None
                    STATE.resumable = False
            STATE.finish(status=(stats.summary if not stopped else "已停止（进度已保存，可继续）"),
                         stats=_stats_dict(stats))
            # v1.4.15：抽帧完成后 infer_label/ 已更新，令类别检索缓存失效
            _invalidate_label_usage(str(data.get("output") or ""))
            STATE.log("任务结束。")
        except Exception as e:
            STATE.log("[错误] " + str(e))
            STATE.log(traceback.format_exc())
            STATE.finish(status="出错：" + str(e))
    _start_worker(work)


def _clean_scan(data: dict) -> dict:
    cfg = _clean_cfg(data)
    plan = clean_scan(cfg)
    d = _plan_dict(plan, cfg)
    STATE.plan = d
    STATE.clean_stats = _plan_brief(d)
    STATE.log(LOG_SEP)
    STATE.log("扫描完成：" + plan.summary)
    _persist(force=True)
    return d


def _run_clean_async(data: dict) -> None:
    STATE.reset(task_kind=TASK_CLEAN, task_data=data)

    def work():
        try:
            cfg = _clean_cfg(data)
            plan = clean_scan(cfg)   # 执行前重新扫描，避免预览后文件被改动
            STATE.plan = _plan_dict(plan, cfg)
            STATE.log(LOG_SEP)
            STATE.log("开始同步清理：彻底删除失去对应关系的原图（不可恢复）")
            STATE.log("重新扫描：" + plan.summary)
            if not plan.to_remove:
                STATE.finish(status="无需清理，两个文件夹已一一对应",
                             plan=_plan_dict(plan, cfg),
                             clean_stats=_plan_brief(_plan_dict(plan, cfg)))
                return
            stats = clean_apply(plan, cfg, log=STATE.log, pause_gate=STATE.gate)
            after = clean_scan(cfg)
            STATE.finish(
                status=f"清理完成：彻底删除 {stats['removed']} 张，保留 {len(plan.kept)} 张",
                plan=_plan_dict(after, cfg),
                clean_stats={
                    "total": plan.images_count,
                    "kept": len(plan.kept),
                    "removed": stats["removed"],
                    "labeled": after.labeled_count,
                },
            )
            _invalidate_review_index(str(data.get("output") or ""))
            _invalidate_label_usage(str(data.get("output") or ""))
            STATE.log("任务结束。")
        except Exception as e:
            STATE.log("[错误] " + str(e))
            STATE.log(traceback.format_exc())
            STATE.finish(status="出错：" + str(e))
    _start_worker(work)


def _list_dirs(path: str, kind: str = "") -> dict:
    """目录浏览数据（给前端的文件夹选择器用）。

    kind='video' 时文件列表只返回视频（VIDEO_EXTS），不显示模型 / 标签等其它文件；
    默认仍返回模型 / 类别名文件，供模型、类别输入框使用。
    """
    if not path:
        if os.name == "nt":
            drives = [f"{d}:\\" for d in string.ascii_uppercase
                      if Path(f"{d}:\\").exists()]
            return {"current": "", "parent": "", "dirs": drives, "files": []}
        return {"current": "/", "parent": "", "dirs": ["/", str(Path.home())], "files": []}

    p = Path(path)
    parent = str(p.parent) if p.parent != p else ""
    if not p.is_dir():
        return {"current": str(p), "parent": parent, "dirs": [], "files": [],
                "error": "目录不存在或无法访问"}
    dirs, files = [], []
    exts = VIDEO_EXTS if kind == "video" else {".pt", ".onnx", ".engine", ".txt"}
    try:
        for c in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            if c.name.startswith("."):
                continue
            if c.is_dir():
                dirs.append(str(c))
            elif c.suffix.lower() in exts:
                files.append(str(c))
    except Exception as e:
        return {"current": str(p), "parent": parent, "dirs": [], "files": [], "error": str(e)}
    return {"current": str(p), "parent": parent, "dirs": dirs, "files": files}


_MODEL_INFO_CACHE: dict[str, tuple[float, int, dict]] = {}


def _model_info(p: Path) -> dict:
    """只读探测模型类别名：ONNX 优先读 metadata 里的 names，附带类别数与输入尺寸。"""
    st = p.stat()
    hit = _MODEL_INFO_CACHE.get(str(p))
    if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
        return hit[2]
    info: dict = {"model": p.name, "names": [], "num_classes": None,
                  "imgsz": None, "source": "none"}
    if p.suffix.lower() != ".onnx":
        info["error"] = "仅 .onnx 模型可自动读取类别名"
    else:
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            meta = sess.get_modelmeta().custom_metadata_map or {}
            names_map = parse_names(meta.get("names"))
            if names_map:
                info["names"] = [names_map[i] for i in sorted(names_map)]
                info["num_classes"] = len(names_map)
                info["source"] = "onnx-metadata"
            out = sess.get_outputs()[0]
            shape = list(out.shape)
            if info["num_classes"] is None and len(shape) == 3 \
                    and isinstance(shape[1], int) and shape[1] > 5:
                info["num_classes"] = int(shape[1]) - 4   # [1, 4+nc, N]
                info["source"] = "onnx-shape"
            inp = sess.get_inputs()[0]
            ish = list(inp.shape)
            if len(ish) > 3 and isinstance(ish[2], int) and isinstance(ish[3], int):
                info["imgsz"] = [int(ish[2]), int(ish[3])]
        except Exception as e:
            info["error"] = str(e)
    _MODEL_INFO_CACHE[str(p)] = (st.st_mtime, st.st_size, info)
    return info


# ---------------------------------------------------------------- 大数据性能
# 图片字节 LRU 缓存：来回翻页 / 待删除列表点选时不重复读盘（上限 48MB）
from collections import OrderedDict

_FILE_CACHE: "OrderedDict[str, tuple]" = OrderedDict()
_FILE_CACHE_LOCK = threading.Lock()
_FILE_CACHE_BYTES = [0]
_FILE_CACHE_MAX = 48 * 1024 * 1024

# 标注统计缓存：两次 scandir 即可，1.5 秒内不重复扫盘
_ANNO_STATS_CACHE: dict[str, tuple[float, dict]] = {}

# v1.4.14 标签检索缓存；v1.4.15 起按 source 分桶：
#   source=infer（默认）扫 infer_label/*.txt（推理结果）
#   source=anno         扫 labels/*.txt（人工标注，v1.4.14 原行为）
_LABEL_USAGE_CACHE: dict[str, tuple[float, dict]] = {}
_LABEL_USAGE_TTL = 2.0


def _label_usage(output: str, source: str = "infer") -> dict:
    """带缓存的类别使用聚合；source=infer 按推理结果，anno 按人工标注。

    fallback 与 /api/classes 一致（界面类别文件 > 模型同目录 > ONNX names）。
    """
    source = source if source in ("infer", "anno") else "infer"
    key = (str(Path(output).resolve()) if output else "") + "|" + source
    now = time.time()
    hit = _LABEL_USAGE_CACHE.get(key)
    if hit and now - hit[0] < _LABEL_USAGE_TTL:
        return hit[1]
    with STATE.lock:
        cfg = dict(STATE.config)
    fb = _model_classes(cfg)
    d = (annotator.infer_label_usage(output, fb) if source == "infer"
         else annotator.label_usage(output, fb))
    _LABEL_USAGE_CACHE[key] = (now, d)
    if len(_LABEL_USAGE_CACHE) > 32:
        for k in list(_LABEL_USAGE_CACHE)[:8]:
            _LABEL_USAGE_CACHE.pop(k, None)
    return d


def _invalidate_label_usage(output: str = "") -> None:
    if not output:
        _LABEL_USAGE_CACHE.clear()
        return
    try:
        key = str(Path(output).resolve())
        _LABEL_USAGE_CACHE.pop(key, None)              # v1.4.14 旧键兜底
        _LABEL_USAGE_CACHE.pop(key + "|infer", None)
        _LABEL_USAGE_CACHE.pop(key + "|anno", None)
    except Exception:
        pass


def _anno_stats(output: str) -> dict:
    """在线标注统计：图片总数 / 已标注 / 待标注 / 负样本（空标签）/ 进度。

    用 os.scandir + DirEntry.stat() 缓存，不做逐文件 read_text，
    几万张图片也能在毫秒级返回，完全不阻塞页面轮询。
    """
    import os
    key = str(Path(output).resolve()) if output else ""
    now = time.time()
    hit = _ANNO_STATS_CACHE.get(key)
    if hit and now - hit[0] < 1.5:
        return hit[1]
    root = Path(output) if output else Path("")
    total = 0
    try:
        with os.scandir(root / "images") as it:
            total = sum(1 for e in it if e.is_file()
                        and not e.name.startswith(".")
                        and Path(e.name).suffix.lower() in IMAGE_EXTS)
    except Exception:
        total = 0
    annotated, negative = 0, 0
    try:
        with os.scandir(root / "labels") as it:
            for e in it:
                if not e.is_file() or not e.name.lower().endswith(".txt"):
                    continue
                if e.name.lower() == annotator.CLASS_FILE.lower():
                    continue        # 类别表不是图片标签，不计入已标注
                annotated += 1
                try:
                    sz = e.stat().st_size
                    if sz == 0:
                        negative += 1
                    elif sz <= 8:
                        try:
                            if not Path(e.path).read_text(
                                    encoding="utf-8", errors="ignore").strip():
                                negative += 1
                        except Exception:
                            pass
                except Exception:
                    pass
    except Exception:
        pass
    if total:
        annotated = min(annotated, total)   # 忽略无对应图片的孤立 txt
        negative = min(negative, annotated)
    d = {"ok": True, "total": total, "annotated": annotated,
         "with_boxes": max(0, annotated - negative),   # v1.3 有框标注（不含空标签）
         "negative": negative, "pending": max(0, total - annotated),
         "progress": (round(annotated / total * 100, 1) if total else 0.0)}
    _ANNO_STATS_CACHE[key] = (now, d)
    return d


def _invalidate_anno_stats(output: str = "") -> None:
    """保存 / 负样本 / 删除图片后立刻丢弃统计缓存，界面数字不延迟。"""
    if output:
        try:
            _ANNO_STATS_CACHE.pop(str(Path(output).resolve()), None)
        except Exception:
            pass
    else:
        _ANNO_STATS_CACHE.clear()
    _invalidate_label_usage(output)   # v1.4.14 标签检索随之失效


# v1.3 复核 / 标注图片索引缓存：几万张图片时，翻页与刷新不再反复 scandir 两目录
_REVIEW_INDEX_CACHE: dict[str, tuple[float, dict]] = {}
_REVIEW_INDEX_TTL = 2.0


def _invalidate_review_index(output: str = "") -> None:
    if not output:
        _REVIEW_INDEX_CACHE.clear()
        return
    try:
        key = str(Path(output).resolve())
        for k in [k for k in _REVIEW_INDEX_CACHE if k.startswith(key + "|")]:
            _REVIEW_INDEX_CACHE.pop(k, None)
    except Exception:
        pass


# 数据集导出锁：按输出目录加锁，防止「边打包边清理」把 zip 打坏。
# 清理接口会先抢同一把锁（阻塞等打包完成）再删 images/ 与 labeled/。
_EXPORT_LOCKS: dict[str, threading.Lock] = {}
_EXPORT_LOCKS_GUARD = threading.Lock()


def _export_lock(output: str) -> threading.Lock:
    try:
        key = str(Path(output).resolve())
    except Exception:
        key = str(output)
    with _EXPORT_LOCKS_GUARD:
        lk = _EXPORT_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _EXPORT_LOCKS[key] = lk
        return lk


def _review_index(output: str, view: str) -> dict:
    key = (str(Path(output).resolve()) if output else "") + "|" + view
    now = time.time()
    hit = _REVIEW_INDEX_CACHE.get(key)
    if hit and now - hit[0] < _REVIEW_INDEX_TTL:
        return hit[1]
    d = annotator.list_index(output, view)
    _REVIEW_INDEX_CACHE[key] = (now, d)
    if len(_REVIEW_INDEX_CACHE) > 32:           # 简单上限，避免缓存无限增长
        for k in list(_REVIEW_INDEX_CACHE)[:8]:
            _REVIEW_INDEX_CACHE.pop(k, None)
    return d


def _clean_brief(output: str) -> dict | None:
    """v1.3 删除图片后即时重算「复核清理」三项统计（不落盘、不写日志）。"""
    try:
        cfg = _clean_cfg({"output": output})
        plan = clean_scan(cfg)
        return _plan_brief({
            "total": plan.images_count, "kept": len(plan.kept),
            "removed": len(plan.to_remove), "labeled": plan.labeled_count,
            "summary": plan.summary,
        })
    except Exception:
        return None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return  # 静默，日志由界面自己展示

    def _send(self, code: int, body, ctype: str = "application/json; charset=utf-8",
              cache: str | None = None) -> None:
        data = body if isinstance(body, bytes) else str(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache or "no-store")
        # 允许任意本地页面（含静态预览 / 其它端口）自动发现并连接本服务
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_OPTIONS(self) -> None:
        """CORS 预检（前端跨域 POST application/json 时浏览器会先发 OPTIONS）。"""
        self._send(204, b"", "text/plain; charset=utf-8")

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def _send_file(self, path, filename: str,
                   ctype: str = "application/zip") -> None:
        """流式发送本地文件作为下载（分块读取，不占内存）。

        中文名用 RFC 5987 filename* 编码，另给 ASCII 兜底文件名。
        调用方负责在 finally 里清理临时文件。
        """
        size = Path(path).stat().st_size
        ascii_name = "dataset.zip"
        try:
            ascii_name = filename.encode("ascii", "ignore").decode() or ascii_name
            ascii_name = ascii_name.replace('"', "_")
        except Exception:
            pass
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.send_header("Content-Disposition",
                         'attachment; filename="' + ascii_name + '"'
                         + "; filename*=UTF-8''" + quote(filename))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                self.wfile.write(chunk)

    def _fail(self, msg, code: int = 400, **extra) -> None:
        """统一的失败响应（等价于原先的 {"ok": False, "error": ...}）。"""
        body = {"ok": False, "error": msg}
        body.update(extra)
        self._json(body, code)

    def do_GET(self) -> None:
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            try:
                self._send(200, HTML_FILE.read_bytes(), "text/html; charset=utf-8")
            except Exception as e:
                self._send(500, f"页面读取失败: {e}", "text/plain; charset=utf-8")
            return
        if u.path == "/api/health":
            self._json({"ok": True, "service": "VideoDataTool",
                        "version": APP_VERSION,
                        "root": str(Path(__file__).resolve().parents[2]),
                        "pid": os.getpid()})
            return
        if u.path == "/api/state":
            since = 0
            try:
                since = int(q.get("since", ["0"])[0] or 0)
            except Exception:
                pass
            self._json(STATE.snapshot(since))
            return
        if u.path == "/api/anno-stats":
            self._json(_anno_stats(unquote(q.get("output", [""])[0])))
            return
        if u.path == "/api/anno-export-check":
            """导出前检查：images/ 每张图是否都有标签（空标签=负样本也算已标）。"""
            try:
                self._json(annotator.dataset_completeness(
                    unquote(q.get("output", [""])[0])))
            except Exception as e:
                self._fail(str(e), 400)
            return
        if u.path == "/api/anno-export":
            """数据集导出：无论是否标注完成，都把 images/ + labels/ 打包成 ZIP 下载。

            打包先写入系统临时文件（打包期间不发送任何字节），完成后再
            流式传输；传输结束后立即删除临时文件。按输出目录持锁，避免
            同一数据集同时触发两次导出。
            """
            out = unquote(q.get("output", [""])[0])
            tmp = None
            sent = False
            try:
                comp = annotator.dataset_completeness(out)
                if not comp.get("total"):
                    self._fail("images/ 里没有图片，无法导出", 400)
                    return
                with _export_lock(out):
                    fd, tmp = tempfile.mkstemp(prefix="vdt_export_",
                                               suffix=".zip")
                    os.close(fd)
                    counts = annotator.build_dataset_zip(out, tmp)
                    fname = "%s_dataset_yolo_%dimg_%dlbl.zip" % (
                        Path(out).resolve().name or "dataset",
                        counts["images"], counts["labels"])
                    self._send_file(tmp, fname)
                    sent = True
                    STATE.log("在线标注：数据集已导出（images %d 张 + labels %d 个，"
                              "未标注 %d 张，打包为 ZIP 下载）"
                              % (counts["images"], counts["labels"],
                                 comp.get("pending", 0)))
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                if not sent:
                    try:
                        self._fail(str(e), 400)
                    except Exception:
                        pass
            finally:
                if tmp:
                    try:
                        os.remove(tmp)
                    except Exception:
                        pass
            return
        if u.path == "/api/config":
            with STATE.lock:
                self._json({"ok": True, "config": dict(STATE.config),
                            "resumable": STATE.resumable,
                            "checkpoint": STATE.checkpoint,
                            "checkpoint_note": STATE.checkpoint_note})
            return
        if u.path == "/api/dirs":
            self._json(_list_dirs(unquote(q.get("path", [""])[0]),
                                  q.get("kind", [""])[0]))
            return
        if u.path == "/api/model-info":
            try:
                p = Path(unquote(q.get("path", [""])[0]))
                if not p.is_file():
                    self._fail("模型文件不存在", 400)
                    return
                info = _model_info(p)
                info["colors"] = [hex_for_cls(i)
                                  for i in range(len(info.get("names") or []))]
                self._json({"ok": True, **info})
            except Exception as e:
                self._fail(str(e), 400)
            return
        if u.path == "/api/review-index":
            try:
                self._json(_review_index(
                    unquote(q.get("output", [""])[0]),
                    q.get("view", ["labeled"])[0],
                ))
            except Exception as e:
                self._fail(str(e), 400)
            return
        if u.path == "/api/file":
            out = unquote(q.get("output", [""])[0])
            kind = q.get("kind", ["images"])[0]
            name = unquote(q.get("name", [""])[0])
            try:
                p = annotator.safe_file(out, kind, name)
                if p.suffix.lower() not in IMAGE_EXTS:
                    raise ValueError("只允许访问图片文件")
                st = p.stat()
                ck = str(p)
                with _FILE_CACHE_LOCK:
                    hit = _FILE_CACHE.get(ck)
                if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
                    data, ctype = hit[2], hit[3]
                    with _FILE_CACHE_LOCK:
                        _FILE_CACHE.move_to_end(ck)
                else:
                    data, ctype = annotator.read_image_bytes(p)
                    if data is None:
                        raise ValueError("图片不存在或无法读取")
                    with _FILE_CACHE_LOCK:
                        old = _FILE_CACHE.pop(ck, None)
                        if old:
                            _FILE_CACHE_BYTES[0] -= len(old[2])
                        _FILE_CACHE[ck] = (st.st_mtime, st.st_size, data, ctype)
                        _FILE_CACHE_BYTES[0] += len(data)
                        while _FILE_CACHE and _FILE_CACHE_BYTES[0] > _FILE_CACHE_MAX:
                            _, old = _FILE_CACHE.popitem(last=False)
                            _FILE_CACHE_BYTES[0] -= len(old[2])
                self._send(200, data, ctype, cache="public, max-age=600")
            except Exception as e:
                self._fail(str(e), 400)
            return
        if u.path == "/api/classes":
            try:
                out = unquote(q.get("output", [""])[0])
                with STATE.lock:
                    cfg = dict(STATE.config)
                if q.get("model"):
                    cfg["model"] = q["model"][0]
                if q.get("classes"):
                    cfg["classes"] = q["classes"][0]
                fallback = _model_classes(cfg)
                # v1.15.6：无模型来源时所有类别可编辑（含兜底 object），让用户在没选模型时也能改名 / 删除
                groups = annotator.load_class_groups(out, fallback, editable_all=not fallback)
                try:
                    has_file = (annotator.safe_label_dir(out)
                                / annotator.CLASS_FILE).is_file()
                except Exception:
                    has_file = False
                self._json({"ok": True, "classes": groups["classes"],
                            "base_classes": groups["base_classes"],
                            "custom_classes": groups["custom_classes"],
                            "source": "file" if has_file else
                                      ("model" if fallback else "default"),
                            "colors": [hex_for_cls(i)
                                       for i in range(len(groups["classes"]))]})
            except Exception as e:
                self._fail(str(e), 400)
            return
        if u.path == "/api/label-usage":
            # v1.4.14 按标签检索；v1.4.15 默认按推理结果（source=infer）
            try:
                src = unquote(q.get("source", ["infer"])[0]) or "infer"
                self._json(_label_usage(unquote(q.get("output", [""])[0]), src))
            except Exception as e:
                self._fail(str(e), 400)
            return
        if u.path == "/api/annotation":
            try:
                out = unquote(q.get("output", [""])[0])
                with STATE.lock:
                    cfg = dict(STATE.config)
                if q.get("model"):
                    cfg["model"] = q["model"][0]
                if q.get("classes"):
                    cfg["classes"] = q["classes"][0]
                fallback = _model_classes(cfg)
                d = annotator.load_yolo(out, unquote(q.get("name", [""])[0]),
                                        fallback=fallback)
                d["colors"] = [hex_for_cls(i)
                               for i in range(len(d.get("classes") or []))]
                g = annotator.load_class_groups(out, fallback, editable_all=not fallback)
                d["base_classes"] = g["base_classes"]
                d["custom_classes"] = g["custom_classes"]
                self._json(d)
            except Exception as e:
                self._fail(str(e), 400)
            return
        self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        u = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}
        try:
            if u.path == "/api/extract":
                if STATE.busy:
                    self._fail("已有任务在运行", 409)
                    return
                err = _validate_extract(data)
                if err:
                    self._fail(err, 400)
                    return
                _run_extract_async(data, resume=bool(data.get("resume")))
                self._json({"ok": True})
            elif u.path == "/api/clean-scan":
                err = _validate_clean(data)
                if err:
                    self._fail(err, 400)
                    return
                self._json({"ok": True, "plan": _plan_brief(_clean_scan(data))})
            elif u.path == "/api/clean-apply":
                if STATE.busy:
                    self._fail("已有任务在运行", 409)
                    return
                err = _validate_clean(data)
                if err:
                    self._fail(err, 400)
                    return
                _run_clean_async(data)
                self._json({"ok": True})
            elif u.path == "/api/config":
                with STATE.lock:
                    for k in DEFAULT_CONFIG:
                        if k in data:
                            STATE.config[k] = data[k]
                    cfg = dict(STATE.config)
                _persist(force=True)
                self._json({"ok": True, "config": cfg})
            elif u.path == "/api/clear-paths":
                with STATE.lock:
                    for k in PATH_KEYS:
                        STATE.config[k] = ""
                    cfg = dict(STATE.config)
                _persist(force=True)
                STATE.log("已清空路径设置")
                self._json({"ok": True, "config": cfg})
            elif u.path == "/api/pause":
                if not STATE.busy:
                    self._fail("当前没有运行中的任务", 409)
                    return
                with STATE.lock:
                    STATE.paused = True
                    STATE.status = "已暂停（点击「恢复」继续）"
                STATE.log("已暂停：当前帧处理完后停住，进度与断点已保存")
                _persist(force=True)
                self._json({"ok": True})
            elif u.path == "/api/resume":
                if STATE.busy:
                    with STATE.lock:
                        STATE.paused = False
                        STATE.status = "运行中"
                    STATE.log("已恢复处理")
                    _persist(force=True)
                    self._json({"ok": True})
                else:
                    with STATE.lock:
                        cp = STATE.checkpoint
                        task_data = STATE.task_data or dict(STATE.config)
                    if not cp:
                        self._fail("没有可恢复的抽帧进度", 409)
                        return
                    err = _validate_extract(task_data)
                    if err:
                        self._fail(err, 400)
                        return
                    _run_extract_async(task_data, resume=True)
                    self._json({"ok": True, "restarted": True})
            elif u.path == "/api/negative":
                try:
                    out = str(data.get("output") or "")
                    names = data.get("names")
                    if names is None:
                        names = [data.get("name") or ""]
                    r = annotator.mark_negative(out, names)
                    if r.get("negative"):
                        STATE.log("在线标注：标记负样本（空标签）%d 张，直接写入 labels/"
                                  % r["negative"])
                    _invalidate_anno_stats(out)
                    _invalidate_review_index(out)
                    self._json(r)
                except Exception as e:
                    self._fail(str(e), 400)
            elif u.path == "/api/review-delete":
                try:
                    out = str(data.get("output") or "")
                    r = annotator.delete_items(out, data.get("names") or [])
                    STATE.log("人工复核：删除选中图片 %d 张（同步移除 labeled / images 及 labels 标签）"
                              % r["removed"]["images"])
                    _invalidate_anno_stats(out)
                    _invalidate_review_index(out)
                    # v1.3：删除后立刻重算「本次处理结果」的复核清理统计，
                    # 关闭弹窗时原有 / 保留 / 删除图片三项已是最新值
                    brief = _clean_brief(out)
                    if brief:
                        STATE.clean_stats = brief
                        r["stats"] = brief
                        _persist_throttled()
                    self._json(r)
                except Exception as e:
                    self._fail(str(e), 400)
            elif u.path == "/api/anno-export-save":
                """按用户指定的路径/文件名保存数据集 ZIP。

                dest 为绝对路径时直接写入；相对路径按输出文件夹解析。
                v1.4.8：无论是否标注完成都打包；打包按输出目录持锁。
                """
                out = str(data.get("output") or "")
                tmp = None
                try:
                    comp = annotator.dataset_completeness(out)
                    if not comp.get("total"):
                        self._fail("images/ 里没有图片，无法导出", 400)
                        return
                    dst = str(data.get("dest") or "").strip()
                    if not dst:
                        self._fail("请填写保存路径与文件名", 400)
                        return
                    dp = Path(dst).expanduser()
                    if not dp.is_absolute():
                        dp = Path(out).expanduser() / dp
                    dp = dp.resolve()
                    if dp.suffix.lower() != ".zip":
                        self._fail("文件名必须以 .zip 结尾", 400)
                        return
                    if dp.exists() and dp.is_dir():
                        self._fail("保存路径指向一个文件夹，请填写完整文件名", 400)
                        return
                    if not bool(data.get("overwrite", True)) and dp.exists():
                        self._fail("文件已存在：" + str(dp), 409)
                        return
                    dp.parent.mkdir(parents=True, exist_ok=True)
                    with _export_lock(out):
                        # 临时文件必须和目标文件在同一分区，否则 os.replace
                        # 会报 Invalid cross-device link（/tmp 与 /home 常不同盘）。
                        fd, tmp = tempfile.mkstemp(prefix=".vdt_export_",
                                                   suffix=".zip", dir=str(dp.parent))
                        os.close(fd)
                        counts = annotator.build_dataset_zip(out, tmp)
                        os.replace(tmp, dp)       # 同分区原子落盘，避免写一半的坏文件
                        tmp = None
                        STATE.log("在线标注：数据集已保存到 %s（images %d / labels %d，"
                                  "未标注 %d 张）"
                                  % (dp, counts["images"], counts["labels"],
                                     comp.get("pending", 0)))
                    self._json({"ok": True, "path": str(dp), "size": dp.stat().st_size,
                                "images": counts["images"], "labels": counts["labels"]})
                except Exception as e:
                    self._fail(str(e), 400)
                finally:
                    if tmp:
                        try:
                            os.remove(tmp)
                        except Exception:
                            pass
            elif u.path == "/api/anno-sync":
                """外部直接删文件后的同步：孤立标签 / 标注图移到 _discarded 备份。"""
                out = str(data.get("output") or "")
                try:
                    r = annotator.sync_external_deletions(out)
                    _invalidate_anno_stats(out)
                    _invalidate_review_index(out)
                    STATE.log("同步刷新：labeled 缺图移除原图 %d 张、孤立标签 %d 个、"
                              "孤立标注图 %d 张已移到 %s"
                              % (r["moved_images"], r["moved_labels"],
                                 r["moved_labeled"], r["backup"] or "（无需处理）"))
                    self._json(r)
                except Exception as e:
                    self._fail(str(e), 400)
            elif u.path == "/api/classes":
                try:
                    self._json({"ok": True, "classes": annotator.save_classes(
                        str(data.get("output") or ""), data.get("classes") or [])})
                except Exception as e:
                    self._fail(str(e), 400)
            elif u.path == "/api/classes-custom":
                try:
                    with STATE.lock:
                        _cfg = dict(STATE.config)
                    # v1.15.6：无模型来源时允许改名 / 删除兜底类别（object）
                    _no_model = not _model_classes(_cfg)
                    g = annotator.update_custom_classes(
                        str(data.get("output") or ""),
                        str(data.get("action") or ""),
                        name=str(data.get("name") or ""),
                        index=data.get("index"),
                        editable_all=_no_model)
                    g["colors"] = [hex_for_cls(i)
                                   for i in range(len(g.get("classes") or []))]
                    STATE.log("在线标注：自建类别 %s → %s"
                              % (str(data.get("action") or ""),
                                 str(data.get("name") or "")))
                    self._json(g)
                except Exception as e:
                    self._fail(str(e), 400)
            elif u.path == "/api/negative-clear":
                try:
                    r = annotator.clear_negatives(str(data.get("output") or ""))
                    STATE.log("在线标注：取消全部负样本，清除空标签 %d 个"
                              % r["cleared"])
                    _invalidate_anno_stats(str(data.get("output") or ""))
                    _invalidate_review_index(str(data.get("output") or ""))
                    self._json(r)
                except Exception as e:
                    self._fail(str(e), 400)
            elif u.path == "/api/annotation":
                try:
                    with STATE.lock:
                        cfg = dict(STATE.config)
                    r = annotator.save_yolo(
                        str(data.get("output") or ""), str(data.get("name") or ""),
                        data.get("width"), data.get("height"),
                        data.get("boxes") or [], data.get("classes"),
                        fallback=_model_classes(cfg))
                    stem = Path(str(data.get("name") or "")).stem
                    if data.get("auto"):
                        # 自动保存每次改动都会触发，日志按 5 秒节流，避免刷屏
                        now = time.time()
                        if now - _AUTO_LOG_AT[0] >= 5:
                            _AUTO_LOG_AT[0] = now
                            STATE.log("在线标注：自动保存 labels/%s.txt（%d 个框，改动即写盘）"
                                      % (stem, r["boxes"]))
                    else:
                        STATE.log("在线标注：保存 labels/%s.txt（%d 个框）"
                                  % (stem, r["boxes"]))
                    _invalidate_anno_stats(str(data.get("output") or ""))
                    _invalidate_review_index(str(data.get("output") or ""))
                    self._json(r)
                except Exception as e:
                    self._fail(str(e), 400)
            elif u.path == "/api/stop":
                STATE.stop_event.set()
                with STATE.lock:
                    STATE.paused = False   # 解除暂停，让阻塞中的任务能立刻退出
                STATE.log("已请求停止，将在当前帧后结束（进度已保存，可继续）…")
                _persist(force=True)
                self._json({"ok": True})
            elif u.path == "/api/clear":
                with STATE.lock:
                    STATE.logs = []
                    STATE.progress = 0.0
                    STATE.status = "就绪"
                _persist(force=True)
                self._json({"ok": True})
            else:
                self._send(404, "not found", "text/plain; charset=utf-8")
        except Exception as e:
            self._fail(str(e), 500, trace=traceback.format_exc())


def launch(port: int = DEFAULT_PORT, open_browser: bool = True,
           opener=None) -> int:
    """启动本地服务（阻塞），返回退出码。

    opener：可选的界面打开回调（launcher 传入应用窗口模式）；不传则用默认浏览器。
    """
    if not HTML_FILE.is_file():
        raise FileNotFoundError(f"界面文件缺失：{HTML_FILE}")

    _load_persist()
    _PERSIST_ON[0] = True
    _persist(force=True)

    server = None
    bound = port
    for p in range(port, port + PORT_PROBE_RANGE):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", p), Handler)
            bound = p
            break
        except OSError:
            continue
    if server is None:
        raise OSError(f"端口 {port}~{port + PORT_PROBE_RANGE - 1} 均被占用，请用 --port 指定其他端口")

    url = f"http://127.0.0.1:{bound}"
    print(f"视频数据处理工具 · 本地网页界面：{url}")
    print("界面已打开（若未看到窗口请手动访问上面的地址）。按 Ctrl+C 退出。")
    if open_browser:
        try:
            if opener:
                opener(url)
            else:
                webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出。")
    finally:
        _persist(force=True)
        server.server_close()
    return 0
