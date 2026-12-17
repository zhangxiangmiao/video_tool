# -*- coding: utf-8 -*-
"""功能一：导入视频文件夹 -> 静止检测 -> 按频率抽帧 -> YOLOv8 自动标注。

输出结构（在用户指定的输出文件夹下）：
    <output>/
        images/     原图（抽帧结果，保持视频原始分辨率，不缩放）
        labeled/    带检测框的图片（人工筛选时看的那一组）
        labels/     YOLO 格式 .txt 标签（自动标注仅命令行 --export-txt 可选；
                    网页界面的人工标注也写在这里，且不会被抽帧删除）
        infer_label/ 本次推理结果的 .txt（v1.4.13 网页模式可选，默认开启；
                    与人工标注的 labels/ 完全分开，互不覆盖）
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .detector import build_detector
from .sysmon import CpuLimiter
from .utils import (
    LogFn, ensure_dir, human_seconds, imwrite, list_videos,
    noop_log, open_video_capture, safe_stem,
)


@dataclass
class ExtractConfig:
    input_dir: str = ""
    output_dir: str = ""
    images_folder: str = "images"
    labeled_folder: str = "labeled"
    labels_folder: str = "labels"
    infer_labels_folder: str = "infer_label"   # v1.4.13 推理结果 txt 目录

    model_path: str = ""                 # 留空 = 仅抽帧，不推理
    classes_file: str = ""               # 可选类别名文件（每行一个）
    conf: float = 0.25
    iou: float = 0.45
    use_cuda: bool = False

    frame_mode: str = "fps"              # fps | every_n_frames | seconds
    frame_value: float = 1.0

    static_check: bool = True
    static_threshold: float = 2.0        # 平均帧差上限（0~255 灰度）
    static_change_ratio: float = 0.10    # 判定为「有变化」的采样帧占比上限
    static_samples: int = 8              # 默认少采样，快速判定（不追求精确）

    image_ext: str = ".jpg"
    jpeg_quality: int = 95
    export_txt: bool = False
    export_infer_txt: bool = False       # v1.4.13 网页模式：写 infer_label/*.txt
    copy_when_no_model: bool = True      # 无模型时，labeled 中放原图副本
    recursive: bool = True         # 默认包含子文件夹中的视频

    cpu_limit: float = 60.0              # 整机 CPU 目标上限(%)，0 或 >=100 表示不限制


@dataclass
class ExtractStats:
    videos_total: int = 0
    videos_processed: int = 0
    videos_static_skipped: int = 0
    videos_failed: int = 0
    frames_saved: int = 0
    boxes_total: int = 0
    elapsed: float = 0.0
    skipped_names: list[str] = field(default_factory=list)
    failed_names: list[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        return (
            f"视频 {self.videos_total} 个：处理 {self.videos_processed}，"
            f"静止跳过 {self.videos_static_skipped}，失败 {self.videos_failed}；"
            f"导出图片 {self.frames_saved} 张，检测框 {self.boxes_total} 个；"
            f"耗时 {human_seconds(self.elapsed)}"
        )


def analyze_motion(video: Path, cfg: ExtractConfig, log: LogFn = noop_log):
    """采样若干帧，用灰度帧差判断视频是否为静止画面。

    默认只采样 8 帧、缩到 128x72 计算，牺牲一点精度换取速度。
    返回 (is_static, avg_diff, changed_ratio, max_diff, sampled)
    """
    cap = open_video_capture(video)
    if cap is None:
        return False, 0.0, 1.0, 0.0, 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    n = max(3, int(cfg.static_samples))
    if total > 0:
        n = min(n, total)
        indices = np.linspace(0, total - 1, n, dtype=np.int64)
        use_seek = True
    else:
        indices = None
        use_seek = False

    prev = None
    diffs: list[float] = []
    try:
        if use_seek:
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if not ok:
                    continue
                small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (128, 72))
                small = cv2.GaussianBlur(small, (3, 3), 0)
                if prev is not None:
                    diffs.append(float(cv2.absdiff(small, prev).mean()))
                prev = small
        else:
            # 无法获知总帧数时，顺序读取前 n 帧
            for _ in range(n):
                ok, frame = cap.read()
                if not ok:
                    break
                small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (128, 72))
                small = cv2.GaussianBlur(small, (3, 3), 0)
                if prev is not None:
                    diffs.append(float(cv2.absdiff(small, prev).mean()))
                prev = small
    finally:
        cap.release()

    if not diffs:
        # 采样不到内容，保守起见当作「非静止」，避免误跳过
        log(f"  [静止检测] 无法采样帧，按非静止处理：{video.name}")
        return False, 0.0, 1.0, 0.0, 0

    avg = float(np.mean(diffs))
    mx = float(np.max(diffs))
    thr = float(cfg.static_threshold)
    change_gate = max(thr, 0.5)
    changed = sum(1 for d in diffs if d > change_gate) / len(diffs)
    # 三项同时满足才判静止：整体变化小、有变化的采样帧少、且没有明显突变帧。
    is_static = (
        avg <= thr
        and changed <= float(cfg.static_change_ratio)
        and mx <= thr * 2.5 + 1.0
    )
    # sampled 返回实际参与计算的帧数（相邻帧差比帧数少 1）
    return is_static, avg, changed, mx, (len(diffs) + 1 if diffs else 0)


def _frame_step(fps: float, cfg: ExtractConfig) -> int:
    fps = fps if fps and fps > 0 else 25.0
    v = float(cfg.frame_value) if float(cfg.frame_value) > 0 else 1.0
    if cfg.frame_mode == "fps":
        return max(1, round(fps / v))
    if cfg.frame_mode == "seconds":
        return max(1, round(fps * v))
    return max(1, int(round(v)))  # every_n_frames


def _write_txt(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _write_infer_classes(infer_dir: Path, detector, classes_file: str = "") -> None:
    """v1.4.15：把推理类别名按「行号 = 类别 ID」写成 infer_label/classes.txt。

    类别名优先取检测器内置 names（模型 metadata / 同目录 classes.txt 合并结果，
    见 detector.build_detector）；缺失的 ID 用 __unused_<id> 占位，保证行号与
    YOLO txt 里的类别 ID 严格对齐。这样 infer_label/ 自带的 txt + classes.txt
    即可直接交给训练脚本，也让网页端能按推理类别筛选图片。
    """
    names: dict[int, str] = {}
    got = getattr(detector, "names", None) or {}
    for k, v in got.items():
        try:
            cid = int(k)
            nm = str(v).strip()
            if cid >= 0 and nm:
                names[cid] = nm
        except Exception:
            continue
    # 兜底：用户显式指定的类别文件（按行号 = ID）
    if not names and classes_file:
        try:
            lines = [ln.strip() for ln in
                     Path(classes_file).read_text(encoding="utf-8").splitlines()
                     if ln.strip()]
            names = {i: nm for i, nm in enumerate(lines)}
        except Exception:
            names = {}
    if not names:
        return                              # 无类别名时写空文件没有意义，跳过
    max_id = max(names)
    out_lines = [names.get(i) or f"__unused_{i}" for i in range(max_id + 1)]
    _write_txt(infer_dir / "classes.txt", out_lines)


# ---------------------------------------------------------------- 断点校验
def _checkpoint_prefix(video: Path, idx: int) -> str:
    """某个视频在 images/ 里的图片名前缀（与 process_video 的命名规则一致）。

    v1.4.7：去掉 v001_ / v002_ 这类视频序号前缀，只保留视频文件名 + 帧序号。
    idx 参数仅为兼容旧调用保留，命名不再使用。
    """
    return safe_stem(video.stem) + "_"


def _disk_next_saved(images_dir: Path, prefix: str, ext: str) -> int:
    """扫描本地图片，返回「下一个应写入的编号」= 磁盘上最大编号 + 1。

    只认 <prefix>000123.jpg 这类文件；中间被删掉的编号不回补，
    但保证续写时绝不会覆盖任何已存在的图片。
    """
    if not images_dir.is_dir():
        return 0
    pat = re.compile(r"^" + re.escape(prefix) + r"(\d+)" + re.escape(ext) + r"$",
                     re.IGNORECASE)
    mx = -1
    try:
        for f in images_dir.iterdir():
            if not f.is_file():
                continue
            m = pat.match(f.name)
            if m:
                try:
                    mx = max(mx, int(m.group(1)))
                except ValueError:
                    pass
    except OSError:
        return 0
    return mx + 1


def _reconcile(cp: dict, cfg: ExtractConfig, videos: list[Path]) -> tuple[dict | None, str]:
    if not isinstance(cp, dict) or not videos:
        return None, "断点无效或没有可处理的视频"
    in_dir, out_dir = Path(cfg.input_dir), Path(cfg.output_dir)
    if not in_dir.is_dir():
        return None, "视频文件夹已不存在（被删除或移动），断点失效，将从头处理"
    if not out_dir.is_dir():
        return None, "输出文件夹已不存在（被删除或移动），断点失效，将从头处理"

    name = str(cp.get("video_name") or "")
    idx0 = max(0, int(cp.get("video_index", 0) or 0))
    idx = 0
    if 1 <= idx0 <= len(videos) and videos[idx0 - 1].name == name:
        idx = idx0
    elif name:
        for j, v in enumerate(videos, start=1):
            if v.name == name:
                idx = j
                break
    if not idx:
        return None, (f"断点视频「{name}」已不在视频列表中（被删除或改名），"
                      "断点失效，将从头处理")

    video = videos[idx - 1]
    try:
        st = video.stat()
    except OSError:
        return None, f"断点视频「{video.name}」无法访问，断点失效，将从头处理"

    r = dict(cp)
    r.update(video_index=idx, video_name=video.name,
             video_size=st.st_size, video_mtime=int(st.st_mtime))
    notes: list[str] = []
    total_saved = max(0, int(cp.get("frames_saved", 0) or 0))
    total_boxes = max(0, int(cp.get("boxes_total", 0) or 0))
    saved = max(0, int(cp.get("saved_in_video", 0) or 0))
    boxes_v = max(0, int(cp.get("boxes_in_video", 0) or 0))

    old_size, old_mtime = cp.get("video_size"), cp.get("video_mtime")
    replaced = ((old_size is not None and int(old_size) != st.st_size)
                or (old_mtime is not None and int(old_mtime) != int(st.st_mtime)))
    if replaced:
        notes.append(f"断点视频「{video.name}」内容已变化（大小/修改时间不同），"
                     "将从该视频开头重新抽帧")
        r.update(frame_index=0, saved_in_video=0, boxes_in_video=0,
                 frames_saved=max(0, total_saved - saved),
                 boxes_total=max(0, total_boxes - boxes_v))
        return r, "；".join(notes)

    ext = cfg.image_ext if cfg.image_ext.startswith(".") else "." + cfg.image_ext
    disk_next = _disk_next_saved(out_dir / cfg.images_folder,
                                 _checkpoint_prefix(video, idx), ext)
    if disk_next == saved:
        notes.append(f"断点已校验：与本地图片一致（该视频已导出 {saved} 张）")
    elif disk_next == 0 and saved > 0:
        notes.append(f"该视频已导出的 {saved} 张图片在本地已全部被删除，"
                     "将从第 0 帧重新抽帧补全")
        r.update(frame_index=0, saved_in_video=0, boxes_in_video=0,
                 frames_saved=max(0, total_saved - saved),
                 boxes_total=max(0, total_boxes - boxes_v))
    elif disk_next < saved:
        lost = saved - disk_next
        ratio = disk_next / max(1, saved)
        new_boxes = int(round(boxes_v * ratio))
        notes.append(f"检测到 {lost} 张已导出图片被删除，断点已按本地文件回退："
                     f"从 {disk_next} 张续写（不会重新生成被删图片，也不会覆盖现有图片）")
        r.update(saved_in_video=disk_next, boxes_in_video=new_boxes,
                 frames_saved=max(0, total_saved - lost),
                 boxes_total=max(0, total_boxes - (boxes_v - new_boxes)))
    else:
        gained = disk_next - saved
        notes.append(f"本地图片比断点记录多 {gained} 张（上次写盘可能未及时保存），"
                     f"断点已按本地文件前进到 {disk_next} 张，避免覆盖已有图片")
        r.update(saved_in_video=disk_next, frames_saved=total_saved + gained)
    return r, "；".join(notes)


def reconcile_checkpoint(cp: dict, cfg: ExtractConfig, videos: list[Path],
                         log: LogFn = noop_log) -> tuple[dict | None, str]:
    """用本地文件校验并修正断点，返回 (修正后的断点 / None, 说明文字)。

    断点不能只信 .webui_state.json 里记的数字：视频或输出图片可能被用户
    手动删除、替换、移动。这里一律以磁盘现状为准：
      - 输入/输出文件夹或断点视频不见了 -> 返回 None（断点失效，从头处理）
      - 视频被替换（大小/修改时间变了） -> 该视频从第 0 帧重新抽
      - 图片少了（部分删除）           -> 计数按磁盘回退，续写时绝不覆盖
      - 图片全没了                     -> 该视频从第 0 帧重新抽，补全数据
      - 图片比断点多                   -> 计数按磁盘前进，避免覆盖
    """
    result, note = _reconcile(cp, cfg, videos)
    if note:
        log("[断点校验] " + note)
    return result, note


def process_video(video: Path, prefix: str, cfg: ExtractConfig, detector,
                  images_dir: Path, labeled_dir: Path, labels_dir: Path,
                  log: LogFn, progress, video_idx: int, video_total: int,
                  stop_event, pause_gate=None, report=None,
                  start_frame: int = 0, start_saved: int = 0,
                  start_boxes: int = 0, cpu_limiter: CpuLimiter | None = None,
                  infer_labels_dir: Path | None = None) -> tuple[int, int]:
    """处理单个视频，返回 (本视频累计保存帧数, 本视频累计检测框数)。

    infer_labels_dir : v1.4.13 推理结果 txt 的输出目录；None = 不导出。

    pause_gate    : 可选，具有 wait() 的暂停门（暂停时阻塞，恢复/停止后返回）
    report        : 可选，report(frame_index, saved_in_video, boxes_in_video) 进度检查点
    start_frame / start_saved / start_boxes : 断点续跑起点（计数从上次中断处续上）
    """
    cap = open_video_capture(video)
    if cap is None:
        raise RuntimeError("无法打开视频（编码不支持或路径含特殊字符）")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    step = _frame_step(fps, cfg)
    ext = cfg.image_ext if cfg.image_ext.startswith(".") else "." + cfg.image_ext
    if vw > 0 and vh > 0:
        log(f"  原视频分辨率 {vw}x{vh}；输出保持原分辨率（不缩放）")

    saved = int(start_saved)
    boxes = int(start_boxes)
    idx = int(start_frame)
    if idx > 0 or saved > 0:
        # 与 reconcile_checkpoint 双保险：即使断点由命令行等其它途径传入，
        # 也按磁盘上真实存在的最大编号校正，绝不覆盖已有图片。
        disk_next = _disk_next_saved(images_dir, prefix + "_", ext)
        if disk_next != saved:
            log(f"  [本地文件校正] 断点记录 {saved} 张，磁盘最大编号后应从 "
                f"{disk_next} 张续写，已按本地文件调整")
            saved = disk_next
    if idx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        log(f"  [断点恢复] 从第 {idx} 帧继续（本视频已导出 {saved} 张）")

    def _report(frame_index: int) -> None:
        if report is not None:
            report(frame_index, saved, boxes)

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                log("  [中断] 用户停止，当前视频提前结束")
                break
            if pause_gate is not None:
                pause_gate.wait()                 # 暂停期间阻塞在这里
                if stop_event is not None and stop_event.is_set():
                    break
            if cpu_limiter is not None:
                cpu_limiter.wait()                # CPU 超限时短暂休眠让出时间片
            ok = cap.grab()
            if not ok:
                break
            if idx % step == 0:
                ok2, frame = cap.retrieve()
                if ok2 and frame is not None:
                    name = f"{prefix}_{saved:06d}{ext}"
                    if not imwrite(images_dir / name, frame, cfg.jpeg_quality):
                        raise RuntimeError(f"写入原图失败：{name}")

                    if detector is not None:
                        try:
                            ann = detector.annotate(frame, cfg.conf, cfg.iou)
                            plotted = ann.plotted
                            boxes += ann.count
                            if cfg.export_txt:
                                _write_txt(labels_dir / (Path(name).stem + ".txt"), ann.lines)
                            # v1.4.13：网页模式的推理标签单独写 infer_label/，
                            # 不碰 labels/（那里是人工标注成果）
                            if cfg.export_infer_txt and infer_labels_dir is not None:
                                _write_txt(infer_labels_dir / (Path(name).stem + ".txt"), ann.lines)
                        except Exception as e:
                            log(f"  [警告] {name} 推理失败，改存原图：{e}")
                            plotted = frame
                        imwrite(labeled_dir / name, plotted, cfg.jpeg_quality)
                    elif cfg.copy_when_no_model:
                        imwrite(labeled_dir / name, frame, cfg.jpeg_quality)

                    saved += 1
                    if saved % 50 == 0:
                        log(f"  已导出 {saved} 张（第 {idx} 帧）")
            idx += 1
            if total > 0:
                ratio = min(1.0, idx / total)
                progress((video_idx - 1 + ratio) / video_total,
                         f"正在处理 {video.name}  {idx}/{total} 帧")
            if total <= 0 and idx % 200 == 0:
                progress((video_idx - 1) / video_total,
                         f"正在处理 {video.name}  已扫描 {idx} 帧")
            _report(idx)
    finally:
        cap.release()
    _report(idx)          # 结束（含被停止）时落一次最新检查点
    return saved, boxes


def run_extract(cfg: ExtractConfig, log: LogFn = noop_log,
                progress=None, stop_event=None, pause_gate=None,
                checkpoint=None, resume=None, stats_cb=None) -> ExtractStats:
    """执行完整流程。

    progress(ratio, message)  可选进度回调；
    pause_gate.wait()         暂停门（网页界面的暂停 / 恢复用）；
    checkpoint(state)         每帧上报一次断点，供服务重启后恢复进度；
    resume                    上次中断时的检查点字典，传入后从断点视频/帧继续。
    stats_cb(stats_dict)      v1.3 实时统计回调（视频数 / 已处理 / 静止跳过 /
                              保存图片 / 检测框），网页端据此逐项实时刷新。
    """
    if progress is None:
        def progress(_r, _m):
            return None

    t0 = time.time()
    stats = ExtractStats()

    _last_emit = [0.0]
    _live_extra = [0, 0]      # 当前视频尚未并入 stats 的 (保存图片, 检测框)

    def emit(force: bool = False) -> None:
        """把当前统计推给网页端（每帧调用但按 0.2s 节流，不影响抽帧速度）。"""
        if stats_cb is None:
            return
        now = time.time()
        if not force and now - _last_emit[0] < 0.2:
            return
        _last_emit[0] = now
        try:
            stats_cb({
                "videos_total": stats.videos_total,
                "videos_processed": stats.videos_processed,
                "videos_static_skipped": stats.videos_static_skipped,
                "videos_failed": stats.videos_failed,
                # 当前视频的增量也计入，做到「保存图片 / 检测框」逐帧上涨
                "frames_saved": stats.frames_saved + _live_extra[0],
                "boxes_total": stats.boxes_total + _live_extra[1],
            })
        except Exception:
            pass

    in_dir = Path(cfg.input_dir)
    if not in_dir.is_dir():
        raise NotADirectoryError(f"输入文件夹不存在：{cfg.input_dir}")
    out_dir = ensure_dir(cfg.output_dir)
    images_dir = ensure_dir(out_dir / cfg.images_folder)
    labeled_dir = ensure_dir(out_dir / cfg.labeled_folder)
    labels_dir = out_dir / cfg.labels_folder
    # v1.4.13：推理 txt 走独立目录；不导出时连目录都不创建
    infer_labels_dir = (ensure_dir(out_dir / cfg.infer_labels_folder)
                        if cfg.export_infer_txt else None)

    # 自动标注不写 labels/；但已有的 labels/ 是人工标注成果，绝不自动删除
    if not cfg.export_txt and labels_dir.is_dir():
        log(f"检测到已有标签文件夹（人工标注）：{labels_dir}，本次不写入也不删除")

    videos = list_videos(in_dir, recursive=cfg.recursive)
    stats.videos_total = len(videos)
    emit(force=True)                 # 视频总数一确定就立即显示
    if not videos:
        raise RuntimeError("输入文件夹下没有找到可处理的视频文件")
    log(f"找到 {len(videos)} 个视频")
    log(f"输出目录：{out_dir}")
    log(f"  原图   -> {images_dir}")
    log(f"  标注图 -> {labeled_dir}")
    if cfg.export_txt:
        log(f"  标签   -> {labels_dir}")
    if infer_labels_dir is not None:
        log(f"  推理标签 -> {infer_labels_dir}")

    # ---------------- 断点续跑准备 ----------------
    r = resume if isinstance(resume, dict) else None
    if r:
        # 一律先按本地文件校验：视频/图片被删、被替换时自动回退或失效
        r, note = reconcile_checkpoint(r, cfg, videos, log)
        if not r:
            log("[断点校验] 断点已失效，改为从头处理")
    resume_idx = 0
    resume_frame = 0
    resume_saved = 0
    resume_boxes = 0
    if r:
        saved_in_video = max(0, int(r.get("saved_in_video", 0) or 0))
        boxes_in_video = max(0, int(r.get("boxes_in_video", 0) or 0))
        total_saved = max(0, int(r.get("frames_saved", 0) or 0))
        total_boxes = max(0, int(r.get("boxes_total", 0) or 0))
        name = str(r.get("video_name") or "")
        idx0 = max(0, int(r.get("video_index", 0) or 0))
        # 视频列表可能已变化：优先「序号 + 名字」双重校验，否则按名字查找
        if 1 <= idx0 <= len(videos) and videos[idx0 - 1].name == name:
            resume_idx = idx0
        elif name:
            for j, v in enumerate(videos, start=1):
                if v.name == name:
                    resume_idx = j
                    break
        if resume_idx:
            # 断点视频尚未计入「已完成视频」，把它的部分从累计里扣掉，
            # 之后正常 += saved / += boxes 即可得到正确的全局总数
            stats.frames_saved = max(0, total_saved - saved_in_video)
            stats.boxes_total = max(0, total_boxes - boxes_in_video)
            stats.videos_processed = max(0, int(r.get("videos_processed", 0) or 0))
            stats.videos_static_skipped = max(0, int(r.get("videos_static_skipped", 0) or 0))
            stats.videos_failed = max(0, int(r.get("videos_failed", 0) or 0))
            resume_frame = max(0, int(r.get("frame_index", 0) or 0))
            resume_saved = saved_in_video
            resume_boxes = boxes_in_video
            log(f"[断点恢复] 从第 {resume_idx}/{len(videos)} 个视频 "
                f"{videos[resume_idx - 1].name} 第 {resume_frame} 帧继续"
                f"（已导出 {total_saved} 张）")
        else:
            log("[断点恢复] 视频列表已变化，未找到断点视频，改为从头处理")

    cpu_limiter = CpuLimiter(getattr(cfg, "cpu_limit", 0.0), log=log)
    if cpu_limiter.enabled:
        log(f"[CPU 限流] 已启用，目标整机 CPU ≤ {cpu_limiter.limit:.0f}%"
            "（推理线程数同步受限；0 或 100 可关闭）")

    detector = None
    if cfg.model_path:
        detector = build_detector(
            cfg.model_path, cfg.conf, cfg.iou, log,
            classes_file=cfg.classes_file, use_cuda=cfg.use_cuda,
            cpu_limit=getattr(cfg, "cpu_limit", None),
        )
    else:
        log("未选择模型：仅抽帧模式，labeled 文件夹将存放原图副本（无检测框）")

    # v1.4.15：启用推理 txt 导出时，配套写一份类别表到 infer_label/classes.txt
    if infer_labels_dir is not None and detector is not None:
        try:
            _write_infer_classes(infer_labels_dir, detector, cfg.classes_file)
            log(f"  推理类别表 -> {infer_labels_dir / 'classes.txt'}")
        except Exception as e:
            log(f"  [警告] 写入 infer_label/classes.txt 失败：{e}")

    for i, video in enumerate(videos, start=1):
        if stop_event is not None and stop_event.is_set():
            log("已停止")
            break
        progress((i - 1) / len(videos), f"[{i}/{len(videos)}] {video.name}")
        if resume_idx and i < resume_idx:
            log(f"[{i}/{len(videos)}] {video.name}（已完成，跳过）")
            continue
        log(f"[{i}/{len(videos)}] {video.name}")

        is_resume_video = bool(resume_idx and i == resume_idx and resume_frame > 0)
        if cfg.static_check and not is_resume_video:
            is_static, avg, changed, mx, sampled = analyze_motion(video, cfg, log)
            log(f"  [静止检测] 采样 {sampled} 帧 | 平均帧差 {avg:.2f} | "
                f"变化帧占比 {changed:.0%} | 最大帧差 {mx:.2f} -> "
                f"{'静止，跳过' if is_static else '有变化，继续处理'}")
            if is_static:
                stats.videos_static_skipped += 1
                stats.skipped_names.append(video.name)
                progress(i / len(videos), f"跳过静止视频 {video.name}")
                emit(force=True)          # 静止跳过数立即刷新
                continue

        prefix = safe_stem(video.stem)   # v1.4.7：不再加 v001_ / v002_ 视频序号
        try:
            _vstat = video.stat()
            _vsize, _vmtime = _vstat.st_size, int(_vstat.st_mtime)
        except OSError:
            _vsize, _vmtime = None, None

        def reporter(frame_index, saved_in_video, boxes_in_video,
                     _i=i, _name=video.name, _size=_vsize, _mtime=_vmtime):
            # v1.3：逐帧累计当前视频的增量，让「保存图片 / 检测框」实时上涨
            _live_extra[0] = int(saved_in_video)
            _live_extra[1] = int(boxes_in_video)
            emit()
            if checkpoint is None:
                return
            try:
                checkpoint({
                    "video_index": _i,
                    "video_name": _name,
                    "video_size": _size,          # 用于判断视频是否被替换
                    "video_mtime": _mtime,
                    "frame_index": int(frame_index),
                    "saved_in_video": int(saved_in_video),
                    "boxes_in_video": int(boxes_in_video),
                    "frames_saved": stats.frames_saved + int(saved_in_video),
                    "boxes_total": stats.boxes_total + int(boxes_in_video),
                    "videos_processed": stats.videos_processed,
                    "videos_static_skipped": stats.videos_static_skipped,
                    "videos_failed": stats.videos_failed,
                    "videos_total": len(videos),
                    # v1.4.12：记下本次抽帧的设置，续跑时才能沿用同一步长
                    "frame_mode": cfg.frame_mode,
                    "frame_value": float(cfg.frame_value),
                    "done": False,
                })
            except Exception:
                pass

        try:
            _live_extra[0], _live_extra[1] = 0, 0
            saved, boxes = process_video(
                video, prefix, cfg, detector, images_dir, labeled_dir, labels_dir,
                log, progress, i, len(videos), stop_event,
                pause_gate=pause_gate, report=reporter,
                start_frame=resume_frame if is_resume_video else 0,
                start_saved=resume_saved if is_resume_video else 0,
                start_boxes=resume_boxes if is_resume_video else 0,
                cpu_limiter=cpu_limiter,
                infer_labels_dir=infer_labels_dir,
            )
            stats.frames_saved += saved
            stats.boxes_total += boxes
            stats.videos_processed += 1
            _live_extra[0], _live_extra[1] = 0, 0
            emit(force=True)              # 已处理 / 保存图片 / 检测框立即定格
            log(f"  完成：导出 {saved - (resume_saved if is_resume_video else 0)} 张，"
                f"检测框 {boxes - (resume_boxes if is_resume_video else 0)} 个")
        except Exception as e:
            stats.videos_failed += 1
            stats.failed_names.append(video.name)
            _live_extra[0], _live_extra[1] = 0, 0
            emit(force=True)
            log(f"  [失败] {video.name}: {e}")

        progress(i / len(videos), f"完成 {video.name}")

    stats.elapsed = time.time() - t0
    emit(force=True)
    log("=" * 50)
    log(stats.summary)
    if stats.skipped_names:
        log("跳过的静止视频：" + ", ".join(stats.skipped_names))
    if stats.failed_names:
        log("处理失败的视频：" + ", ".join(stats.failed_names))
    return stats
