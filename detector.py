# -*- coding: utf-8 -*-
"""YOLOv8 推理封装：双后端，自动降级。

- ultralytics 可用时优先使用（支持 .pt / .onnx / .engine，自带 NMS 与画框）
- 否则若模型为 .onnx 且 onnxruntime 可用，使用内置的轻量 YOLOv8 后处理
  （不需要 torch，适合 Python 3.13 等装不上 torch 的环境）
- 类别名依次取自：用户指定的 classes 文件 → 模型同目录 class_names.txt / classes.txt
  → ONNX metadata 里的 names（ultralytics 导出时自带）；都取不到时画框只显示类别 ID
- 每个类别 ID 固定对应一种颜色：labeled/ 检测框、在线标注画框、界面类别徽章
  全部使用下面这份调色板，保证「同一类别在哪里都是同一个颜色」
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .utils import LogFn, noop_log

# 20 色高辨识度调色板（与 web/index.html 里的 CLASS_PALETTE_HEX 保持一致）。
# 顺序固定：类别 ID % 20 取色，ID 相同则颜色一定相同。
CLASS_PALETTE_HEX = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#fabebe",
    "#008080", "#e6beff", "#9a6324", "#fffac8", "#800000",
    "#aaffc3", "#808000", "#ffd8b1", "#000075", "#a9a9a9",
]


def _hex_to_bgr(h: str) -> tuple[int, int, int]:
    s = h.lstrip("#")
    return (int(s[4:6], 16), int(s[2:4], 16), int(s[0:2], 16))


_COLORS_BGR = [_hex_to_bgr(h) for h in CLASS_PALETTE_HEX]


def hex_for_cls(cls_id: int) -> str:
    """类别 ID 对应的 CSS 颜色（供网页徽章 / 接口返回使用）。"""
    try:
        i = int(cls_id)
    except Exception:
        i = 0
    return CLASS_PALETTE_HEX[i % len(CLASS_PALETTE_HEX)]


def bgr_for_cls(cls_id: int) -> tuple[int, int, int]:
    """类别 ID 对应的 OpenCV BGR 颜色。"""
    try:
        i = int(cls_id)
    except Exception:
        i = 0
    return _COLORS_BGR[i % len(_COLORS_BGR)]


def text_color_for(bgr) -> tuple[int, int, int]:
    """按底色亮度选黑/白文字，保证黄色、奶油色等浅底上的标签也清晰。"""
    b, g, r = int(bgr[0]), int(bgr[1]), int(bgr[2])
    return (0, 0, 0) if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else (255, 255, 255)


def draw_detections(frame: np.ndarray, dets: list["Detection"],
                    label_fn) -> np.ndarray:
    """统一画框：按类别分色、加粗边框、标签底色与类别一致。

    线宽随图片尺寸自适应，标签字号随画幅放大，大图上清楚可读；
    标签文字按底色亮度自动切黑白，避免浅色底上白字看不清。
    """
    h, w = frame.shape[:2]
    short = min(w, h)
    thick = max(5, int(round(short / 180)))          # 1080p -> 6，4K -> 12
    font_scale = 0.8 if short < 700 else 1.4         # 标签字号放大
    txt_thick = max(2, int(round(font_scale * 2)))   # 1080p -> 3，4K -> 3
    plotted = frame.copy()
    for d in dets:
        color = bgr_for_cls(d.cls_id)
        x1, y1 = int(round(d.x1)), int(round(d.y1))
        x2, y2 = int(round(d.x2)), int(round(d.y2))
        cv2.rectangle(plotted, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
        text = f"{label_fn(d.cls_id)} {d.conf:.2f}"
        (tw, th), base = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, txt_thick)
        pad = 4 + thick
        # 框贴顶时把标签放到框内下沿，避免被裁掉
        ty = y1 - pad if y1 - th - pad - base >= 0 else y1 + th + pad + base
        tx2 = min(w, x1 + tw + pad * 2)
        cv2.rectangle(plotted, (x1, ty - th - base - 2), (tx2, ty + 2),
                      color, -1)
        cv2.putText(plotted, text, (x1 + pad, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    text_color_for(color), txt_thick, cv2.LINE_AA)
    return plotted


@dataclass
class Detection:
    cls_id: int
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class Annotation:
    plotted: np.ndarray                    # BGR，绘制了检测框的图片
    lines: list[str] = field(default_factory=list)   # YOLO 格式 txt 行
    count: int = 0


class BaseDetector:
    """所有推理后端的统一接口。"""

    def __init__(self, names: dict[int, str] | None = None):
        self.names = names or {}

    def label(self, cls_id: int) -> str:
        name = self.names.get(cls_id, str(cls_id))
        # OpenCV putText 不支持中文，含非 ASCII 时回退为类别编号
        if not name.isascii():
            return f"id{cls_id}"
        return name

    def annotate(self, frame: np.ndarray, conf: float, iou: float) -> Annotation:
        raise NotImplementedError


class UltralyticsDetector(BaseDetector):
    """基于 ultralytics.YOLO 的后端。"""

    def __init__(self, model_path: str, names: dict[int, str] | None = None,
                 log: LogFn = noop_log):
        from ultralytics import YOLO
        self.log = log
        self.path = model_path
        self.model = YOLO(model_path)
        detected = getattr(self.model, "names", None)
        merged = dict(names or {})
        if isinstance(detected, dict) and detected:
            merged.update({int(k): str(v) for k, v in detected.items()})
        super().__init__(merged)
        log(f"已加载模型（ultralytics）：{Path(model_path).name}，类别数 {len(self.names)}")

    def annotate(self, frame: np.ndarray, conf: float, iou: float) -> Annotation:
        results = self.model.predict(source=frame, conf=conf, iou=iou, verbose=False)
        r = results[0]
        boxes = getattr(r, "boxes", None)
        dets: list[Detection] = []
        lines: list[str] = []
        if boxes is not None and len(boxes) > 0:
            try:
                xyxy = boxes.xyxy.cpu().numpy()
                xywhn = boxes.xywhn.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), (cx, cy, bw, bh), cf, cid in zip(
                        xyxy, xywhn, confs, cls_arr):
                    dets.append(Detection(int(cid), float(cf), float(x1), float(y1),
                                          float(x2), float(y2)))
                    lines.append(f"{int(cid)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            except Exception:
                dets = []
        # 不用 r.plot()：统一走 draw_detections，保证与 onnxruntime 后端
        # 同样的「加粗 + 按类别分色」样式
        plotted = draw_detections(frame, dets, self.label)
        return Annotation(plotted=plotted, lines=lines,
                          count=len(dets) or (len(boxes) if boxes is not None else 0))


class OnnxDetector(BaseDetector):
    """基于 onnxruntime 的轻量后端，支持标准 YOLOv8 detect 导出格式。

    支持输出形状：
      [1, 4+nc, N] / [1, N, 4+nc]   （原始 detect head，坐标在模型输入尺度上）
      [1, N, 6]                      （导出时带 NMS 的 end2end 格式）
    """

    def __init__(self, model_path: str, names: dict[int, str] | None = None,
                 log: LogFn = noop_log, use_cuda: bool = False,
                 cpu_limit: float | None = None):
        import onnxruntime as ort
        self.log = log
        self.path = model_path
        providers = ["CPUExecutionProvider"]
        if use_cuda:
            available = ort.get_available_providers()
            if "CUDAExecutionProvider" in available:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        # 限制 onnxruntime 推理线程数，避免默认吃满全部核心导致 CPU 过载。
        # 线程数按目标 CPU 上限占逻辑核心数的比例计算：
        #   cpu_limit=60、16 核 -> 约 9 线程；未指定时默认按 60% 处理。
        # 可用环境变量 VDT_CPU_LIMIT 覆盖（0 表示不限制线程）。
        import os
        limit = cpu_limit
        if limit is None:
            try:
                limit = float(os.environ.get("VDT_CPU_LIMIT", "60"))
            except (TypeError, ValueError):
                limit = 60.0
        ncores = os.cpu_count() or 4
        so = ort.SessionOptions()
        if limit and limit > 0:
            nthreads = max(1, int(round(ncores * min(100.0, limit) / 100.0)))
            nthreads = min(nthreads, ncores)
            so.intra_op_num_threads = nthreads      # 单次推理内部的并行线程
            so.inter_op_num_threads = 1             # 图级并行固定 1，避免叠乘
            log(f"  [CPU 限流] 推理线程限制为 {nthreads}/{ncores} 核"
                f"（目标 CPU ≤ {limit:.0f}%）")
        self.session = ort.InferenceSession(model_path, sess_options=so, providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = list(inp.shape)
        self.img_h = int(shape[2]) if len(shape) > 2 and isinstance(shape[2], int) and shape[2] > 0 else 640
        self.img_w = int(shape[3]) if len(shape) > 3 and isinstance(shape[3], int) and shape[3] > 0 else 640

        # ultralytics 导出 ONNX 时把 names 写进了 metadata_props；不填类别名文件时
        # 直接从模型里读，用户指定的 classes 文件仍然优先（可覆盖单个 ID）
        meta_names: dict[int, str] = {}
        try:
            meta = self.session.get_modelmeta().custom_metadata_map or {}
            meta_names = parse_names(meta.get("names"))
        except Exception:
            pass
        merged = dict(meta_names)
        merged.update(names or {})
        super().__init__(merged)
        log(f"已加载模型（onnxruntime）：{Path(model_path).name}，输入 {self.img_w}x{self.img_h}"
            + (f"，类别数 {len(merged)}" if merged else "，未内置类别名"))
        if merged:
            log("  模型类别：" + "，".join(f"{k}={v}" for k, v in sorted(merged.items())))

    @staticmethod
    def _letterbox(img: np.ndarray, target_w: int, target_h: int):
        h, w = img.shape[:2]
        r = min(target_h / h, target_w / w)
        nw, nh = round(w * r), round(h * r)
        dw, dh = (target_w - nw) / 2.0, (target_h - nh) / 2.0
        if (nw, nh) != (w, h):
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, bottom = round(dh - 0.1), round(dh + 0.1)
        left, right = round(dw - 0.1), round(dw + 0.1)
        img = cv2.copyMakeBorder(
            img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        return img, r, dw, dh

    def _decode(self, pred: np.ndarray, conf_thr: float, iou_thr: float,
                r: float, dw: float, dh: float, orig_w: int, orig_h: int) -> list[Detection]:
        p = np.squeeze(pred)
        if p.ndim != 2:
            return []
        # end2end（导出时已含 NMS）：[N, 6] -> x1,y1,x2,y2,score,cls_id
        # 注意：nc=2 的标准 detect head 也是 [N, 6]，用「最后一列是否为整数类别 ID」区分
        if p.shape[1] == 6 and p.shape[0] != 6:
            last_col = p[:, 5]
            looks_like_ids = (
                bool(np.all(np.abs(last_col - np.round(last_col)) < 1e-3))
                and float(last_col.min()) >= 0
            )
            if looks_like_ids:
                out = []
                for row in p:
                    score = float(row[4])
                    if score < conf_thr:
                        continue
                    x1 = (float(row[0]) - dw) / r
                    y1 = (float(row[1]) - dh) / r
                    x2 = (float(row[2]) - dw) / r
                    y2 = (float(row[3]) - dh) / r
                    out.append(Detection(int(row[5]), score,
                                         np.clip(x1, 0, orig_w), np.clip(y1, 0, orig_h),
                                         np.clip(x2, 0, orig_w), np.clip(y2, 0, orig_h)))
                return out

        # 若形状为 [4+nc, N] 则转置为 [N, 4+nc]
        if p.shape[1] < 5 or (p.shape[0] < p.shape[1] and p.shape[0] >= 5):
            p = p.T
        if p.shape[1] < 5:
            return []

        xywh = p[:, :4]
        cls_scores = p[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = np.max(cls_scores, axis=1)
        keep = confs >= conf_thr
        xywh, cls_ids, confs = xywh[keep], cls_ids[keep], confs[keep]
        if len(xywh) == 0:
            return []

        cx, cy, bw, bh = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
        x1 = (cx - bw / 2 - dw) / r
        y1 = (cy - bh / 2 - dh) / r
        x2 = (cx + bw / 2 - dw) / r
        y2 = (cy + bh / 2 - dh) / r
        boxes = [[float(a), float(b), float(c - a), float(d - b)]
                 for a, b, c, d in zip(x1, y1, x2, y2)]

        idx = cv2.dnn.NMSBoxes(boxes, confs.tolist(), float(conf_thr), float(iou_thr))
        if idx is None or len(idx) == 0:
            return []
        arr = np.asarray(idx)
        indices = arr[:, 0] if arr.ndim == 2 else arr.reshape(-1)

        out = []
        for i in indices:
            i = int(i)
            out.append(Detection(
                int(cls_ids[i]), float(confs[i]),
                float(np.clip(x1[i], 0, orig_w)), float(np.clip(y1[i], 0, orig_h)),
                float(np.clip(x2[i], 0, orig_w)), float(np.clip(y2[i], 0, orig_h)),
            ))
        return out

    def annotate(self, frame: np.ndarray, conf: float, iou: float) -> Annotation:
        h, w = frame.shape[:2]
        lb, r, dw, dh = self._letterbox(frame, self.img_w, self.img_h)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        blob = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        outputs = self.session.run(None, {self.input_name: blob})
        dets = self._decode(outputs[0], conf, iou, r, dw, dh, w, h)

        plotted = draw_detections(frame, dets, self.label)
        lines: list[str] = []
        for d in dets:
            cx = (d.x1 + d.x2) / 2 / w
            cy = (d.y1 + d.y2) / 2 / h
            bw = (d.x2 - d.x1) / w
            bh = (d.y2 - d.y1) / h
            lines.append(f"{d.cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        return Annotation(plotted=plotted, lines=lines, count=len(dets))


def parse_names(raw) -> dict[int, str]:
    """解析类别名，兼容 ultralytics 写进 ONNX metadata 的几种常见格式。

    {0: 'person', 1: 'car'}（Python 字面量）、{"0": "person"}（JSON）、
    ['person', 'car']（列表，行号即类别 ID）都能处理。
    """
    if not raw:
        return {}
    try:
        import ast
        import json
        if isinstance(raw, (dict, list, tuple)):
            d = raw
        else:
            s = str(raw).strip()
            try:
                d = ast.literal_eval(s)
            except Exception:
                d = json.loads(s)
        if isinstance(d, dict):
            return {int(k): str(v) for k, v in d.items()}
        if isinstance(d, (list, tuple)):
            return {i: str(v) for i, v in enumerate(d)}
    except Exception:
        pass
    return {}


def load_class_names(model_path: str, classes_file: str = "") -> dict[int, str]:
    """读取类别名：优先用户指定文件，其次模型同目录下的 class_names.txt / classes.txt。"""
    candidates = []
    if classes_file:
        candidates.append(Path(classes_file))
    base = Path(model_path).parent
    candidates += [base / "class_names.txt", base / "classes.txt"]
    for c in candidates:
        if c.is_file():
            try:
                lines = [ln.strip() for ln in c.read_text(encoding="utf-8").splitlines()]
                return {i: n for i, n in enumerate(lines) if n}
            except Exception:
                pass
    return {}


def build_detector(model_path: str, conf: float, iou: float,
                   log: LogFn = noop_log, classes_file: str = "",
                   use_cuda: bool = False,
                   cpu_limit: float | None = None) -> BaseDetector:
    """按可用性自动选择推理后端；模型路径为空时返回 None（仅抽帧模式）。"""
    if not model_path:
        return None
    p = Path(model_path)
    if not p.is_file():
        raise FileNotFoundError(f"模型文件不存在：{model_path}")

    names = load_class_names(model_path, classes_file)

    # 1) 优先 ultralytics（效果最好，自带 NMS）
    try:
        import ultralytics  # noqa: F401
        try:
            return UltralyticsDetector(model_path, names, log)
        except Exception as e:
            log(f"ultralytics 加载失败，尝试降级：{e}")
    except ImportError:
        log("未安装 ultralytics，尝试 onnxruntime 轻量后端。")

    # 2) ONNX 轻量后端
    if p.suffix.lower() == ".onnx":
        try:
            import onnxruntime  # noqa: F401
            return OnnxDetector(model_path, names, log, use_cuda,
                                cpu_limit=cpu_limit)
        except ImportError:
            pass
        raise RuntimeError(
            "当前模型是 .onnx，但既没有 ultralytics 也没有 onnxruntime。\n"
            "请执行：pip install onnxruntime opencv-python numpy"
        )

    raise RuntimeError(
        "当前模型需要 ultralytics（依赖 torch），但未安装或加载失败。\n"
        "方案 A：pip install ultralytics\n"
        "方案 B：把模型导出为 .onnx 后使用（只需 pip install onnxruntime）。\n"
        "在 ultralytics 中导出示例：\n"
        "  from ultralytics import YOLO\n"
        "  YOLO('best.pt').export(format='onnx')"
    )
