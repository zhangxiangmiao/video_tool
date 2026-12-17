# -*- coding: utf-8 -*-
"""通用工具层。

Windows 下 OpenCV 的 imread / imwrite / VideoCapture 对含中文的路径支持不稳定，
这里统一封装为基于 numpy 文件流的读写，并给 VideoCapture 增加目录切换回退。
"""
from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

VIDEO_EXTS = {
    ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm",
    ".m4v", ".ts", ".mpg", ".mpeg", ".3gp", ".mp4v",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

LogFn = Callable[[str], None]

# os.chdir 是进程级状态，多线程下必须串行化
_CWD_LOCK = threading.Lock()


def noop_log(msg: str) -> None:
    """默认空日志回调。"""
    return None


def imread(path) -> np.ndarray | None:
    """读取图片，兼容中文 / 空格路径。"""
    p = str(path)
    try:
        data = np.fromfile(p, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        try:
            return cv2.imread(p, cv2.IMREAD_COLOR)
        except Exception:
            return None


def imwrite(path, img: np.ndarray, quality: int = 95) -> bool:
    """写入图片，兼容中文 / 空格路径；自动创建父目录。"""
    p = str(path)
    ext = Path(p).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
        ext = ".jpg"
    if ext in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    elif ext == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    else:
        params = []
    try:
        ok, buf = cv2.imencode(ext, img, params)
        if not ok:
            return False
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        buf.tofile(p)
        return True
    except Exception:
        try:
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            return cv2.imwrite(p, img, params)
        except Exception:
            return False


def open_video_capture(path):
    """打开视频，返回 cv2.VideoCapture 或 None（兼容中文路径）。"""
    p = str(path)
    try:
        cap = cv2.VideoCapture(p)
        if cap.isOpened():
            return cap
        cap.release()
    except Exception:
        pass

    # 回退：切到文件所在目录，用纯文件名打开（Windows + 旧版 OpenCV 常见解法）
    with _CWD_LOCK:
        old_cwd = ""
        try:
            old_cwd = os.getcwd()
            parent = str(Path(p).resolve().parent)
            os.chdir(parent)
            cap = cv2.VideoCapture(Path(p).name)
            if cap.isOpened():
                return cap
            cap.release()
        except Exception:
            pass
        finally:
            if old_cwd:
                try:
                    os.chdir(old_cwd)
                except Exception:
                    pass
    return None


def list_videos(folder, recursive: bool = False) -> list[Path]:
    """枚举文件夹下的视频，按名称排序。"""
    root = Path(folder)
    if not root.is_dir():
        return []
    it = root.rglob("*") if recursive else root.iterdir()
    return sorted(
        f for f in it
        if f.is_file() and f.suffix.lower() in VIDEO_EXTS and not f.name.startswith(".")
    )


def list_images(folder) -> list[Path]:
    """枚举文件夹下的图片，按名称排序。"""
    root = Path(folder)
    if not root.is_dir():
        return []
    return sorted(
        f for f in root.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS and not f.name.startswith(".")
    )


def safe_stem(name: str) -> str:
    """清洗成安全的文件名前缀（保留中文与字母数字）。"""
    s = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", str(name))
    s = re.sub(r"\s+", "_", s).strip("._ ")
    return s or "video"


def human_seconds(sec: float) -> str:
    sec = max(0.0, float(sec))
    if sec < 60:
        return f"{sec:.1f} 秒"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{int(m)} 分 {s:.0f} 秒"
    h, m = divmod(m, 60)
    return f"{int(h)} 小时 {int(m)} 分"


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
