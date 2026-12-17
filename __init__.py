# -*- coding: utf-8 -*-
"""VideoDataTool 核心包：视频/图片批处理与 YOLOv8 检测工具。

从 utils 暴露常用便捷函数；检测器见 video_tool.detector。
"""
from .utils import imread, imwrite, list_images, list_videos

__version__ = "1.0.0"

__all__ = ["imread", "imwrite", "list_images", "list_videos"]
