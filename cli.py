# -*- coding: utf-8 -*-
"""命令行接口（无图形环境 / 批量脚本时使用）。

示例：
  python main.py extract --input ./videos --output ./dataset --model best.onnx --fps 2
  python main.py clean --labeled ./dataset/labeled --images ./dataset/images --apply
"""
from __future__ import annotations

import argparse
import sys

from .processor import ExtractConfig, run_extract
from .cleaner import CleanConfig, apply as clean_apply, scan as clean_scan


def _log(msg: str):
    print(msg, flush=True)


def _progress(ratio: float, msg: str):
    pass  # 命令行下用日志即可，避免刷屏


def cmd_extract(args) -> int:
    if args.fps is not None:
        mode, value = "fps", args.fps
    elif args.every_n_frames is not None:
        mode, value = "every_n_frames", args.every_n_frames
    elif args.seconds is not None:
        mode, value = "seconds", args.seconds
    else:
        mode, value = "fps", 1.0

    cfg = ExtractConfig(
        input_dir=args.input, output_dir=args.output,
        images_folder=args.images_folder, labeled_folder=args.labeled_folder,
        labels_folder=args.labels_folder,
        model_path=args.model or "", classes_file=args.classes or "",
        conf=args.conf, iou=args.iou, use_cuda=args.gpu,
        frame_mode=mode, frame_value=value,
        static_check=not args.no_static_check,
        static_threshold=args.static_threshold,
        static_change_ratio=args.static_change_ratio,
        static_samples=args.static_samples,
        image_ext=args.ext, jpeg_quality=args.quality,
        export_txt=args.export_txt, recursive=args.recursive,
    )
    stats = run_extract(cfg, log=_log, progress=_progress)
    _log(stats.summary)
    return 0 if stats.videos_failed == 0 else 2


def cmd_clean(args) -> int:
    cfg = CleanConfig(
        labeled_dir=args.labeled, images_dir=args.images,
        mode=args.mode, backup_root=args.backup or "",
        also_remove_orphan_labels=args.remove_orphan,
    )
    plan = clean_scan(cfg)
    _log("扫描结果：" + plan.summary)
    for f in plan.to_remove[:50]:
        _log("  将移除: " + str(f))
    if len(plan.to_remove) > 50:
        _log(f"  ... 共 {len(plan.to_remove)} 张")
    if plan.orphan_labeled:
        _log(f"孤立标注图 {len(plan.orphan_labeled)} 张（默认不处理）")
    if not args.apply:
        _log("当前为预览模式，未改动任何文件。加 --apply 才会真正执行。")
        return 0
    if not plan.to_remove:
        _log("无需清理。")
        return 0
    if args.mode == "delete":
        _log("⚠️ 彻底删除模式：文件不可恢复！")
        if not args.yes:
            ans = input("确认继续？输入 yes：").strip().lower()
            if ans != "yes":
                _log("已取消。")
                return 0
    stats = clean_apply(plan, cfg, log=_log)
    _log(f"完成：移除 {stats['removed']} 张，失败 {stats['failed']} 张，"
         f"备份目录 {stats['backup'] or '无'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="main.py",
        description="视频数据处理工具：静止检测 / 抽帧 / YOLOv8 自动标注 / 数据集同步清理",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="推荐用 run.bat / ./run.sh 或 python main.py web 启动网页界面；不带参数运行则尝试 tkinter 桌面窗口。",
    )
    sub = p.add_subparsers(dest="command")

    e = sub.add_parser("extract", help="功能一：视频 -> 图片 + 标注")
    e.add_argument("--input", "-i", required=True, help="视频文件夹")
    e.add_argument("--output", "-o", required=True, help="输出文件夹")
    e.add_argument("--model", "-m", default="", help="YOLOv8 模型 .pt/.onnx；留空=仅抽帧")
    e.add_argument("--classes", default="", help="类别名 txt（每行一个），可选")
    g = e.add_mutually_exclusive_group()
    g.add_argument("--fps", type=float, help="每秒抽 N 张（默认 1）")
    g.add_argument("--every-n-frames", type=int, help="每 N 帧抽 1 张")
    g.add_argument("--seconds", type=float, help="每 N 秒抽 1 张")
    e.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    e.add_argument("--iou", type=float, default=0.45, help="NMS IoU")
    e.add_argument("--no-static-check", action="store_true", help="关闭静止检测")
    e.add_argument("--static-threshold", type=float, default=2.0, help="平均帧差阈值")
    e.add_argument("--static-change-ratio", type=float, default=0.10, help="变化帧占比阈值")
    e.add_argument("--static-samples", type=int, default=8, help="静止检测采样帧数")
    e.add_argument("--ext", default=".jpg", choices=[".jpg", ".png"], help="图片格式")
    e.add_argument("--quality", type=int, default=95, help="JPEG 质量 1-100")
    e.add_argument("--export-txt", action="store_true", help="额外导出 YOLO 格式 txt 标签")
    e.add_argument("--recursive", action="store_true", help="包含子文件夹")
    e.add_argument("--gpu", action="store_true", help="优先使用 GPU")
    e.add_argument("--images-folder", default="images", help="原图子文件夹名")
    e.add_argument("--labeled-folder", default="labeled", help="标注图子文件夹名")
    e.add_argument("--labels-folder", default="labels", help="txt 标签子文件夹名")
    e.set_defaults(func=cmd_extract)

    c = sub.add_parser("clean", help="功能二：按带标签图片同步清理原图")
    c.add_argument("--labeled", "-l", required=True, help="带标签图片文件夹")
    c.add_argument("--images", "-i", required=True, help="原图文件夹")
    c.add_argument("--mode", choices=["trash", "delete"], default="trash",
                   help="trash=移动到 _discarded 备份（默认）；delete=彻底删除")
    c.add_argument("--backup", default="", help="备份根目录（默认在 images 同级）")
    c.add_argument("--remove-orphan", action="store_true", help="同时删除孤立标注图")
    c.add_argument("--apply", action="store_true", help="真正执行；不加则仅预览")
    c.add_argument("--yes", "-y", action="store_true", help="彻底删除时跳过交互确认")
    c.set_defaults(func=cmd_clean)

    def _web(args):
        from .webui import launch
        return launch(port=args.port, open_browser=not args.no_browser)

    w = sub.add_parser("web", help="启动本地网页界面（推荐，不需要 tkinter）")
    w.add_argument("--port", type=int, default=8765, help="监听端口，默认 8765")
    w.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    w.set_defaults(func=_web)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except KeyboardInterrupt:
        _log("已中断")
        return 130
    except Exception as exc:
        _log(f"[错误] {exc}")
        return 1
