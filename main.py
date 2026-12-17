# -*- coding: utf-8 -*-
"""入口：不带参数启动图形界面；带参数走命令行。"""
from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) > 1:
        from video_tool.cli import main as cli_main
        return cli_main()

    try:
        import tkinter  # noqa: F401
    except ImportError:
        print("未检测到 tkinter，无法启动图形界面。", file=sys.stderr)
        print("原因：当前 PATH 里的 Python 缺少 tcl/tk 组件（精简版 / 嵌入式 Python 常见）。", file=sys.stderr)
        print("", file=sys.stderr)
        print("解决方式二选一：", file=sys.stderr)
        print("  Windows：从 https://www.python.org/downloads/ 安装官方完整版 Python", file=sys.stderr)
        print("           （建议 3.10~3.12），安装时勾选 tcl/tk and IDLE，再用它运行 run.bat", file=sys.stderr)
        print("  Ubuntu ：sudo apt install python3-tk", file=sys.stderr)
        print("  注意：tkinter 无法通过 pip 安装，必须随 Python 一起安装。", file=sys.stderr)
        print("", file=sys.stderr)
        print("推荐使用网页界面（不需要 tkinter）：双击 run.bat，或 python main.py web", file=sys.stderr)
        print("", file=sys.stderr)
        print("也可以直接用命令行模式，功能与图形界面完全一致：", file=sys.stderr)
        print("  python main.py --help", file=sys.stderr)
        print("  python main.py extract -i 视频文件夹 -o 输出文件夹 -m 模型.onnx", file=sys.stderr)
        print("  python main.py clean -l 输出文件夹/labeled -i 输出文件夹/images --apply", file=sys.stderr)
        return 1

    from video_tool.app import launch
    launch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
