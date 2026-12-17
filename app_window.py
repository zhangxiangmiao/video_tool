# -*- coding: utf-8 -*-
"""VideoDataTool 独立应用窗口（Linux 原生 GTK + WebKit2）。

不用浏览器：一个真正的桌面窗口，内嵌 WebKit2 显示本地网页界面。
只负责「显示」，后端服务仍由 venv 里的 webui.py 提供。

必须用系统 Python 3 启动（它带 gi + WebKit2 的 typelib），例如：
    /usr/bin/python3 app_window.py http://127.0.0.1:8765/
"""
from __future__ import annotations

import sys


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765/"
    try:
        import gi
        gi.require_version("Gtk", "3.0")
        gi.require_version("WebKit2", "4.0")
        from gi.repository import Gtk, WebKit2, Gdk
    except Exception as e:
        print("[app_window] GTK/WebKit2 不可用：" + str(e))
        return 2

    win = Gtk.Window(title="视频数据处理工具 · VideoDataTool")
    win.set_default_size(1440, 900)
    # 关键：WM_CLASS 必须与收藏夹的 videodatool.desktop 一致，
    # 否则 GNOME 会把它当成另一个应用，在任务栏多生成一个图标。
    try:
        win.set_wmclass("videodatool", "VideoDataTool")
    except Exception:
        pass
    try:
        win.set_icon_name("videodatool")
    except Exception:
        pass
    win.connect("destroy", Gtk.main_quit)

    view = WebKit2.WebView()
    # 本地工具：允许访问本地文件与同源请求；不需要额外权限
    settings = view.get_settings()
    try:
        settings.set_property("enable-javascript", True)
        settings.set_property("allow-file-access-from-file-urls", True)
    except Exception:
        pass
    view.load_uri(url)

    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
    box.pack_start(view, True, True, 0)
    win.add(box)
    win.show_all()
    win.present()
    Gtk.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
