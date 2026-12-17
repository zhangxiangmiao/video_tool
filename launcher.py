# -*- coding: utf-8 -*-
"""绿色包启动器。

- 先探测 8765~8774 是否已有本工具服务；有则直接打开网页，不重复启动；
- 没有则启动本地服务并自动打开浏览器；
- pythonw.exe（无控制台）下把 stdout/stderr 落到 运行日志.txt；
- 记录 service.pid 供「停止服务.bat」精确结束进程。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback
import urllib.request
import webbrowser
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
LOG_FILE = ROOT / "运行日志.txt"
PID_FILE = ROOT / "service.pid"
PORTS = range(8765, 8775)
NO_BROWSER = os.environ.get("VDT_NO_BROWSER") == "1"
VERSION = "1.15.7"         # 与 webui.APP_VERSION 保持一致
ROOT_STR = str(ROOT.resolve()).lower()


def _setup_io() -> None:
    """pythonw.exe 下 sys.stdout/stderr 为 None，重定向到日志文件。"""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        f = open(LOG_FILE, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = f
        if sys.stderr is None:
            sys.stderr = f
    except Exception:
        pass


def _gtk_app() -> str:
    """返回 (系统python, app_window.py)，用于启动原生 GTK 独立窗口。"""
    app = APP_DIR / "app_window.py"
    if not app.is_file() or os.name == "nt":
        return ""
    for py in ("/usr/bin/python3", "/usr/bin/python"):
        if Path(py).is_file():
            return py + "|" + str(app)
    return ""


def _app_browser() -> str:
    """找一个支持 --app（独立应用窗口）的浏览器可执行文件（回退用）。"""
    candidates = []
    if os.name == "nt":
        for base in (os.environ.get("ProgramFiles(x86)", ""),
                     os.environ.get("ProgramFiles", ""),
                     os.environ.get("LOCALAPPDATA", "")):
            if not base:
                continue
            candidates += [
                Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe",
            ]
    else:
        for p in ("/opt/microsoft/msedge/msedge", "/usr/bin/google-chrome",
                  "/usr/bin/chromium", "/usr/bin/chromium-browser"):
            if Path(p).is_file():
                candidates.append(Path(p))
    for exe in candidates:
        try:
            if Path(exe).is_file():
                return str(exe)
        except Exception:
            pass
    return ""


def _open(url: str) -> None:
    if NO_BROWSER:
        print("[launcher] VDT_NO_BROWSER=1，跳过打开界面：" + url)
        return
    # 首选：GTK 原生应用窗口（不是浏览器，无地址栏 / 标签栏）
    gtk = _gtk_app()
    if gtk:
        py, app = gtk.split("|", 1)
        try:
            subprocess.Popen([py, app, url],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL,
                             stdin=subprocess.DEVNULL,
                             start_new_session=True)
            return
        except Exception as e:
            print("[launcher] GTK 应用窗口启动失败，回退浏览器：" + str(e))
    # 回退：Edge/Chrome 的 --app 窗口
    exe = _app_browser()
    if exe:
        try:
            subprocess.Popen([exe, "--app=" + url, "--no-first-run",
                              "--no-default-browser-check",
                              "--window-size=1400,900",
                              "--user-data-dir=" + str(ROOT / ".app-browser")],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL,
                             stdin=subprocess.DEVNULL,
                             start_new_session=True)
            return
        except Exception as e:
            print("[launcher] 应用窗口打开失败，回退浏览器：" + str(e))
    try:
        webbrowser.open(url)
    except Exception as e:
        print("[launcher] 打开界面失败，请手动访问 " + url + "（" + str(e) + "）")


def _port_pid(port: int) -> int:
    """用 netstat 找出监听该端口的进程号（Windows 自带命令，无第三方依赖）。"""
    if os.name != "nt":
        return 0
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "tcp"],
                             capture_output=True, timeout=5).stdout.decode("utf-8", "ignore")
    except Exception:
        return 0
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 4 and "LISTENING" in line and parts[1].endswith(":" + str(port)):
            try:
                return int(parts[-1])
            except ValueError:
                pass
    return 0


def _kill_pid(pid: int) -> bool:
    if not pid or pid == os.getpid():
        return False
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           capture_output=True, timeout=8)
            return True
        # POSIX：先 SIGTERM，1.5 秒后仍在则 SIGKILL
        import signal
        import time as _t
        os.kill(pid, signal.SIGTERM)
        for _ in range(15):
            _t.sleep(0.1)
            try:
                os.kill(pid, 0)
            except OSError:
                return True
        os.kill(pid, signal.SIGKILL)
        return True
    except Exception:
        return False


def _stop_legacy(port: int, data: dict) -> None:
    """停掉旧版本（或来自其它目录）的服务，让当前目录的新版本接管端口。"""
    import time as _t
    pid = 0
    try:
        pid = int(data.get("pid") or 0)
    except (TypeError, ValueError):
        pid = 0
    if not pid:
        pid = _port_pid(port)
    if pid:
        print("[launcher] 检测到旧版本服务，正在停止进程 PID=%d …" % pid)
        _kill_pid(pid)
    root = str(data.get("root") or "")
    if root and root.lower().replace("\\", "/").rstrip("/") != ROOT_STR.replace("\\", "/").rstrip("/"):
        try:
            (Path(root) / "service.pid").unlink(missing_ok=True)
        except Exception:
            pass
    # 等端口释放，避免新服务被迫顺延到下一个端口
    for _ in range(12):
        try:
            with urllib.request.urlopen(
                "http://127.0.0.1:%d/api/health" % port, timeout=0.25
            ) as r:
                r.read(64)
        except Exception:
            return
        _t.sleep(0.25)


def _probe_existing() -> str | None:
    """找到同版本、同目录的已运行服务则返回 URL；旧版本一律先停掉。"""
    for port in PORTS:
        try:
            with urllib.request.urlopen(
                "http://127.0.0.1:%d/api/health" % port, timeout=0.3
            ) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception:
            continue
        if data.get("service") != "VideoDataTool":
            continue
        root = str(data.get("root") or "").lower().replace("\\", "/").rstrip("/")
        same = (data.get("version") == VERSION and
                root == ROOT_STR.replace("\\", "/").rstrip("/"))
        if same:
            return "http://127.0.0.1:%d" % port
        _stop_legacy(port, data)
    return None


def main() -> int:
    _setup_io()
    os.chdir(APP_DIR)
    sys.path.insert(0, str(APP_DIR))

    url = _probe_existing()
    if url:
        print("[launcher] 已有服务在运行，直接打开网页：" + url)
        _open(url)
        return 0

    try:
        PID_FILE.write_text(str(os.getpid()), encoding="ascii")
    except Exception:
        pass
    try:
        from video_tool.webui import launch
        return launch(port=8765, open_browser=not NO_BROWSER, opener=_open)
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        try:
            PID_FILE.unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
