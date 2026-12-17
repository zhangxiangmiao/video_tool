# -*- coding: utf-8 -*-
"""系统资源监测：整机 CPU / 内存占用 + 本服务进程内存（纯标准库，无第三方依赖）。

绿色包里没有 psutil，这里用 ctypes 调用系统 API（Windows）或读取 /proc（Linux），
取不到时降级为基于进程 CPU 时间的估算，保证任何环境都能返回可用数值。
"""
from __future__ import annotations

import ctypes
import os
import threading
import time


# ---------------------------------------------------------------- Windows
class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _ft(v: _FILETIME) -> int:
    return (v.dwHighDateTime << 32) | v.dwLowDateTime


def _win_cpu_times():
    idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    fn = k32.GetSystemTimes
    fn.argtypes = [ctypes.POINTER(_FILETIME)] * 3
    fn.restype = ctypes.c_int
    if not fn(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None
    return _ft(idle), _ft(kernel), _ft(user)


def _win_mem():
    m = _MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    fn = k32.GlobalMemoryStatusEx
    fn.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
    fn.restype = ctypes.c_int
    if not fn(ctypes.byref(m)):
        return None
    total = int(m.ullTotalPhys)
    avail = int(m.ullAvailPhys)
    return total, total - avail, int(m.dwMemoryLoad)


def _win_proc_mem():
    """64 位下必须显式声明 argtypes，否则句柄被截断导致调用失败。"""
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        h = k32.GetCurrentProcess()
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        fn = psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                       ctypes.c_ulong]
        fn.restype = ctypes.c_int
        if fn(h, ctypes.byref(pmc), pmc.cb):
            return int(pmc.WorkingSetSize)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------- Linux / 其它
def _linux_cpu():
    with open("/proc/stat", "r", encoding="ascii") as f:
        parts = f.readline().split()
    vals = [int(x) for x in parts[1:]]
    total = sum(vals)
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)  # idle + iowait
    return total, idle


def _linux_mem():
    info = {}
    with open("/proc/meminfo", "r", encoding="ascii") as f:
        for line in f:
            k, _, v = line.partition(":")
            info[k] = int(v.strip().split()[0]) * 1024  # kB -> B
    total = info.get("MemTotal", 0)
    avail = info.get("MemAvailable", info.get("MemFree", 0))
    used = max(0, total - avail)
    return total, used, (round(used / total * 100, 1) if total else 0.0)


def _linux_proc_mem():
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as f:
            pages = int(f.read().split()[1])   # resident pages
        return pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        try:
            import resource
            return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        except Exception:
            return None


class SysMon:
    """每次 sample() 返回一份资源快照；内部按 0.8 秒节流，避免频繁调用系统 API。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._last = 0.0
        self._cache = {"cpu": 0.0, "mem": 0.0, "mem_used": 0.0,
                       "mem_total": 0.0, "proc_mem": 0.0, "proc_cpu": 0.0}
        self._prev_win = None
        if os.name == "nt":
            try:
                self._prev_win = _win_cpu_times()
            except Exception:
                pass
        self._prev_lx = None
        try:
            self._prev_lx = _linux_cpu() if os.name != "nt" else None
        except Exception:
            pass
        self._prev_pt = time.process_time()
        self._prev_wt = time.perf_counter()

    def sample(self) -> dict:
        with self._lock:
            now = time.perf_counter()
            if self._cache and now - self._last < 0.8:
                return dict(self._cache)
            self._last = now
            r = dict(self._cache)
            try:
                # 进程 CPU（相对单核）：所有平台可用
                pt, wt = time.process_time(), now
                dpt, dwt = pt - self._prev_pt, wt - self._prev_wt
                self._prev_pt, self._prev_wt = pt, wt
                r["proc_cpu"] = round(max(0.0, dpt / dwt * 100), 1) if dwt > 0 else 0.0

                if os.name == "nt":
                    try:
                        cur = _win_cpu_times()
                        if cur and self._prev_win:
                            di = cur[0] - self._prev_win[0]
                            dt = (cur[1] - self._prev_win[1]) + (cur[2] - self._prev_win[2])
                            if dt > 0:
                                r["cpu"] = round(max(0.0, min(100.0, (1 - di / dt) * 100)), 1)
                        self._prev_win = cur
                    except Exception:
                        pass
                    try:
                        mem = _win_mem()
                        if mem:
                            total, used, pct = mem
                            r["mem"] = float(pct)
                            r["mem_total"] = round(total / (1024 ** 3), 2)
                            r["mem_used"] = round(used / (1024 ** 3), 2)
                    except Exception:
                        pass
                    try:
                        pm = _win_proc_mem()
                        if pm is not None:
                            r["proc_mem"] = round(pm / (1024 ** 2), 1)
                    except Exception:
                        pass
                else:
                    cur = _linux_cpu()
                    if cur and self._prev_lx:
                        dt = cur[0] - self._prev_lx[0]
                        di = cur[1] - self._prev_lx[1]
                        r["cpu"] = round(max(0.0, min(100.0, (1 - di / dt) * 100)), 1) if dt > 0 else 0.0
                    self._prev_lx = cur
                    try:
                        total, used, pct = _linux_mem()
                        r["mem"] = float(pct)
                        r["mem_total"] = round(total / (1024 ** 3), 2)
                        r["mem_used"] = round(used / (1024 ** 3), 2)
                    except Exception:
                        pass
                    pm = _linux_proc_mem()
                    if pm is not None:
                        r["proc_mem"] = round(pm / (1024 ** 2), 1)
            except Exception:
                pass
            self._cache = r
            return dict(r)


SYSMON = SysMon()


class CpuLimiter:
    """反馈式 CPU 限流：仅在 CPU 超过阈值时短暂休眠，把整机占用压到目标以下。

    与「固定占空比 sleep」不同，这里只在超限时才让出时间片，CPU 有富余时不拖慢
    速度。采样复用 SysMon（整机 CPU，0.8s 节流），每帧调用一次 wait()。

    limit <= 0 或 >= 100 表示不启用。
    """

    def __init__(self, limit: float = 0.0, monitor: SysMon | None = None,
                 log=None):
        self.limit = float(limit or 0)
        self.mon = monitor or SYSMON
        self.log = log
        self.total_sleep = 0.0
        self._warned = False

    @property
    def enabled(self) -> bool:
        return 0 < self.limit < 100

    def wait(self) -> float:
        """按当前整机 CPU 决定休眠时长；返回本次休眠秒数。"""
        if not self.enabled:
            return 0.0
        try:
            cpu = float(self.mon.sample().get("cpu", 0.0) or 0.0)
        except Exception:
            return 0.0
        over = cpu - self.limit
        if over <= 0:
            return 0.0
        # 超出越多休眠越久，上限 0.2s，避免长时间卡住导致进度停滞
        delay = min(0.2, 0.01 + over / 100.0 * 0.35)
        try:
            time.sleep(delay)
        except Exception:
            return 0.0
        self.total_sleep += delay
        if self.log and not self._warned:
            self._warned = True
            self.log(f"[CPU 限流] 整机 CPU {cpu:.0f}% 超过目标 {self.limit:.0f}%，"
                     f"已启用逐帧节流")
        return delay
