# -*- coding: utf-8 -*-
"""窗口枚举 + 屏幕截图。纯 ctypes 实现，不需要 pywin32 / mss。

坐标全部是「物理像素」。程序启动时会开启 Per-Monitor DPI 感知，
这样截图坐标和 tkinter 窗口坐标是同一套，不会因为 125%/150% 缩放而错位。
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes as wt
from typing import List, Optional, Tuple

import numpy as np

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

SRCCOPY = 0x00CC0020
BI_RGB = 0
DIB_RGB_COLORS = 0
WDA_EXCLUDEFROMCAPTURE = 0x00000011
WDA_NONE = 0x00000000

# ---- 函数签名（64 位下句柄必须声明，否则会被截断成 int32） ----
user32.GetDC.restype = wt.HDC
user32.GetDC.argtypes = [wt.HWND]
user32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
user32.GetWindowTextLengthW.argtypes = [wt.HWND]
user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.IsWindowVisible.argtypes = [wt.HWND]
user32.IsIconic.argtypes = [wt.HWND]
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
user32.GetAncestor.restype = wt.HWND
user32.GetAncestor.argtypes = [wt.HWND, ctypes.c_uint]
user32.GetWindowLongW.restype = ctypes.c_long
user32.GetWindowLongW.argtypes = [wt.HWND, ctypes.c_int]
user32.SetWindowLongW.restype = ctypes.c_long
user32.SetWindowLongW.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_long]
user32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, wt.UINT]
user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
user32.SetForegroundWindow.argtypes = [wt.HWND]

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR,
                                               ctypes.POINTER(wt.DWORD)]
kernel32.CloseHandle.argtypes = [wt.HANDLE]
user32.SetWindowDisplayAffinity.argtypes = [wt.HWND, wt.DWORD]
user32.PrintWindow.argtypes = [wt.HWND, wt.HDC, wt.UINT]

gdi32.CreateCompatibleDC.restype = wt.HDC
gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
gdi32.CreateDIBSection.restype = wt.HBITMAP
gdi32.CreateDIBSection.argtypes = [
    wt.HDC, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD
]
gdi32.SelectObject.restype = wt.HGDIOBJ
gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
gdi32.BitBlt.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                         wt.HDC, ctypes.c_int, ctypes.c_int, wt.DWORD]
gdi32.GdiFlush.restype = wt.BOOL
gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wt.HDC]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
        ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
        ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG),
        ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 3)]


_DPI_DONE = False


def set_dpi_aware() -> None:
    """开启 DPI 感知，保证坐标 = 物理像素。"""
    global _DPI_DONE
    if _DPI_DONE:
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PER_MONITOR_AWARE
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass
    _DPI_DONE = True


def screen_size() -> Tuple[int, int]:
    set_dpi_aware()
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def exclude_from_capture(hwnd: int) -> bool:
    """让某个窗口不出现在截图里（覆盖层的箭头就不会污染棋盘识别）。"""
    try:
        return bool(user32.SetWindowDisplayAffinity(wt.HWND(hwnd), WDA_EXCLUDEFROMCAPTURE))
    except Exception:
        return False


def top_hwnd(hwnd: int) -> int:
    """取顶层祖先窗口（tkinter 的 winfo_id 常常是内层窗口）。"""
    try:
        top = user32.GetAncestor(wt.HWND(hwnd), 2)  # GA_ROOT
        return int(top) if top else int(hwnd)
    except Exception:
        return int(hwnd)


# --------------------------------------------------------------------------- 窗口


def window_title(hwnd: int) -> str:
    n = user32.GetWindowTextLengthW(wt.HWND(hwnd))
    if n <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(wt.HWND(hwnd), buf, n + 1)
    return buf.value


def window_pid(hwnd: int) -> int:
    pid = wt.DWORD()
    user32.GetWindowThreadProcessId(wt.HWND(hwnd), ctypes.byref(pid))
    return int(pid.value)


def client_rect(hwnd: int) -> Tuple[int, int, int, int]:
    """返回客户区在屏幕上的 (x, y, w, h)。"""
    r = wt.RECT()
    user32.GetClientRect(wt.HWND(hwnd), ctypes.byref(r))
    pt = wt.POINT(0, 0)
    user32.ClientToScreen(wt.HWND(hwnd), ctypes.byref(pt))
    return pt.x, pt.y, r.right - r.left, r.bottom - r.top


def process_exe(pid: int) -> str:
    """进程可执行文件名（如 AndroidEmulator.exe），用来分辨窗口属于谁。"""
    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(520)
        size = wt.DWORD(520)
        if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return buf.value.rsplit("\\", 1)[-1]
        return ""
    finally:
        kernel32.CloseHandle(h)


def list_windows(min_width: int = 120, min_height: int = 80) -> List[dict]:
    """列出所有可见的顶层窗口（过滤掉太小的工具窗口）。"""
    set_dpi_aware()
    out: List[dict] = []
    CB = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

    def _cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        title = window_title(hwnd)
        if not title.strip():
            return True
        x, y, w, h = client_rect(hwnd)
        if w < min_width or h < min_height:
            return True
        out.append({
            "hwnd": int(hwnd), "title": title, "pid": window_pid(hwnd),
            "exe": process_exe(window_pid(hwnd)),
            "x": x, "y": y, "w": w, "h": h,
        })
        return True

    user32.EnumWindows(CB(_cb), 0)
    return out


def find_window(*keywords: str) -> Optional[dict]:
    """按标题关键字找窗口（不区分大小写，全部命中优先）。"""
    wins = list_windows()
    kws = [k.lower() for k in keywords if k]
    for w in wins:
        t = w["title"].lower()
        if all(k in t for k in kws):
            return w
    return None


# --------------------------------------------------------------------------- 截图


class _DibCache:
    """复用 DIB 缓冲，避免每帧都新建位图。"""

    def __init__(self) -> None:
        self.size: Optional[Tuple[int, int]] = None
        self.memdc = None
        self.bmp = None
        self.ppv = ctypes.c_void_p()

    def ensure(self, screen_dc, w: int, h: int) -> None:
        if self.size == (w, h):
            return
        self.release()
        bi = BITMAPINFO()
        bi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bi.bmiHeader.biWidth = w
        bi.bmiHeader.biHeight = -h          # 负值 = 自上而下
        bi.bmiHeader.biPlanes = 1
        bi.bmiHeader.biBitCount = 32
        bi.bmiHeader.biCompression = BI_RGB
        self.memdc = gdi32.CreateCompatibleDC(screen_dc)
        self.bmp = gdi32.CreateDIBSection(screen_dc, ctypes.byref(bi), DIB_RGB_COLORS,
                                          ctypes.byref(self.ppv), None, 0)
        if not self.bmp:
            raise OSError("CreateDIBSection 失败")
        gdi32.SelectObject(self.memdc, self.bmp)
        self.size = (w, h)

    def release(self) -> None:
        if self.bmp:
            gdi32.DeleteObject(self.bmp)
        if self.memdc:
            gdi32.DeleteDC(self.memdc)
        self.bmp = None
        self.memdc = None
        self.size = None
        self.ppv = ctypes.c_void_p()


_dib = _DibCache()


def grab_rect(x: int, y: int, w: int, h: int) -> np.ndarray:
    """截取屏幕上一块矩形，返回 (h, w, 3) uint8 RGB 数组。"""
    if w <= 0 or h <= 0:
        raise ValueError("截图尺寸必须为正")
    screen_dc = user32.GetDC(None)
    if not screen_dc:
        raise OSError("GetDC 失败")
    try:
        _dib.ensure(screen_dc, w, h)
        ok = gdi32.BitBlt(_dib.memdc, 0, 0, w, h, screen_dc, x, y, SRCCOPY)
        if not ok:
            raise OSError("BitBlt 失败（可能超出屏幕范围）")
        gdi32.GdiFlush()
        raw = ctypes.string_at(_dib.ppv, w * h * 4)
    finally:
        user32.ReleaseDC(None, screen_dc)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)
    return arr[:, :, 2::-1].copy()          # BGRA -> RGB


def grab_window(hwnd: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """截取窗口客户区，返回 (图像, 客户区左上角屏幕坐标)。"""
    if user32.IsIconic(wt.HWND(hwnd)):
        raise RuntimeError("目标窗口已最小化")
    x, y, w, h = client_rect(hwnd)
    return grab_rect(x, y, w, h), (x, y)


def activate(hwnd: int) -> None:
    try:
        if user32.IsIconic(wt.HWND(hwnd)):
            user32.ShowWindow(wt.HWND(hwnd), 9)  # SW_RESTORE
        user32.SetForegroundWindow(wt.HWND(hwnd))
    except Exception:
        pass
