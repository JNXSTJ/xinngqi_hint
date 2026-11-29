# -*- coding: utf-8 -*-
"""常驻置顶的提示层：在棋盘上画一个箭头 + 文字说明。

关键点：
* 窗口用 `-transparentcolor` 抠掉底色，只留箭头/文字；
* 设 `WS_EX_TRANSPARENT`，鼠标点击穿透到下面的游戏窗口，不挡你操作；
* 设 `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`，截图时看不到这一层，
  否则箭头会被自己截进去，污染下一帧的识别。这个必须在窗口已显示时设置，
  所以每次 show() 都重设一次。
"""
from __future__ import annotations

import math
import tkinter as tk
from typing import Tuple

from . import boardview as bv
from . import capture

TRANSPARENT = "#010203"       # 抠图色（正常画面不会用到这么暗的纯色）

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

user32 = capture.user32


class Overlay:
    def __init__(self, master: tk.Misc) -> None:
        self.win = tk.Toplevel(master)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-transparentcolor", TRANSPARENT)
        self.canvas = tk.Canvas(self.win, bg=TRANSPARENT, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.hwnd = self._top_hwnd()
        self.hide()

    def _top_hwnd(self) -> int:
        """tk 的 winfo_id 是内层窗口；真正能被系统识别为「顶层窗口」的是 wm_frame。"""
        try:
            frame = self.win.wm_frame()
            if frame:
                return int(frame, 16)
        except Exception:
            pass
        return capture.top_hwnd(int(self.win.winfo_id()))

    # ------------------------------------------------------------------ 样式
    def _apply_styles(self) -> None:
        h = self.hwnd
        style = user32.GetWindowLongW(h, GWL_EXSTYLE)
        style |= WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        user32.SetWindowLongW(h, GWL_EXSTYLE, style)
        # 截图时排除自己：窗口被隐藏时设置无效，所以每次显示都重设
        capture.exclude_from_capture(h)

    def hide(self) -> None:
        self.win.withdraw()

    def show(self) -> None:
        if not self.win.winfo_viewable():
            self.win.deiconify()
        self.win.attributes("-topmost", True)
        self.win.update_idletasks()
        # tk 每次映射窗口都可能生成新的 frame 窗口，句柄必须重新取
        self.hwnd = self._top_hwnd()
        self._apply_styles()

    def place(self, x: int, y: int, w: int, h: int) -> None:
        self.win.geometry(f"{max(1, w)}x{max(1, h)}+{max(0, x)}+{max(0, y)}")

    # ------------------------------------------------------------------ 绘图
    def clear(self) -> None:
        self.canvas.delete("all")

    def draw_hint(self, view: bv.BoardView, origin: Tuple[int, int],
                  move: Tuple[int, int], text: str = "", sub: str = "",
                  flipped: bool = False) -> None:
        """在棋盘上画出建议走法。origin = 棋盘外框相对提示层左上角的偏移。"""
        self.clear()
        ox, oy = origin
        f, t = move
        fs, ts = bv.sq_visual(f, flipped), bv.sq_visual(t, flipped)
        ax, ay = view.center_px(bv.rank_of(fs), bv.file_of(fs))
        bx, by = view.center_px(bv.rank_of(ts), bv.file_of(ts))
        ax, ay, bx, by = ax + ox, ay + oy, bx + ox, by + oy

        cell = view.cell_px()
        r = cell * 0.42
        # 起点：双色圆环
        self.canvas.create_oval(ax - r, ay - r, ax + r, ay + r, outline="#FFFFFF", width=3)
        self.canvas.create_oval(ax - r, ay - r, ax + r, ay + r, outline="#E53935", width=6)
        self._arrow(ax, ay, bx, by, cell)
        if text:
            self._label(view, ox, oy, cell, text, sub)

    def _arrow(self, ax: float, ay: float, bx: float, by: float, cell: float) -> None:
        dx, dy = bx - ax, by - ay
        d = math.hypot(dx, dy) or 1.0
        ux, uy = dx / d, dy / d
        pad_s, pad_e = cell * 0.30, cell * 0.34      # 两端留空，别把棋子盖住
        x1, y1 = ax + ux * pad_s, ay + uy * pad_s
        x2, y2 = bx - ux * pad_e, by - uy * pad_e
        for color, width in (("#FFFFFF", 11), ("#E53935", 6)):
            self.canvas.create_line(x1, y1, x2, y2, fill=color, width=width,
                                    capstyle="round", arrow="last",
                                    arrowshape=(cell * 0.5, cell * 0.6, cell * 0.26))
        r = cell * 0.13
        self.canvas.create_oval(bx - r, by - r, bx + r, by + r, fill="#E53935",
                                outline="#FFFFFF", width=2)

    def _label(self, view: bv.BoardView, ox: int, oy: int, cell: float,
               text: str, sub: str) -> None:
        """文字尽量放在「永远没有棋子」的地方：棋盘上方，或者楚河汉界那条空带子。"""
        if view.y > cell * 1.15:                      # 上方有空间
            cx, cy, anchor = ox + view.x + view.w - cell * 1.9, oy + view.y - cell * 0.55, "sw"
        else:                                          # 只有棋盘，放进楚河汉界
            cx, cy, anchor = ox + view.x + view.w / 2, oy + view.y + 4.5 * cell, "center"

        pad = 9
        tid = self.canvas.create_text(cx, cy, text=text, anchor=anchor, fill="#FFFFFF",
                                      font=("Microsoft YaHei UI", -int(cell * 0.42), "bold"))
        x0, y0, x1, y1 = self.canvas.bbox(tid)
        box = self.canvas.create_rectangle(x0 - pad, y0 - pad // 2, x1 + pad, y1 + pad // 2,
                                           fill="#D32F2F", outline="#FFFFFF", width=2)
        self.canvas.tag_lower(box, tid)
        if sub:
            sid = self.canvas.create_text((x0 + x1) / 2, y1 + pad * 0.8, text=sub,
                                          anchor="n", fill="#FFFFFF",
                                          font=("Microsoft YaHei UI", -int(cell * 0.26)))
            bx0, by0, bx1, by1 = self.canvas.bbox(sid)
            box2 = self.canvas.create_rectangle(bx0 - pad, by0 - 4, bx1 + pad, by1 + 3,
                                                fill="#263238", outline="")
            self.canvas.tag_lower(box2, sid)

    def message(self, msg: str, color: str = "#263238") -> None:
        """没有箭头时在左上角显示一条状态。"""
        self.clear()
        tid = self.canvas.create_text(24, 24, text=msg, anchor="nw", fill="#FFFFFF",
                                      font=("Microsoft YaHei UI", -22, "bold"))
        x0, y0, x1, y1 = self.canvas.bbox(tid)
        box = self.canvas.create_rectangle(x0 - 12, y0 - 8, x1 + 12, y1 + 8,
                                           fill=color, outline="")
        self.canvas.tag_lower(box, tid)
