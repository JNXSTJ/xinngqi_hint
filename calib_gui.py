# -*- coding: utf-8 -*-
"""标定用的「框选棋盘」窗口：支持两种操作，都很直观

* **点两个角**（推荐）：先点棋盘左上角那条线的交叉点，再点右下角的交叉点；
* **直接拖框**：按住左键从左上角拖到右下角。

两种方式都会实时画出 9×10 的网格预览，你能直接看出格线有没有贴住棋盘的线。
"""
from __future__ import annotations

import tkinter as tk
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageTk

from . import boardview as bv

MAX_W, MAX_H = 1180, 720
GRID_COLOR = "#00E5FF"


class RectPicker(tk.Toplevel):
    """返回框在「原图坐标」里的 (x, y, w, h)。取消返回 None。"""

    def __init__(self, master: tk.Misc, frame: np.ndarray, title: str = "框选棋盘") -> None:
        super().__init__(master)
        self.title(title)
        self.attributes("-topmost", True)
        self.resizable(False, False)
        self.result: Optional[Tuple[float, float, float, float]] = None
        self._frame = frame
        fh, fw = frame.shape[:2]
        self.scale = min(MAX_W / fw, MAX_H / fh, 1.0)
        self.disp_w = max(1, int(fw * self.scale))
        self.disp_h = max(1, int(fh * self.scale))

        pil = Image.fromarray(frame).resize((self.disp_w, self.disp_h), Image.BILINEAR)
        self._tkimg = ImageTk.PhotoImage(pil)

        tk.Label(self, justify="left", fg="#333", font=("Microsoft YaHei UI", 10),
                 text="用法：① 点棋盘左上角的交叉点 → ② 点右下角的交叉点（也可以直接按住左键拖一个框）。\n"
                      "松手后会画出蓝色网格预览，格线和棋盘线重合就对了。").pack(anchor="w", padx=10, pady=(8, 4))
        self.canvas = tk.Canvas(self, width=self.disp_w, height=self.disp_h, cursor="crosshair",
                                highlightthickness=1, highlightbackground="#888")
        self.canvas.pack(padx=10)
        self.canvas.create_image(0, 0, anchor="nw", image=self._tkimg)
        self.pts: List[Tuple[float, float]] = []
        self.rect: Optional[Tuple[float, float, float, float]] = None
        self._press: Optional[Tuple[float, float]] = None
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Motion>", self._on_motion)

        bar = tk.Frame(self)
        bar.pack(fill="x", padx=10, pady=8)
        self.info = tk.Label(bar, text="请点击棋盘左上角的交叉点", fg="#666")
        self.info.pack(side="left")
        tk.Button(bar, text="取消", width=8, command=self._cancel).pack(side="right")
        self.ok_btn = tk.Button(bar, text="确定", width=8, state="disabled", command=self._ok)
        self.ok_btn.pack(side="right", padx=6)
        tk.Button(bar, text="重选", width=8, command=self._reset).pack(side="right", padx=6)

        self.bind("<Escape>", lambda e: self._cancel())
        self.bind("<Return>", lambda e: self._ok())
        self.grab_set()
        self.transient(master)

    # ---------------------------------------------------------------- 交互
    def _on_motion(self, e) -> None:
        if self._press:
            self._set_rect_from_drag(self._press, (e.x, e.y))

    def _on_press(self, e) -> None:
        self._press = (e.x, e.y)

    def _on_release(self, e) -> None:
        if not self._press:
            return
        x0, y0 = self._press
        self._press = None
        if abs(e.x - x0) > 8 or abs(e.y - y0) > 8:      # 拖框
            self.pts = []
            self._set_rect_from_drag((x0, y0), (e.x, e.y))
            return
        # 单击：当成一个角点
        if len(self.pts) >= 2:
            self.pts = []
        self.pts.append((e.x, e.y))
        if len(self.pts) == 2:
            (ax, ay), (bx, by) = self.pts
            self._set_rect(abs(ax - bx), abs(ay - by), min(ax, bx), min(ay, by))
        else:
            self._draw_marks()
            self.info.config(text="已记下左上角，再点右下角的交叉点")

    def _set_rect_from_drag(self, a, b) -> None:
        x0, y0 = min(a[0], b[0]), min(a[1], b[1])
        self._set_rect(abs(b[0] - a[0]), abs(b[1] - a[1]), x0, y0)

    def _set_rect(self, w: float, h: float, x: float, y: float) -> None:
        self._draw(w, h, x, y)

    def _reset(self) -> None:
        self.pts = []
        self.rect = None
        self.canvas.delete("overlay")
        self.info.config(text="请点击棋盘左上角的交叉点")
        self.ok_btn.config(state="disabled")

    # ---------------------------------------------------------------- 画
    def _draw_marks(self) -> None:
        self.canvas.delete("overlay")
        r = 9
        for (x, y) in self.pts:
            self.canvas.create_line(x - r, y, x + r, y, fill="#FF1744", width=2, tags="overlay")
            self.canvas.create_line(x, y - r, x, y + r, fill="#FF1744", width=2, tags="overlay")

    def _draw(self, w: float, h: float, x: float, y: float) -> None:
        self.canvas.delete("overlay")
        if w < 40 or h < 40:
            return
        self.rect = (x, y, w, h)
        r = 9
        for (px, py) in self.pts:
            self.canvas.create_line(px - r, py, px + r, py, fill="#FF1744", width=2, tags="overlay")
            self.canvas.create_line(px, py - r, px, py + r, fill="#FF1744", width=2, tags="overlay")
        self.canvas.create_rectangle(x, y, x + w, y + h, outline=GRID_COLOR, width=2, tags="overlay")
        # 9 竖线 + 10 横线预览
        for i in range(bv.FILES):
            gx = x + i * w / (bv.FILES - 1)
            self.canvas.create_line(gx, y, gx, y + h, fill=GRID_COLOR, width=1, tags="overlay")
        for j in range(bv.RANKS):
            gy = y + j * h / (bv.RANKS - 1)
            self.canvas.create_line(x, gy, x + w, gy, fill=GRID_COLOR, width=1, tags="overlay")
        cell = w / (bv.FILES - 1)
        self.info.config(text=f"框: ({x:.0f},{y:.0f}) {w:.0f}×{h:.0f}   每格 {cell:.1f}px   "
                              f"（格线和棋盘线重合才能认准）")
        self.ok_btn.config(state="normal")

    # ---------------------------------------------------------------- 收尾
    def _ok(self) -> None:
        if not self.rect:
            return
        x, y, w, h = self.rect
        s = self.scale
        self.result = (x / s, y / s, w / s, h / s)
        self.destroy()

    def _cancel(self) -> None:
        self.result = None
        self.destroy()
