# -*- coding: utf-8 -*-
"""把识别结果画到截图上，方便肉眼校对（标定后、或出问题时看一眼）。"""
from __future__ import annotations

import os
from typing import List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import boardview as bv

FONT = r"C:\Windows\Fonts\msyh.ttc"
CHARS = {
    "K": "帅", "A": "仕", "B": "相", "N": "马", "R": "车", "C": "炮", "P": "兵",
    "k": "将", "a": "士", "b": "象", "n": "马", "r": "车", "c": "炮", "p": "卒",
}


def _font(size: int):
    try:
        return ImageFont.truetype(FONT, size)
    except Exception:
        return ImageFont.load_default()


def annotate(frame: np.ndarray, view: bv.BoardView,
             board: Optional[Sequence[Optional[str]]] = None,
             marks: Optional[dict] = None, out_path: Optional[str] = None) -> Image.Image:
    """在截图上标出棋盘框、识别到的棋子；marks={格子: 文本} 可以标任意备注。"""
    img = Image.fromarray(frame).convert("RGB")
    d = ImageDraw.Draw(img)
    d.rectangle([view.x, view.y, view.x + view.w, view.y + view.h], outline=(0, 200, 255), width=3)
    for rank in range(bv.RANKS):
        for file in range(bv.FILES):
            cx, cy = view.center_px(rank, file)
            d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(0, 200, 255))
    if board:
        f = _font(max(12, int(view.cell_px() * 0.36)))
        for rank in range(bv.RANKS):
            for file in range(bv.FILES):
                p = board[rank * bv.FILES + file]
                if not p:
                    continue
                cx, cy = view.center_px(rank, file)
                txt = CHARS.get(p, p)
                col = (220, 30, 30) if p.isupper() else (20, 20, 20)
                bbox = d.textbbox((0, 0), txt, font=f)
                d.rectangle([cx - 10, cy - 10, cx + 10, cy + 10], outline=col, width=2)
                d.text((cx - 8, cy - 8), txt, font=f, fill=col)
    if marks:
        f2 = _font(max(14, int(view.cell_px() * 0.5)))
        for sq, txt in marks.items():
            cx, cy = view.center_px(bv.rank_of(sq), bv.file_of(sq))
            d.text((cx + 10, cy - 20), str(txt), font=f2, fill=(0, 120, 0))
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        img.save(out_path)
    return img
