# -*- coding: utf-8 -*-
"""合成一张“象棋 App 棋盘”截图，用来在没有装游戏的情况下测试识别/引擎链路。

真实皮肤是未知的，所以这里支持几种外观变体（木色、棋子底色、红黑字颜色），
只要识别在这些变体上都稳定，换皮肤基本也能用。
"""
from __future__ import annotations

import os
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from xiangqi_hint import boardview as bv
from xiangqi_hint.recognize import START_LAYOUT

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\simkai.ttf",   # 楷体
    r"C:\Windows\Fonts\STKAITI.TTF",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simsun.ttc",
]

CHARS = {
    "K": "帅", "A": "仕", "B": "相", "N": "马", "R": "车", "C": "炮", "P": "兵",
    "k": "将", "a": "士", "b": "象", "n": "马", "r": "车", "c": "炮", "p": "卒",
}


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


SKINS = {
    "wood": dict(bg=(214, 172, 110), line=(78, 44, 20), disc=(246, 226, 184),
                 disc_edge=(96, 56, 24), red=(190, 30, 30), black=(30, 30, 30)),
    "dark": dict(bg=(60, 45, 32), line=(196, 168, 120), disc=(232, 214, 170),
                 disc_edge=(120, 90, 50), red=(200, 40, 30), black=(25, 25, 25)),
    "green": dict(bg=(126, 160, 96), line=(40, 70, 36), disc=(238, 232, 205),
                  disc_edge=(70, 90, 50), red=(170, 26, 26), black=(20, 20, 20)),
}


def render(board: Sequence[Optional[str]], cell: int = 56, skin: str = "wood",
           flipped: bool = False, highlight: Optional[Tuple[int, int]] = None,
           margin: int = 34, noise: float = 3.0, seed: int = 0) -> Tuple[Image.Image, bv.BoardView]:
    """渲染局面，返回 (图像, 棋盘外框)。棋盘外框 = 最外侧那圈线所在的矩形。"""
    sk = SKINS[skin]
    rng = np.random.default_rng(seed)
    w = cell * 8 + margin * 2
    h = cell * 9 + margin * 2
    ox, oy = margin, margin

    # 背景木纹（竖向条纹 + 细颗粒，模拟真实木纹，别搞成横向条带）
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:] = sk["bg"]
    streak = rng.normal(0, 5.0, (1, w, 1)).repeat(h, axis=0)
    grain = rng.normal(0, 4.0, (h, w, 1))
    base += streak + grain
    if noise:
        base += rng.normal(0, noise, (h, w, 1))
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(0.4))
    d = ImageDraw.Draw(img)

    vis = bv.rot180(list(board)) if flipped else list(board)

    # 网格线
    def xy(rank: int, file: int) -> Tuple[float, float]:
        return ox + file * cell, oy + rank * cell

    for r in range(10):
        d.line([xy(r, 0), xy(r, 8)], fill=sk["line"], width=max(2, cell // 26))
    for f in range(9):
        if f in (0, 8):
            d.line([xy(0, f), xy(9, f)], fill=sk["line"], width=max(2, cell // 26))
        else:
            d.line([xy(0, f), xy(4, f)], fill=sk["line"], width=max(2, cell // 26))
            d.line([xy(5, f), xy(9, f)], fill=sk["line"], width=max(2, cell // 26))
    # 九宫斜线
    for (r0, c0) in ((0, 3), (7, 3)):
        d.line([xy(r0, c0), xy(r0 + 2, c0 + 2)], fill=sk["line"], width=max(2, cell // 26))
        d.line([xy(r0, c0 + 2), xy(r0 + 2, c0)], fill=sk["line"], width=max(2, cell // 26))
    # 外框加粗
    d.rectangle([xy(0, 0), xy(9, 8)], outline=sk["line"], width=max(3, cell // 14))

    # 楚河汉界
    f = _font(int(cell * 0.62))
    river_y = oy + 4.5 * cell
    for text, cx in (("楚 河", ox + 2.0 * cell), ("汉 界", ox + 6.0 * cell)):
        bbox = d.textbbox((0, 0), text, font=f)
        d.text((cx - (bbox[2] - bbox[0]) / 2, river_y - (bbox[3] - bbox[1]) / 2 - bbox[1]),
               text, font=f, fill=sk["line"])

    # 棋子
    r = cell * 0.44
    pf = _font(int(cell * 0.62))
    for rank in range(10):
        for file in range(9):
            p = vis[rank * 9 + file]
            if not p:
                continue
            cx, cy = xy(rank, file)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=sk["disc"],
                      outline=sk["disc_edge"], width=max(2, cell // 22))
            d.ellipse([cx - r * 0.82, cy - r * 0.82, cx + r * 0.82, cy + r * 0.82],
                      outline=sk["disc_edge"], width=max(1, cell // 40))
            ch = CHARS[p]
            color = sk["red"] if p.isupper() else sk["black"]
            bbox = d.textbbox((0, 0), ch, font=pf)
            d.text((cx - (bbox[2] - bbox[0]) / 2 - bbox[0],
                    cy - (bbox[3] - bbox[1]) / 2 - bbox[1]), ch, font=pf, fill=color)

    # 上一步高亮（半透明方框）
    if highlight:
        for sq in highlight:
            rk, fl = bv.rank_of(sq), bv.file_of(sq)
            if flipped:
                rk, fl = 9 - rk, 8 - fl
            cx, cy = xy(rk, fl)
            ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            s = cell * 0.46
            od.rectangle([cx - s, cy - s, cx + s, cy + s], fill=(255, 230, 0, 90))
            img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
            d = ImageDraw.Draw(img)

    view = bv.BoardView(ox, oy, cell * 8, cell * 9)
    return img, view


def start_image(**kw) -> Tuple[Image.Image, bv.BoardView]:
    board: List[Optional[str]] = []
    for row in START_LAYOUT:
        for ch in row:
            board.append(None if ch == "." else ch)
    return render(board, **kw)


if __name__ == "__main__":
    img, view = start_image(cell=64)
    out = os.path.join(os.path.dirname(__file__), "sample_start.png")
    img.save(out)
    print(out)
