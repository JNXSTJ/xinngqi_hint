# -*- coding: utf-8 -*-
"""棋盘几何：把截图里的棋盘区域切成 90 个交叉点的小图。

象棋棋子摆在“交叉点”上（不是格子中间），棋盘是 9 条竖线 × 10 条横线，
所以有 9×10 = 90 个摆放点。

为了不受窗口大小影响，棋盘区域统一归一化成固定尺寸（每格 50 像素），
这样标定时采集的模板在运行时可以直接比较。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

FILES = 9
RANKS = 10
CELL = 50                 # 归一化后两线间距
PATCH = 56                # 每个交叉点取 56×56 的小图（比一格大，能包住整个棋子）
MARGIN = PATCH // 2       # 归一化图四周留白，保证边角棋子也能取到完整小图
NORM_W = CELL * (FILES - 1)          # 400
NORM_H = CELL * (RANKS - 1)          # 450
PAD_W = NORM_W + 2 * MARGIN          # 444
PAD_H = NORM_H + 2 * MARGIN          # 494

# 棋盘坐标（逻辑坐标）: sq = rank*9 + file，rank0 = 黑方底线（最上面），file0 = 最左边
def sq_of(rank: int, file: int) -> int:
    return rank * FILES + file


def rank_of(sq: int) -> int:
    return sq // FILES


def file_of(sq: int) -> int:
    return sq % FILES


@dataclass
class BoardView:
    """棋盘在某一帧图像里的外框（外框线所在矩形，单位：帧像素）。"""

    x: float
    y: float
    w: float
    h: float

    # ---------- 像素几何 ----------
    def cell_px(self) -> float:
        """每格多少像素（宽高取平均）。"""
        return (self.w / (FILES - 1) + self.h / (RANKS - 1)) / 2.0

    def center_px(self, rank: int, file: int) -> Tuple[float, float]:
        return (self.x + file * self.w / (FILES - 1),
                self.y + rank * self.h / (RANKS - 1))

    def crop_box(self) -> Tuple[int, int, int, int]:
        m = MARGIN * self.cell_px() / CELL
        return (int(round(self.x - m)), int(round(self.y - m)),
                int(round(self.x + self.w + m)), int(round(self.y + self.h + m)))

    def normalized(self, frame: np.ndarray) -> np.ndarray:
        """裁出棋盘并缩放到固定尺寸，返回 (PAD_H, PAD_W, 3) uint8。"""
        fh, fw = frame.shape[:2]
        x0, y0, x1, y1 = self.crop_box()
        # 越界部分用边缘像素补齐
        pad_l, pad_t = max(0, -x0), max(0, -y0)
        pad_r, pad_b = max(0, x1 - fw), max(0, y1 - fh)
        xs, ys, xe, ye = max(0, x0), max(0, y0), min(fw, x1), min(fh, y1)
        sub = frame[ys:ye, xs:xe]
        if pad_l or pad_t or pad_r or pad_b:
            sub = np.pad(sub, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="edge")
        img = Image.fromarray(sub).resize((PAD_W, PAD_H), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)

    def patches(self, frame: np.ndarray) -> np.ndarray:
        """返回 (90, PATCH*PATCH*3) 的 float32 小图（已归一化）。"""
        norm = self.normalized(frame)
        out = np.empty((RANKS * FILES, PATCH * PATCH * 3), dtype=np.float32)
        for rank in range(RANKS):
            for file in range(FILES):
                py = rank * CELL
                px = file * CELL
                p = norm[py:py + PATCH, px:px + PATCH]
                out[sq_of(rank, file)] = p.reshape(-1)
        return out

    # ---------- 持久化（存相对帧尺寸的比例，窗口缩放后仍可用） ----------
    def to_rel(self, frame_w: int, frame_h: int) -> dict:
        return {"fx": self.x / frame_w, "fy": self.y / frame_h,
                "fw": self.w / frame_w, "fh": self.h / frame_h}

    @classmethod
    def from_rel(cls, rel: dict, frame_w: int, frame_h: int) -> "BoardView":
        return cls(rel["fx"] * frame_w, rel["fy"] * frame_h,
                   rel["fw"] * frame_w, rel["fh"] * frame_h)

    def is_valid(self, frame_w: int, frame_h: int) -> bool:
        return (self.x > -8 and self.y > -8 and self.w > 60 and self.h > 60
                and self.x + self.w < frame_w + 8 and self.y + self.h < frame_h + 8)


# --------------------------------------------------------------------------- 方向

def rot180(board: List[Optional[str]]) -> List[Optional[str]]:
    """棋盘转 180°（处理“我执黑、棋盘翻转”的情况）。"""
    return list(reversed(board))


def visual_to_logical(board: List[Optional[str]], flipped: bool) -> List[Optional[str]]:
    return rot180(board) if flipped else list(board)


def logical_to_visual(board: List[Optional[str]], flipped: bool) -> List[Optional[str]]:
    return rot180(board) if flipped else list(board)


def sq_visual(sq: int, flipped: bool) -> int:
    """逻辑格子 -> 图像格子（画箭头用）。"""
    return 89 - sq if flipped else sq


# --------------------------------------------------------------------------- FEN

def board_to_fen(board: List[Optional[str]], turn: str = "w") -> str:
    """90 格棋盘（逻辑坐标）-> 象棋 FEN。"""
    rows = []
    for rank in range(RANKS):
        row = board[rank * FILES:(rank + 1) * FILES]
        s, empty = "", 0
        for p in row:
            if p is None:
                empty += 1
            else:
                if empty:
                    s += str(empty)
                    empty = 0
                s += p
        if empty:
            s += str(empty)
        rows.append(s)
    return "/".join(rows) + f" {turn} - - 0 1"


def fen_to_board(fen: str) -> Tuple[List[Optional[str]], str]:
    """象棋 FEN -> (90 格棋盘, 走子方)。"""
    parts = fen.strip().split()
    rows = parts[0].split("/")
    if len(rows) != RANKS:
        raise ValueError(f"FEN 行数不对: {len(rows)}")
    board: List[Optional[str]] = [None] * 90
    for rank, row in enumerate(rows):
        file = 0
        for ch in row:
            if ch.isdigit():
                file += int(ch)
            else:
                if file >= FILES:
                    raise ValueError("FEN 列数超出")
                board[rank * FILES + file] = ch
                file += 1
    turn = parts[1] if len(parts) > 1 else "w"
    return board, ("w" if turn in ("w", "r", "R") else "b")


def board_ascii(board: List[Optional[str]]) -> str:
    """调试用：把棋盘画成文本。"""
    lines = []
    for rank in range(RANKS):
        cells = []
        for file in range(FILES):
            p = board[rank * FILES + file]
            cells.append(p if p else ".")
        lines.append(" ".join(cells))
    return "\n".join(lines)
