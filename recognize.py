# -*- coding: utf-8 -*-
"""棋子识别：标定时从「开局标准局面」自动采集模板，运行时用 判空判别 + 字色 + NCC。

思路：
0. **有没有棋子**：标定时我们知道哪 32 个位置有子、哪 58 个是空的，于是直接学一个
   「棋子均值 − 空位均值」的判别方向（一维线性判别）。比手写几何特征稳得多：
   换了皮肤、有光影渐变、河界写了字，都自动被这个方向吸收掉。
1. **红还是黑**：很多棋子两边是同一个字（都是「车」），只能靠字色分。取棋子中心
   最暗的一撮笔画像素，看 R-(G+B)/2。
2. **是哪个字**：在该颜色的模板里做归一化互相关（NCC），选最像的。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import boardview as bv

# 开局标准局面（逻辑坐标，rank0 = 最上面 = 黑方底线）
START_LAYOUT = [
    "rnbakabnr",
    ".........",
    ".c.....c.",
    "p.p.p.p.p",
    ".........",
    ".........",
    "P.P.P.P.P",
    ".C.....C.",
    ".........",
    "RNBAKABNR",
]

RED = set("KABNRCP")
BLACK = set("kabnrcp")


def start_board() -> List[Optional[str]]:
    board: List[Optional[str]] = []
    for row in START_LAYOUT:
        for ch in row:
            board.append(None if ch == "." else ch)
    assert len(board) == 90
    return board


# --------------------------------------------------------------------------- 基础特征

def _radii() -> np.ndarray:
    """每个 patch 像素到中心的距离（单位：归一化棋盘的一格=50px）。"""
    half = (bv.PATCH - 1) / 2.0
    ys, xs = np.mgrid[0:bv.PATCH, 0:bv.PATCH]
    return np.hypot(ys - half, xs - half) / 50.0


_RAD = _radii()
CENTER_MASK = _RAD <= 0.30


def _as_patches(patches: np.ndarray) -> np.ndarray:
    return np.asarray(patches, dtype=np.float32).reshape(len(patches), bv.PATCH, bv.PATCH, 3)


def gray_vectors(patches: np.ndarray) -> np.ndarray:
    """(n, PATCH*PATCH) 灰度向量，判空用。"""
    return _as_patches(patches).mean(axis=3).reshape(len(patches), -1)


def ink_redness(patches: np.ndarray) -> np.ndarray:
    """字色偏红程度：只看棋子中心最暗的一撮笔画像素。红字明显为正，黑字接近 0。"""
    x = _as_patches(patches)
    lum = x.mean(axis=3)
    pix = lum[:, CENTER_MASK]
    k = max(1, int(pix.shape[1] * 0.18))
    thr = np.sort(pix, axis=1)[:, k - 1][:, None]
    mask = pix <= thr
    rr = (x[:, :, :, 0] - 0.5 * (x[:, :, :, 1] + x[:, :, :, 2]))[:, CENTER_MASK]
    w = mask.astype(np.float32) + 1e-6
    return (rr * w).sum(axis=1) / w.sum(axis=1)


def disc_score(patches: np.ndarray) -> np.ndarray:
    """圆盘几何分（中心亮-外圈暗）。只在没有判别模型时兜底用，调试图也用得上。"""
    x = _as_patches(patches)
    lum = x.mean(axis=3)
    inner = lum[:, (_RAD >= 0.20) & (_RAD <= 0.36)].mean(axis=1)
    ring = lum[:, (_RAD >= 0.40) & (_RAD <= 0.52)].mean(axis=1)
    return inner - ring


def _prep(mat: np.ndarray) -> np.ndarray:
    """整体去均值 + 单位化：对整体亮度不敏感。"""
    m = np.asarray(mat, dtype=np.float32)
    m = m - m.mean(axis=-1, keepdims=True)
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.maximum(n, 1e-6)


# --------------------------------------------------------------------------- 判空模型

def occupancy_model(patches: np.ndarray, layout: Sequence[Optional[str]]):
    """用「棋子均值 − 空位均值」学一维判别方向。

    返回 (w, base, thr, margin)；分数 s = 灰度向量·w + base，s>thr 判为有子。
    margin = 棋子最低分 − 空位最高分（>0 表示两类完全分开）。
    """
    g = gray_vectors(patches)
    occ = [sq for sq, p in enumerate(layout) if p]
    emp = [sq for sq, p in enumerate(layout) if not p]
    if not occ or not emp:
        raise ValueError("标定局面必须是「32 个棋子 + 58 个空位」，否则学不出判空模型")
    m_occ = g[occ].mean(axis=0)
    m_emp = g[emp].mean(axis=0)
    w = m_occ - m_emp
    n = float(np.linalg.norm(w))
    if n < 1e-6:
        raise ValueError("棋子和空位几乎一模一样，学不出判空模型（窗口/棋盘框可能选错了）")
    w = w / n
    base = -float(m_emp @ w)
    s = g @ w + base
    margin = float(s[occ].min() - s[emp].max())
    if margin > 0:
        thr = (float(s[occ].min()) + float(s[emp].max())) / 2.0
    else:
        thr = (float(np.median(s[occ])) + float(np.median(s[emp]))) / 2.0
    return w.astype(np.float32), base, float(thr), margin


# --------------------------------------------------------------------------- 模板

class TemplateSet:
    """棋子模板 + 判空模型。"""

    def __init__(self, labels: Sequence[str], vectors: np.ndarray, empty: np.ndarray,
                 red_thr: float = 0.0, color_sep: float = 0.0,
                 occ_w: Optional[np.ndarray] = None, occ_base: float = 0.0,
                 occ_thr: float = 0.0, occ_margin: float = 0.0) -> None:
        self.labels = [str(x) for x in labels]
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.empty = np.asarray(empty, dtype=np.float32)
        self.red_thr = float(red_thr)
        self.color_sep = float(color_sep)
        self.occ_w = None if occ_w is None else np.asarray(occ_w, dtype=np.float32)
        self.occ_base = float(occ_base)
        self.occ_thr = float(occ_thr)
        self.occ_margin = float(occ_margin)

    def save(self, path: str) -> None:
        d = dict(labels=np.array(self.labels), vectors=self.vectors, empty=self.empty,
                 meta=np.array([self.red_thr, self.color_sep], dtype=np.float32),
                 occ_meta=np.array([self.occ_base, self.occ_thr, self.occ_margin], dtype=np.float32))
        if self.occ_w is not None:
            d["occ_w"] = self.occ_w
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path: str) -> "TemplateSet":
        d = np.load(path, allow_pickle=False)
        meta = d["meta"] if "meta" in d else np.zeros(2, dtype=np.float32)
        om = d["occ_meta"] if "occ_meta" in d else np.zeros(3, dtype=np.float32)
        return cls(d["labels"], d["vectors"], d["empty"],
                   float(meta[0]), float(meta[1]),
                   d["occ_w"] if "occ_w" in d else None,
                   float(om[0]), float(om[1]), float(om[2]))


def harvest(frames: Sequence[np.ndarray], views: Sequence[bv.BoardView],
            layout: Optional[Sequence[Optional[str]]] = None) -> TemplateSet:
    """从若干张「开局局面」截图采集模板：同类棋子多次采样取平均。"""
    layout = list(layout or start_board())
    acc: Dict[str, List[np.ndarray]] = {}
    empty_acc: List[np.ndarray] = []
    red_of: Dict[str, List[float]] = {}
    all_patches: List[np.ndarray] = []

    for frame, view in zip(frames, views):
        patches = view.patches(frame)
        all_patches.append(patches)
        red = ink_redness(patches)
        for sq, piece in enumerate(layout):
            if piece is None:
                empty_acc.append(patches[sq])
            else:
                acc.setdefault(piece, []).append(patches[sq])
                red_of.setdefault(piece, []).append(float(red[sq]))
    if not acc or not empty_acc:
        raise ValueError("标定样本里没有棋子或空交叉点，请检查棋盘框是否选对")

    labels: List[str] = []
    vectors: List[np.ndarray] = []
    for piece in sorted(acc):
        mean = np.stack(acc[piece]).mean(axis=0, keepdims=True)
        labels.append(piece)
        vectors.append(_prep(mean)[0])
    empty_vec = _prep(np.stack(empty_acc).mean(axis=0, keepdims=True))[0]

    red_vals = [np.mean(red_of[p]) for p in red_of if p in RED]
    black_vals = [np.mean(red_of[p]) for p in red_of if p in BLACK]
    if red_vals and black_vals:
        r_mean, b_mean = float(np.mean(red_vals)), float(np.mean(black_vals))
        color_sep, red_thr = abs(r_mean - b_mean), (r_mean + b_mean) / 2.0
    else:
        color_sep, red_thr = 0.0, 0.0

    occ_w, occ_base, occ_thr, occ_margin = occupancy_model(all_patches[0], layout)
    return TemplateSet(labels, np.stack(vectors), empty_vec, red_thr, color_sep,
                       occ_w, occ_base, occ_thr, occ_margin)


class Recognizer:
    """把 90 个小图分类成棋子（或空）。"""

    MIN_COLOR_SEP = 5.0
    MIN_OCC_MARGIN = 120.0        # 低于这个分离度，说明皮肤/对齐有问题

    def __init__(self, templates: TemplateSet, min_score: float = 0.25) -> None:
        self.t = templates
        self.min_score = min_score
        self.use_color = templates.color_sep >= self.MIN_COLOR_SEP
        self.use_occ_model = templates.occ_w is not None

        self.by_color: Dict[str, Tuple[List[str], np.ndarray]] = {}
        for name, chars in (("red", RED), ("black", BLACK)):
            cls = [c for c in sorted(set(templates.labels)) if c in chars]
            if not cls:
                continue
            vecs = []
            for c in cls:
                idx = [i for i, l in enumerate(templates.labels) if l == c]
                vecs.append(_prep(templates.vectors[idx].mean(axis=0, keepdims=True))[0])
            self.by_color[name] = (cls, np.stack(vecs))

        self.all_cls = sorted(set(templates.labels))
        self.all_vecs = np.stack([
            _prep(templates.vectors[[i for i, l in enumerate(templates.labels) if l == c]].mean(
                axis=0, keepdims=True))[0] for c in self.all_cls
        ])

    def occupancy(self, patches: np.ndarray) -> np.ndarray:
        """每格「像不像棋子」的分数。"""
        if self.use_occ_model:
            return gray_vectors(patches) @ self.t.occ_w + self.t.occ_base
        return disc_score(patches)

    def classify(self, patches: np.ndarray) -> Tuple[List[Optional[str]], dict]:
        """返回 (90 格棋盘, 诊断信息)。棋盘是「图像视角」。"""
        p = _prep(patches)
        red = ink_redness(patches)
        s_empty = p @ self.t.empty
        s_occ = self.occupancy(patches)
        n = len(p)

        best_cls: List[Optional[str]] = [None] * n
        best_score = np.zeros(n, dtype=np.float32)
        second_score = np.zeros(n, dtype=np.float32)

        def fill(mask: np.ndarray, cls: List[str], vecs: np.ndarray) -> None:
            idx = np.where(mask)[0]
            if len(idx) == 0:
                return
            s = p[idx] @ vecs.T
            order = np.argsort(-s, axis=1)
            for row, sq in enumerate(idx):
                best_cls[sq] = cls[order[row, 0]]
                best_score[sq] = s[row, order[row, 0]]
                second_score[sq] = s[row, order[row, 1]] if s.shape[1] > 1 else 0.0

        if self.use_color and "red" in self.by_color and "black" in self.by_color:
            is_red = red > self.t.red_thr
            fill(is_red, *self.by_color["red"])
            fill(~is_red, *self.by_color["black"])
        else:
            fill(np.ones(n, dtype=bool), self.all_cls, self.all_vecs)

        thr = self.t.occ_thr
        occupied = s_occ > thr
        board: List[Optional[str]] = []
        for sq in range(n):
            if occupied[sq] and best_score[sq] >= self.min_score:
                board.append(best_cls[sq])
            elif occupied[sq]:
                board.append("?")          # 有子但认不出，交给上层处理
            else:
                board.append(None)

        diag = {"score": best_score, "second": second_score, "empty": s_empty,
                "red": red, "occ": s_occ, "occ_thr": thr, "disc": s_occ}
        return board, diag


# --------------------------------------------------------------------------- 朝向

def detect_orientation(frames: Sequence[np.ndarray], view: bv.BoardView) -> Tuple[bool, dict]:
    """判断棋盘是否被转 180°（我方执黑时，棋子在下半盘）。"""
    patches = view.patches(frames[0])
    occ = [sq for sq, p in enumerate(start_board()) if p]
    red = ink_redness(patches[occ])
    thr = float((red.max() + red.min()) / 2)
    is_red = red > thr
    bottom = np.array([bv.rank_of(sq) >= 5 for sq in occ])
    red_bottom, red_top = int((is_red & bottom).sum()), int((is_red & ~bottom).sum())
    flipped = red_bottom < red_top
    return flipped, {"color_sep": float(red.max() - red.min()),
                     "red_bottom": red_bottom, "red_top": red_top}
