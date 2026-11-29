# -*- coding: utf-8 -*-
"""标定流程：给一张「标准开局」截图 + 棋盘框，自动生成棋子模板。

1. **朝向**：我方执黑时很多 App 会把棋盘转 180°，两种都试，取识别正确率高的；
2. **微调**：按「32 个棋子位置的圆盘分最高、58 个空位最低」把框再磨一下；
3. **采模板**：开局 32 子 → 14 类棋子模板，顺便算出字色阈值、圆盘阈值。
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import boardview as bv
from . import recognize as rc


def _layout_for(flipped: bool) -> List[Optional[str]]:
    return bv.rot180(rc.start_board()) if flipped else rc.start_board()


def _align_score(frame: np.ndarray, view: bv.BoardView,
                 occ: Sequence[int], emp: Sequence[int]) -> float:
    d = rc.disc_score(view.patches(frame))
    return float(np.mean(d[occ]) - np.mean(d[emp]))


def refine_view(frame: np.ndarray, view: bv.BoardView,
                layout: Sequence[Optional[str]], rounds: int = 2) -> Tuple[bv.BoardView, float]:
    """按「棋子位置圆盘分最高」微调框（坐标下降，幅度很小，只做打磨）。"""
    occ = [sq for sq, p in enumerate(layout) if p]
    emp = [sq for sq, p in enumerate(layout) if not p]
    best_v = view
    best_s = _align_score(frame, view, occ, emp)
    for _ in range(rounds):
        improved = False
        for name in ("x", "y", "w", "h"):
            base = getattr(best_v, name)
            for k in (-0.012, -0.006, 0.006, 0.012):
                cand = bv.BoardView(best_v.x, best_v.y, best_v.w, best_v.h)
                setattr(cand, name, base + k * base)
                s = _align_score(frame, cand, occ, emp)
                if s > best_s + 1e-6:
                    best_s, best_v, improved = s, cand, True
        if not improved:
            break
    return best_v, best_s


def try_orientation(frames: Sequence[np.ndarray], view: bv.BoardView,
                    flipped: bool) -> Tuple[rc.TemplateSet, int, dict]:
    """按给定朝向采集模板，再回头识别开局局面，返回 (模板, 错几个格子, 诊断)。"""
    layout = _layout_for(flipped)
    ts = rc.harvest(frames, [view] * len(frames), layout)
    rec = rc.Recognizer(ts)
    board, diag = rec.classify(view.patches(frames[-1]))
    wrong = sum(1 for sq in range(90) if layout[sq] != board[sq])
    return ts, wrong, {"diag": diag, "board": board, "layout": layout}


def calibrate(frames: Sequence[np.ndarray], view: bv.BoardView) -> dict:
    """返回 {"templates","flipped","errors","board","layout","view","color_sep","disc_thr"}。"""
    if not frames:
        raise ValueError("没有截图")

    guess, info = rc.detect_orientation(frames, view)
    fitted, _ = refine_view(frames[-1], view, _layout_for(guess))

    candidates = [view]
    if abs(fitted.x - view.x) + abs(fitted.y - view.y) + abs(fitted.w - view.w) > 0.2:
        candidates.append(fitted)

    results = []
    for cand in candidates:
        for flipped in (guess, not guess):
            try:
                ts, wrong, extra = try_orientation(frames, cand, flipped)
                occ = [sq for sq, p in enumerate(extra["layout"]) if p]
                emp = [sq for sq, p in enumerate(extra["layout"]) if not p]
                score = _align_score(frames[-1], cand, occ, emp)
                results.append((wrong, -score, flipped, ts, extra, cand))
            except Exception as e:  # noqa: BLE001
                results.append((999, 0.0, flipped, None, {"error": str(e)}, cand))

    results.sort(key=lambda r: (r[0], r[1], not r[2]))
    wrong, neg_score, flipped, ts, extra, cand = results[0]
    if ts is None:
        raise RuntimeError(f"标定失败：{extra.get('error')}")
    return {
        "templates": ts,
        "flipped": flipped,
        "errors": wrong,
        "board": extra["board"],
        "layout": extra["layout"],
        "view": cand,
        "align_score": -neg_score,
        "color_sep": ts.color_sep,
        "disc_thr": ts.disc_thr,
        "orientation_info": info,
    }
