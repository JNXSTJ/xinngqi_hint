# -*- coding: utf-8 -*-
"""引擎封装：把 FEN 丢进去，拿回「下一步怎么走」。

引擎本体在 `xiangqi_hint/engine/`，是纯 Python 的 Alpha-Beta（够打赢新手）。
如果以后下载了 Pikafish，可以用 engine/pikafish.py 接进来（见 README）。
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

_START_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"


def _imports():
    from .engine.board import Board            # noqa: F401
    from .engine.search import best_move       # noqa: F401
    from .engine.notate import to_chinese      # noqa: F401
    return Board, best_move, to_chinese


def engine_ready() -> Tuple[bool, str]:
    try:
        _imports()
        return True, "内置引擎可用"
    except Exception as e:  # pragma: no cover
        return False, f"引擎加载失败: {e}"


def legal_moves(fen: str) -> List[Tuple[int, int]]:
    Board, _, _ = _imports()
    return Board.from_fen(fen).legal_moves()


def analyze(fen: str, seconds: float = 1.5) -> Dict:
    """返回 {"move":(f,t), "chinese":str, "iccs":str, "score":int, "depth":int, "nodes":int, "pv":list}"""
    Board, best_move, to_chinese = _imports()
    b = Board.from_fen(fen)
    t0 = time.perf_counter()
    res = best_move(b, time_limit=seconds)
    dt = time.perf_counter() - t0
    move = tuple(res.get("move") or ())
    out = {
        "move": move,
        "chinese": "",
        "score": int(res.get("score", 0)),
        "depth": int(res.get("depth", 0)),
        "nodes": int(res.get("nodes", 0)),
        "pv": list(res.get("pv") or []),
        "seconds": dt,
        "turn": b.turn,
    }
    try:
        if len(move) == 2:
            out["chinese"] = to_chinese(b, move)
    except Exception:
        out["chinese"] = ""
    try:
        from .engine.notate import to_iccs
        out["iccs"] = to_iccs(move)
    except Exception:
        out["iccs"] = ""
    return out


def score_text(score: int, turn: str = "w") -> str:
    """把「红方视角」的分数翻成对当前走子方有利多少。"""
    if abs(score) > 29000:
        n = 30000 - abs(score)
        side = "红方" if score > 0 else "黑方"
        return f"{side}可杀（{max(1, n)} 步内）"
    v = score if turn == "w" else -score
    return f"当前走子方 {v / 100:+.2f}"
