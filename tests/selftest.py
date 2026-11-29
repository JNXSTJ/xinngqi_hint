# -*- coding: utf-8 -*-
"""不依赖游戏窗口的自测：几何换算、FEN、棋子识别、走法推断、引擎正确性。

运行：python -m xiangqi_hint.tests.selftest
"""
from __future__ import annotations

import sys
import time
from typing import List, Optional

import numpy as np

from xiangqi_hint import boardview as bv
from xiangqi_hint import calibration, recognize as rc
from xiangqi_hint.app import _diff_moves
from xiangqi_hint.tests import synth

FAILS: List[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("  [OK] " if cond else "  [!!] ") + name + (f"  {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def test_fen() -> None:
    print("FEN / 坐标换算")
    for fen in [
        "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",
        "3rkr3/R6R1/9/9/9/9/9/9/9/2K6 w - - 0 1",
        "4k4/9/9/9/9/9/9/9/4A4/4K4 b - - 0 1",
    ]:
        board, turn = bv.fen_to_board(fen)
        back = bv.board_to_fen(board, turn)
        check(f"往返 {fen.split()[0][:18]}…", back.split()[0] == fen.split()[0] and back.split()[1] == turn, back[:24])
    board = rc.start_board()
    check("开局 32 子", sum(1 for p in board if p) == 32)
    check("格子编号", bv.sq_of(0, 0) == 0 and bv.sq_of(9, 8) == 89 and bv.rank_of(20) == 2)
    check("旋转两次还原", bv.rot180(bv.rot180(board)) == board)


def test_recognition() -> None:
    print("棋子识别（合成棋盘：3 种皮肤 × 2 种尺寸 × 翻转 / 高亮）")
    mid = rc.start_board()
    for f, t in [(81, 63), (0, 18), (63, 54), (18, 27), (89, 80), (9, 17)]:
        mid[t] = mid[f]
        mid[f] = None

    for skin in ("wood", "dark", "green"):
        for cell in (48, 72):
            for flipped in (False, True):
                img, view = synth.start_image(cell=cell, skin=skin, seed=11,
                                              flipped=flipped, highlight=(40, 41))
                frames = [np.asarray(img)]
                res = calibration.calibrate(frames, view)
                rec = rc.Recognizer(res["templates"])
                # 换尺寸、换噪声再认中局
                vis_truth = bv.rot180(mid) if flipped else mid
                img2, v2 = synth.render(mid, cell=int(cell * 1.13), skin=skin, seed=23,
                                        flipped=flipped, highlight=(60, 50))
                board, diag = rec.classify(v2.patches(np.asarray(img2)))
                bad = [s for s in range(90) if vis_truth[s] != board[s]]
                tag = f"{skin}/{cell}px/{'翻转' if flipped else '正常'}"
                check(f"标定+识别 {tag}", res["errors"] == 0 and res["flipped"] == flipped and not bad,
                      f"标定错{res['errors']} 识别错{len(bad)}" + (f" {[(s, vis_truth[s], board[s]) for s in bad[:4]]}" if bad else ""))


def test_move_diff() -> None:
    print("走法推断")
    start = rc.start_board()
    after = list(start)
    after[67], after[70] = after[70], None          # 炮二平五
    check("单步", _diff_moves(start, after) == [(70, 67)], str(_diff_moves(start, after)))

    # 吃子：马二进三，然后黑炮吃马
    b2 = list(after)
    b2[72], b2[81] = b2[81], None                   # 马二进三 (81->72)
    check("黑方起步", _diff_moves(after, b2) == [(81, 72)])

    cap = list(b2)
    cap[72] = None
    cap[54] = "c"                                   # 黑炮 c7 吃马 (54? 随便) -> 变成 3 处变化
    cap[19] = None
    cands = _diff_moves(b2, cap)
    check("吃子候选非空", bool(cands), str(cands))


def test_engine() -> None:
    print("引擎（走法生成 + 搜索 + 记谱）")
    try:
        from xiangqi_hint.engine.board import Board, FEN_START
        from xiangqi_hint.engine.search import best_move
        from xiangqi_hint.engine.notate import to_chinese
    except Exception as e:  # noqa: BLE001
        check("引擎可导入", False, str(e))
        return

    def perft(b, d):
        if d == 0:
            return 1
        moves = b.legal_moves()
        if d == 1:
            return len(moves)
        n = 0
        for m in moves:
            b.make(m)
            n += perft(b, d - 1)
            b.unmake()
        return n

    b = Board.from_fen(FEN_START)
    for d, want in ((1, 44), (2, 1920), (3, 79666)):
        t0 = time.perf_counter()
        got = perft(b, d)
        check(f"perft({d})", got == want, f"{got} (期望 {want}, {time.perf_counter()-t0:.2f}s)")

    check("记谱 炮二平五", to_chinese(b, (70, 67)) == "炮二平五", to_chinese(b, (70, 67)))

    r = best_move(b, time_limit=0.6)
    legal = set(b.legal_moves())
    check("搜索给出合法走法", tuple(r.get("move") or ()) in legal,
          f"{r.get('move')} {to_chinese(b, r['move']) if r.get('move') else ''} depth={r.get('depth')}")

    # 一步杀：黑将 e0，红车 a1/d1 之类，用已知杀局
    mate = Board.from_fen("3rkr3/R6R1/9/9/9/9/9/9/9/2K6 w - - 0 1")
    rm = best_move(mate, time_limit=1.0)
    check("能找出杀棋", abs(rm.get("score", 0)) > 29000, f"score={rm.get('score')} move={rm.get('move')}")


def main() -> int:
    t0 = time.time()
    test_fen()
    test_recognition()
    test_move_diff()
    test_engine()
    print(f"\n{'全部通过' if not FAILS else '失败 ' + str(len(FAILS)) + ' 项: ' + ', '.join(FAILS)}"
          f"   用时 {time.time()-t0:.1f}s")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
