"""引擎自测与 perft。

运行方式（在 xiangqi_hint 目录下）::

    python -m engine.tests_perft

包含：
1. 初始局面 perft depth 1-4
2. 规则单元测试（白脸将、马腿、象眼、象不过河、炮架、兵过河、九宫、士）
3. 中文记谱 / ICCS
4. 搜索性能与杀棋识别

本文件只用标准库，不依赖 pytest。
"""

from __future__ import annotations

import sys
import time

from engine.board import Board, FEN_START
from engine.movegen import perft, in_check
from engine.notate import to_chinese, to_iccs
from engine.search import best_move

FAILS = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"[PASS] {name}" + (f"  {detail}" if detail else ""))
    else:
        print(f"[FAIL] {name}" + (f"  {detail}" if detail else ""))
        FAILS.append(name)


def check_move_legal(name: str, fen: str, move, expected: bool) -> None:
    b = Board.from_fen(fen)
    actual = b.is_legal(move)
    check(name, actual == expected,
          f"move={move} legal={actual} expected={expected}")


# ---------------------------------------------------------------------------
# 1. perft
# ---------------------------------------------------------------------------
def run_perft() -> None:
    print("\n=== perft（初始局面） ===")
    expected = {1: 44, 2: 1920, 3: 79666, 4: 3290240}
    b = Board.from_fen(FEN_START)
    for depth, want in expected.items():
        t0 = time.perf_counter()
        got = perft(b, depth)
        dt = time.perf_counter() - t0
        nps = int(got / dt) if dt > 0 else 0
        check(f"perft depth {depth}", got == want,
              f"got={got} want={want} time={dt:.3f}s nodes/s={nps}")
    # perft 必须完整撤销，根局面不能变
    check("perft 后棋盘恢复", b.fen() == FEN_START, b.fen())


# ---------------------------------------------------------------------------
# 2. 规则单元测试
# ---------------------------------------------------------------------------
def run_rules() -> None:
    print("\n=== 规则单元测试 ===")

    # 白脸将：红车在双方将帅之间，横移让开纵线即非法
    face_fen = "4k4/9/9/9/4R4/9/9/9/9/4K4 w - - 0 1"
    check_move_legal("白脸将：车横移让开将帅纵线非法", face_fen, (40, 39), False)
    # 车沿纵线移动仍然挡着，合法
    check_move_legal("白脸将：车沿纵线移动仍挡线合法", face_fen, (40, 31), True)

    # 马腿
    horse_fen = "4k4/9/9/4P4/4N4/9/9/9/9/3K5 w - - 0 1"
    check_move_legal("马腿被蹩：向上跳马非法", horse_fen, (40, 21), False)
    check_move_legal("马腿空：另一个方向跳马合法", horse_fen, (40, 29), True)

    # 象眼 / 象不过河
    ele_fen = "3k5/9/9/9/9/9/9/9/1P7/2B1K4 w - - 0 1"
    check_move_legal("象眼被塞：飞象非法", ele_fen, (83, 63), False)
    check_move_legal("象眼空：飞象合法", ele_fen, (83, 67), True)
    river_fen = "4k4/9/9/9/9/2B6/9/9/9/3K5 w - - 0 1"
    check_move_legal("象不过河：跨河飞象非法", river_fen, (47, 27), False)

    # 炮翻山
    cannon_fen = "4k4/4p4/9/4r4/9/4C4/9/9/9/3K5 w - - 0 1"
    check_move_legal("炮：无炮架不能吃子", cannon_fen, (49, 31), False)
    check_move_legal("炮：隔一子可以吃子", cannon_fen, (49, 13), True)
    check_move_legal("炮：无炮架可平移", cannon_fen, (49, 48), True)

    # 兵过河
    crossed_fen = "4k4/9/9/9/4P4/9/9/9/9/3K5 w - - 0 1"
    check_move_legal("兵过河：可向左横走", crossed_fen, (40, 39), True)
    check_move_legal("兵过河：可向右横走", crossed_fen, (40, 41), True)
    home_fen = "4k4/9/9/9/9/9/4P4/9/9/3K5 w - - 0 1"
    check_move_legal("兵未过河：不能横走", home_fen, (58, 57), False)

    # 将帅九宫
    king_fen = "4k4/9/9/9/9/9/9/9/3K5/9 w - - 0 1"
    check_move_legal("帅不能出九宫", king_fen, (75, 74), False)
    check_move_legal("帅在九宫内直走合法", king_fen, (75, 66), True)

    # 士斜走
    advisor_fen = "4k4/9/9/9/9/9/9/9/4A4/3K5 w - - 0 1"
    check_move_legal("士斜走一步合法", advisor_fen, (76, 66), True)
    check_move_legal("士不能直走", advisor_fen, (76, 75), False)

    # 将死：红方一步杀
    mate_fen = "3rkr3/R6R1/9/9/9/9/9/9/9/2K6 w - - 0 1"
    b = Board.from_fen(mate_fen)
    t0 = time.perf_counter()
    result = best_move(b, time_limit=1.0)
    dt = time.perf_counter() - t0
    check("将死局面：搜索返回着法", result["move"] is not None, repr(result))
    if result["move"] is not None:
        b.make(result["move"])
        mated = (not b.legal_moves()) and in_check(b)
        b.unmake()
        check("将死局面：best_move 确实是杀棋", mated,
              f"{result['move']} {to_chinese(b, result['move'])} "
              f"score={result['score']} depth={result['depth']} "
              f"nodes={result['nodes']} time={dt:.3f}s")

    # make/unmake 与哈希
    b = Board.from_fen(FEN_START)
    h0 = b.hash
    f0 = b.fen()
    b.make((70, 67))
    b.make((19, 22))
    b.unmake()
    b.unmake()
    check("make/unmake 恢复 FEN、走子方、哈希",
          b.fen() == f0 and b.turn == "w" and b.hash == h0)

    # copy 独立
    c = b.copy()
    c.make((70, 67))
    check("copy 后修改不影响原棋盘", b.fen() == f0 and c.fen() != f0)


# ---------------------------------------------------------------------------
# 3. 记谱
# ---------------------------------------------------------------------------
def run_notation() -> None:
    print("\n=== 记谱测试 ===")
    b = Board.from_fen(FEN_START)
    red_move = (7 * 9 + 7, 7 * 9 + 4)  # 红炮 h7 -> e7（本程序坐标）
    check("红炮二平五", to_chinese(b, red_move) == "炮二平五",
          f"{to_chinese(b, red_move)}")
    check("红炮二平五 -> h2e2", to_iccs(red_move) == "h2e2",
          to_iccs(red_move))

    b.make(red_move)
    black_move = (2 * 9 + 1, 2 * 9 + 4)  # 黑炮 b2 -> e2
    check("黑炮8平5", to_chinese(b, black_move) == "炮8平5",
          f"{to_chinese(b, black_move)}")
    check("黑炮8平5 ICCS", to_iccs(black_move) == "b7e7",
          to_iccs(black_move))

    # 同一纵线双车：前/后
    dup_fen = "4k4/9/9/9/3R5/9/3R5/9/9/2K6 w - - 0 1"
    b = Board.from_fen(dup_fen)
    front_move = (4 * 9 + 3, 3 * 9 + 3)
    check("同线双车用前车", to_chinese(b, front_move) == "前车进一",
          f"{to_chinese(b, front_move)} legal={b.is_legal(front_move)}")
    check("前车进一 ICCS", to_iccs(front_move) == "d5d6",
          to_iccs(front_move))


# ---------------------------------------------------------------------------
# 4. 搜索性能
# ---------------------------------------------------------------------------
def run_search() -> None:
    print("\n=== 搜索性能（初始局面，time_limit=2.0） ===")
    b = Board.from_fen(FEN_START)
    t0 = time.perf_counter()
    r = best_move(b, time_limit=2.0)
    dt = time.perf_counter() - t0
    check("搜索返回合法着法", r["move"] is not None and b.is_legal(r["move"]),
          repr(r))
    check("搜索达到 depth>=4", r["depth"] >= 4,
          f"depth={r['depth']} nodes={r['nodes']} time={dt:.3f}s")
    check("搜索不修改传入棋盘", b.fen() == FEN_START)
    if r["move"] is not None:
        print(f"       best={r['move']} {to_chinese(b, r['move'])} "
              f"{to_iccs(r['move'])}")
        print(f"       score={r['score']} depth={r['depth']} "
              f"nodes={r['nodes']} time={dt:.3f}s")
        print("       pv=" + " ".join(to_iccs(m) for m in r["pv"]))


def main() -> int:
    print("中国象棋引擎自测")
    print(f"Python {sys.version.split()[0]}")
    run_perft()
    run_rules()
    run_notation()
    run_search()
    print("\n=== 汇总 ===")
    if FAILS:
        print(f"失败 {len(FAILS)} 项：")
        for x in FAILS:
            print("  -", x)
        return 1
    print("全部测试通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
