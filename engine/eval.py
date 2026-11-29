"""局面评估：返回红方视角的厘兵分（1 兵约 100）。

评估 = 子力价值 + 简单位置分。位置分用预生成表，搜索时只需要一次
90 格的循环，避免每步都算 divmod。
"""

from __future__ import annotations

from .movegen import (
    RED, BLACK, KING, ADVISOR, BISHOP, KNIGHT, ROOK, CANNON, PAWN,
)

# 子力基础分。将帅不计子力，将由搜索里的将死分处理。
MATERIAL = {
    KING: 0,
    ADVISOR: 200,
    BISHOP: 200,
    KNIGHT: 420,
    ROOK: 900,
    CANNON: 450,
    PAWN: 100,
}

TEMPO = 6  # 走子方微弱先手分

# 索引为 code + 7；正数表示红方，负数表示黑方。
EVAL_TABLE = [[0] * 90 for _ in range(15)]


def _position_bonus(piece: int, rank: int, file: int, side: int) -> int:
    """返回某方棋子在 (rank,file) 的位置分（不含子力）。"""
    # progress: 0=本方底线，9=对方底线
    progress = (9 - rank) if side == RED else rank
    center = abs(file - 4)

    if piece == PAWN:
        # 兵过河后价值明显上升，靠近中路更好
        bonus = progress * 5
        if progress >= 5:
            bonus += 20 + (progress - 5) * 15
        if center <= 1:
            bonus += 10
        elif center <= 2:
            bonus += 5
        return bonus

    if piece == KNIGHT:
        if center == 0:
            bonus = 15
        elif center <= 2:
            bonus = 9
        elif center <= 3:
            bonus = 4
        else:
            bonus = 0
        return bonus + progress * 2

    if piece == CANNON:
        if center == 0:
            bonus = 10
        elif center <= 2:
            bonus = 5
        else:
            bonus = 0
        return bonus + progress * 2

    if piece == ROOK:
        if center == 0:
            bonus = 8
        elif center <= 2:
            bonus = 4
        else:
            bonus = 0
        return bonus + progress * 2

    if piece == ADVISOR or piece == BISHOP:
        # 防守子留在后方略好
        return 6 if progress == 0 else -progress

    # KING：中路且在本方底线最好，出宫/乱走扣分
    if progress == 0 and file == 4:
        return 12
    if progress == 0:
        return 4
    return -progress * 6


def _build_eval_table() -> None:
    for side in (RED, BLACK):
        for piece in (KING, ADVISOR, BISHOP, KNIGHT, ROOK, CANNON, PAWN):
            row = EVAL_TABLE[side * piece + 7]
            for sq in range(90):
                r, f = divmod(sq, 9)
                value = MATERIAL[piece] + _position_bonus(piece, r, f, side)
                row[sq] = value if side == RED else -value


_build_eval_table()


def evaluate(board) -> int:
    """红方视角评估。黑方子力/位置分为负。"""
    total = 0
    table = EVAL_TABLE
    for sq, code in enumerate(board.sq):
        if code:
            total += table[code + 7][sq]
    total += TEMPO if board.side == RED else -TEMPO
    return total


def side_evaluate(board, side: int | None = None) -> int:
    """走子方视角评估（搜索内部用）。"""
    if side is None:
        side = board.side
    e = evaluate(board)
    return e if side == RED else -e
