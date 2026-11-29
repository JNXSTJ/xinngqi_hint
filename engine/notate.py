"""中文记谱与 ICCS 坐标。

记谱规则：
* 红方纵线从右往左 1-9，用中文数字；黑方纵线从左往右 1-9，用阿拉伯数字。
  按本项目的坐标，两方的纵线号都等于 ``9 - file``。
* 同一纵线有两个同名子时用“前/后”区分；三个兵卒用“前/中/后”。
* 车、炮、兵、帅/将的进退写移动的纵线数（步数）；马、相/象、仕/士写目标纵线号。

ICCS 采用通行的 ``a1`` 风格：file a-i 从左到右，rank 0-9 从红方底线往上。
因此初始局面红炮在 h2，``炮二平五`` 对应 ``h2e2``。

注意：任务描述里括号写“rank 0-9 从上到下”，但同一段又要求 ``h2e2``；
两者矛盾。本实现按验收用例 ``h2e2`` 以及通行 ICCS 约定（从下到上）实现。
"""

from __future__ import annotations

from .movegen import KING, ADVISOR, BISHOP, KNIGHT, ROOK, CANNON, PAWN

_CN_NUM = "零一二三四五六七八九"

_NAMES = {
    1: {KING: "帅", ADVISOR: "仕", BISHOP: "相", KNIGHT: "马",
        ROOK: "车", CANNON: "炮", PAWN: "兵"},
    -1: {KING: "将", ADVISOR: "士", BISHOP: "象", KNIGHT: "马",
         ROOK: "车", CANNON: "炮", PAWN: "卒"},
}


def _num(value: int, red: bool) -> str:
    if red:
        return _CN_NUM[value]
    return str(value)


def _file_number(file: int) -> int:
    """纵线号：红黑双方都等于 9 - file。"""
    return 9 - file


def _same_file_pieces(board, from_sq: int):
    """返回与 from_sq 同色同类型、且在同一纵线上的所有格子。"""
    code = board.sq[from_sq]
    file = from_sq % 9
    result = [r * 9 + file for r in range(10) if board.sq[r * 9 + file] == code]
    if code > 0:  # 红方：rank 越小越靠前
        result.sort()
    else:          # 黑方：rank 越大越靠前
        result.sort(reverse=True)
    return result


def _ordinal_label(index: int, total: int, red: bool) -> str:
    if index == 0:
        return "前"
    if index == total - 1:
        return "后"
    if total == 3:
        return "中"
    return _num(index + 1, red)


def to_chinese(board, move) -> str:
    """把走法转换成中文记谱，例如 ``炮二平五``、``马8进7``、``前车进一``。"""
    f, t = move
    code = board.sq[f]
    if code == 0:
        raise ValueError(f"起点 {f} 没有棋子")
    red = code > 0
    piece = code if red else -code
    name = _NAMES[1 if red else -1][piece]

    from_rank, from_file = divmod(f, 9)
    to_rank, to_file = divmod(t, 9)

    # 横走（rank 不变）记“平”；其余按红黑方向记“进/退”
    horizontal = from_rank == to_rank
    same_type = _same_file_pieces(board, f)

    if len(same_type) > 1:
        idx = same_type.index(f)
        prefix = _ordinal_label(idx, len(same_type), red)
        head = prefix + name
    else:
        head = name + _num(_file_number(from_file), red)

    if horizontal:
        action = "平"
        target = _file_number(to_file)
    else:
        forward = (to_rank < from_rank) if red else (to_rank > from_rank)
        action = "进" if forward else "退"
        if piece in (KNIGHT, BISHOP, ADVISOR):
            # 斜行子的进退写目标纵线号
            target = _file_number(to_file)
        else:
            # 直行子写移动步数
            target = abs(to_rank - from_rank)

    return head + action + _num(target, red)


def to_iccs(move) -> str:
    """走法转 ICCS，例如初始红炮平中 ``h2e2``。"""
    f, t = move
    def one(sq: int) -> str:
        rank, file = divmod(sq, 9)
        return f"{chr(ord('a') + file)}{9 - rank}"
    return one(f) + one(t)
