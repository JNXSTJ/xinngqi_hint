"""中国象棋走法生成与 Zobrist 哈希。

坐标约定：sq = rank * 9 + file，rank 0 是棋盘最上边（黑方底线），
file 0 是最左边。红方在下（rank 7-9），黑方在上。

棋子用正负整数编码，红正黑负：
    1=帅/将  2=仕/士  3=相/象  4=马  5=车  6=炮  7=兵/卒
这样判断颜色只需要看符号，走子生成也更快。

本模块不导入 Board，避免循环依赖；所有函数接受带有 ``sq``、``side``、
``kings`` 属性的 Board 对象。
"""

from __future__ import annotations

import random

# ---------------------------------------------------------------------------
# 常量与基础映射
# ---------------------------------------------------------------------------

RED = 1
BLACK = -1

KING = 1
ADVISOR = 2
BISHOP = 3
KNIGHT = 4
ROOK = 5
CANNON = 6
PAWN = 7

FEN_TO_CODE = {
    "K": KING, "A": ADVISOR, "B": BISHOP, "N": KNIGHT,
    "R": ROOK, "C": CANNON, "P": PAWN,
    "k": -KING, "a": -ADVISOR, "b": -BISHOP, "n": -KNIGHT,
    "r": -ROOK, "c": -CANNON, "p": -PAWN,
}
CODE_TO_FEN = {v: k for k, v in FEN_TO_CODE.items()}

# 子力价值用于走法排序（不是评估值）
ORDER_VALUE = {
    KING: 10000, ROOK: 900, CANNON: 450, KNIGHT: 400,
    BISHOP: 200, ADVISOR: 200, PAWN: 100,
}

# ---------------------------------------------------------------------------
# 预生成表
# ---------------------------------------------------------------------------

# 马：[目标格, 马腿格]
KNIGHT_MOVES = [[] for _ in range(90)]
# 反向表：哪些马能攻击 sq，以及对应的马腿
KNIGHT_ATTACKERS = [[] for _ in range(90)]

BISHOP_MOVES = {RED: [[] for _ in range(90)], BLACK: [[] for _ in range(90)]}
ADVISOR_MOVES = {RED: [[] for _ in range(90)], BLACK: [[] for _ in range(90)]}
KING_MOVES = {RED: [[] for _ in range(90)], BLACK: [[] for _ in range(90)]}
PAWN_MOVES = {RED: [[] for _ in range(90)], BLACK: [[] for _ in range(90)]}
# 反向兵表：攻击 sq 的对方兵可能所在的格子
PAWN_ATTACKERS = {RED: [[] for _ in range(90)], BLACK: [[] for _ in range(90)]}

# 四个正交方向的射线，车炮共用。每条射线按由近到远排列。
ORTHO_RAYS = [() for _ in range(90)]

_DIRS4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
_KNIGHT_STEPS = ((2, 1), (2, -1), (-2, 1), (-2, -1),
                 (1, 2), (1, -2), (-1, 2), (-1, -2))


def _in_palace(side: int, rank: int, file: int) -> bool:
    """是否在 side 一方的九宫内。"""
    if file < 3 or file > 5:
        return False
    if side == RED:
        return 7 <= rank <= 9
    return 0 <= rank <= 2


def _build_tables() -> None:
    # 马的落点与马腿
    for sq in range(90):
        r, f = divmod(sq, 9)
        for dr, df in _KNIGHT_STEPS:
            nr, nf = r + dr, f + df
            if not (0 <= nr < 10 and 0 <= nf < 9):
                continue
            if abs(dr) == 2:
                lr, lf = r + dr // 2, f
            else:
                lr, lf = r, f + df // 2
            leg = lr * 9 + lf
            to = nr * 9 + nf
            KNIGHT_MOVES[sq].append((to, leg))
            KNIGHT_ATTACKERS[to].append((sq, leg))

    # 士、将、兵
    for side in (RED, BLACK):
        for sq in range(90):
            r, f = divmod(sq, 9)
            if _in_palace(side, r, f):
                for dr, df in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    nr, nf = r + dr, f + df
                    if _in_palace(side, nr, nf):
                        ADVISOR_MOVES[side][sq].append(nr * 9 + nf)
                for dr, df in _DIRS4:
                    nr, nf = r + dr, f + df
                    if _in_palace(side, nr, nf):
                        KING_MOVES[side][sq].append(nr * 9 + nf)

            # 相/象：田字，塞象眼，不能过河
            for dr, df in ((2, 2), (2, -2), (-2, 2), (-2, -2)):
                nr, nf = r + dr, f + df
                if not (0 <= nr < 10 and 0 <= nf < 9):
                    continue
                if side == RED:
                    if nr < 5:
                        continue
                else:
                    if nr > 4:
                        continue
                eye = (r + dr // 2) * 9 + (f + df // 2)
                BISHOP_MOVES[side][sq].append((nr * 9 + nf, eye))

            # 兵/卒：过河前只能向前，过河后可以左右
            if side == RED:
                if r > 0:
                    PAWN_MOVES[side][sq].append(sq - 9)
                if r <= 4:  # 已过河（红方进入 rank 0-4）
                    if f > 0:
                        PAWN_MOVES[side][sq].append(sq - 1)
                    if f < 8:
                        PAWN_MOVES[side][sq].append(sq + 1)
            else:
                if r < 9:
                    PAWN_MOVES[side][sq].append(sq + 9)
                if r >= 5:  # 已过河（黑方进入 rank 5-9）
                    if f > 0:
                        PAWN_MOVES[side][sq].append(sq - 1)
                    if f < 8:
                        PAWN_MOVES[side][sq].append(sq + 1)

    # 反向兵攻击表
    for sq in range(90):
        r, f = divmod(sq, 9)
        # 红兵向上走（rank 减小），所以攻击 sq 的红兵在 sq 下方一格
        if r < 9:
            src = sq + 9
            PAWN_ATTACKERS[RED][sq].append(src)
        # 红兵过河后才能横走；能横走攻击 sq 的兵，其自身 rank <= 4
        if r <= 4:
            if f > 0:
                PAWN_ATTACKERS[RED][sq].append(r * 9 + f - 1)
            if f < 8:
                PAWN_ATTACKERS[RED][sq].append(r * 9 + f + 1)

        # 黑卒向下走（rank 增大）
        if r > 0:
            src = sq - 9
            PAWN_ATTACKERS[BLACK][sq].append(src)
        if r >= 5:
            if f > 0:
                PAWN_ATTACKERS[BLACK][sq].append(r * 9 + f - 1)
            if f < 8:
                PAWN_ATTACKERS[BLACK][sq].append(r * 9 + f + 1)

    # 车炮射线
    for sq in range(90):
        r, f = divmod(sq, 9)
        rays = []
        for dr, df in _DIRS4:
            nr, nf = r + dr, f + df
            ray = []
            while 0 <= nr < 10 and 0 <= nf < 9:
                ray.append(nr * 9 + nf)
                nr += dr
                nf += df
            rays.append(tuple(ray))
        ORTHO_RAYS[sq] = tuple(rays)


_build_tables()

# ---------------------------------------------------------------------------
# Zobrist 哈希
# ---------------------------------------------------------------------------

_rng = random.Random(20240501)
# 下标 code + 7，范围 0..14
ZOBRIST = [[_rng.getrandbits(64) for _ in range(90)] for _ in range(15)]
ZOBRIST_SIDE = _rng.getrandbits(64)


def zobrist_hash(board) -> int:
    """从头计算局面哈希（包含走子方）。"""
    h = 0
    for sq, code in enumerate(board.sq):
        if code:
            h ^= ZOBRIST[code + 7][sq]
    if board.side == BLACK:
        h ^= ZOBRIST_SIDE
    return h


# ---------------------------------------------------------------------------
# 攻击判断
# ---------------------------------------------------------------------------

def kings_face(a, red_king: int, black_king: int) -> bool:
    """白脸将：双方将帅在同一纵线且中间无子。"""
    if red_king < 0 or black_king < 0:
        return False
    if red_king % 9 != black_king % 9:
        return False
    r1, r2 = red_king // 9, black_king // 9
    if r1 > r2:
        r1, r2 = r2, r1
    f = red_king % 9
    for r in range(r1 + 1, r2):
        if a[r * 9 + f]:
            return False
    return True


def is_attacked(a, sq: int, attacker: int) -> bool:
    """sq 是否被 attacker（RED/BLACK）一方攻击。

    将帅贴身、白脸将、马、兵、车、炮都检查。士象由于不能越过九宫/河界，
    在正常局面下不可能攻击到对方将帅，因此这里省略。
    """
    r, f = divmod(sq, 9)

    # 兵/卒
    for src in PAWN_ATTACKERS[attacker][sq]:
        if a[src] == attacker * PAWN:
            return True

    # 马（检查马腿）
    for src, leg in KNIGHT_ATTACKERS[sq]:
        if a[src] == attacker * KNIGHT and a[leg] == 0:
            return True

    # 将帅贴身
    for dr, df in _DIRS4:
        nr, nf = r + dr, f + df
        if 0 <= nr < 10 and 0 <= nf < 9:
            if a[nr * 9 + nf] == attacker * KING:
                return True

    # 白脸将（沿纵线看第一个子）
    for dr in (-1, 1):
        nr = r + dr
        while 0 <= nr < 10:
            c = a[nr * 9 + f]
            if c:
                if c == attacker * KING:
                    return True
                break
            nr += dr

    # 车、炮。每条射线：第一个子若是敌车则被攻击；
    # 越过第一个子后，遇到的第一个若是敌炮则被炮攻击。
    enemy_rook = attacker * ROOK
    enemy_cannon = attacker * CANNON
    for ray in ORTHO_RAYS[sq]:
        screen = False
        for p in ray:
            c = a[p]
            if c:
                if not screen:
                    if c == enemy_rook:
                        return True
                    screen = True
                else:
                    if c == enemy_cannon:
                        return True
                    break
    return False


def in_check(board, side: int | None = None) -> bool:
    """side 一方是否被将军（包含白脸将）。"""
    if side is None:
        side = board.side
    if side == RED:
        k = board.kings["w"]
        enemy = BLACK
    else:
        k = board.kings["b"]
        enemy = RED
    if k < 0:
        return False
    if kings_face(board.sq, board.kings["w"], board.kings["b"]):
        return True
    return is_attacked(board.sq, k, enemy)


# ---------------------------------------------------------------------------
# 走法生成
# ---------------------------------------------------------------------------

def generate_pseudo(board, captures_only: bool = False):
    """生成伪合法走法（不检查己方将帅安全）。"""
    a = board.sq
    side = board.side
    red = side > 0
    out = []
    append = out.append

    for f in range(90):
        c = a[f]
        if c == 0 or (c > 0) != red:
            continue
        ac = c if c > 0 else -c

        if ac == ROOK:
            for ray in ORTHO_RAYS[f]:
                for t in ray:
                    tc = a[t]
                    if tc == 0:
                        if not captures_only:
                            append((f, t))
                    else:
                        if (tc > 0) != red:
                            append((f, t))
                        break

        elif ac == CANNON:
            for ray in ORTHO_RAYS[f]:
                screen = False
                for t in ray:
                    tc = a[t]
                    if not screen:
                        if tc == 0:
                            if not captures_only:
                                append((f, t))
                        else:
                            screen = True
                    else:
                        if tc:
                            if (tc > 0) != red:
                                append((f, t))
                            break

        elif ac == KNIGHT:
            for t, leg in KNIGHT_MOVES[f]:
                if a[leg]:
                    continue
                tc = a[t]
                if tc == 0:
                    if not captures_only:
                        append((f, t))
                elif (tc > 0) != red:
                    append((f, t))

        elif ac == PAWN:
            for t in PAWN_MOVES[side][f]:
                tc = a[t]
                if tc == 0:
                    if not captures_only:
                        append((f, t))
                elif (tc > 0) != red:
                    append((f, t))

        elif ac == KING:
            for t in KING_MOVES[side][f]:
                tc = a[t]
                if tc == 0:
                    if not captures_only:
                        append((f, t))
                elif (tc > 0) != red:
                    append((f, t))

        elif ac == ADVISOR:
            for t in ADVISOR_MOVES[side][f]:
                tc = a[t]
                if tc == 0:
                    if not captures_only:
                        append((f, t))
                elif (tc > 0) != red:
                    append((f, t))

        else:  # BISHOP
            for t, eye in BISHOP_MOVES[side][f]:
                if a[eye]:
                    continue
                tc = a[t]
                if tc == 0:
                    if not captures_only:
                        append((f, t))
                elif (tc > 0) != red:
                    append((f, t))

    return out


def _filter_legal(board, moves):
    """把伪合法走法过滤为合法走法。"""
    a = board.sq
    side = board.side
    enemy = -side
    red = side > 0
    kr = board.kings["w"]
    kb = board.kings["b"]
    out = []

    for f, t in moves:
        moving = a[f]
        captured = a[t]
        # 正常情况下不会生成吃将帅的着法；防御异常 FEN
        if captured == enemy * KING:
            continue
        a[f] = 0
        a[t] = moving
        nkr, nkb = kr, kb
        if moving == KING:
            nkr = t
        elif moving == -KING:
            nkb = t

        safe = not kings_face(a, nkr, nkb)
        if safe:
            own_king = nkr if red else nkb
            if own_king >= 0:
                safe = not is_attacked(a, own_king, enemy)
            else:
                # 非标准测试局面可能没有将帅；此时只检查走子规则
                safe = True

        a[f] = moving
        a[t] = captured
        if safe:
            out.append((f, t))
    return out


def legal_moves(board):
    """生成全部合法走法。"""
    return _filter_legal(board, generate_pseudo(board))


def legal_captures(board):
    """生成全部合法吃子走法（用于静态搜索）。"""
    return _filter_legal(board, generate_pseudo(board, captures_only=True))


def _path_clear(a, f: int, t: int) -> bool:
    if f // 9 == t // 9:
        step = 1 if t > f else -1
        for p in range(f + step, t, step):
            if a[p]:
                return False
        return True
    if f % 9 == t % 9:
        step = 9 if t > f else -9
        for p in range(f + step, t, step):
            if a[p]:
                return False
        return True
    return False


def _pseudo_legal(board, f: int, t: int) -> bool:
    """单个走法是否符合棋子走子规则（不含将帅安全）。"""
    if not (0 <= f < 90 and 0 <= t < 90) or f == t:
        return False
    a = board.sq
    c = a[f]
    if c == 0 or (c > 0) != (board.side > 0):
        return False
    tc = a[t]
    if tc and (tc > 0) == (c > 0):
        return False

    ac = c if c > 0 else -c
    if ac == ROOK:
        return _path_clear(a, f, t)
    if ac == CANNON:
        if f // 9 != t // 9 and f % 9 != t % 9:
            return False
        if f // 9 == t // 9:
            step = 1 if t > f else -1
        else:
            step = 9 if t > f else -9
        screens = 0
        for p in range(f + step, t, step):
            if a[p]:
                screens += 1
        if tc:
            return screens == 1
        return screens == 0
    if ac == KNIGHT:
        for nt, leg in KNIGHT_MOVES[f]:
            if nt == t:
                return a[leg] == 0
        return False
    if ac == BISHOP:
        for nt, eye in BISHOP_MOVES[board.side][f]:
            if nt == t:
                return a[eye] == 0
        return False
    if ac == ADVISOR:
        return t in ADVISOR_MOVES[board.side][f]
    if ac == KING:
        return t in KING_MOVES[board.side][f]
    # PAWN
    return t in PAWN_MOVES[board.side][f]


def is_move_legal(board, move) -> bool:
    """判断给定走法是否合法。"""
    try:
        f, t = move
    except (TypeError, ValueError):
        return False
    if not _pseudo_legal(board, f, t):
        return False
    return bool(_filter_legal(board, [(f, t)]))


# ---------------------------------------------------------------------------
# perft
# ---------------------------------------------------------------------------

def perft(board, depth: int) -> int:
    """标准 perft，用于验证走法生成。"""
    if depth <= 0:
        return 1
    moves = legal_moves(board)
    if depth == 1:
        return len(moves)
    total = 0
    for m in moves:
        board.make(m)
        total += perft(board, depth - 1)
        board.unmake()
    return total
