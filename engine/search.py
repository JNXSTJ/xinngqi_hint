"""Alpha-Beta / PVS 搜索。

特性：
* 迭代加深
* Alpha-Beta + 主变例搜索（PVS）
* Zobrist 置换表（TT）
* 走法排序：TT 着法、MVV-LVA 吃子、killer、history
* 静态搜索（quiescence），被将军时搜索全部应将
* 通过 time.perf_counter() 检查时限，超时抛内部异常安全中断

对外只暴露 ``best_move(board, time_limit, depth_limit)``。
"""

from __future__ import annotations

import time

from . import movegen
from .eval import side_evaluate
from .movegen import RED, BLACK, ORDER_VALUE

MATE = 30000
MATE_THRESHOLD = MATE - 1000
INF = 100000

TT_BITS = 18
TT_SIZE = 1 << TT_BITS
TT_MASK = TT_SIZE - 1
MAX_PLY = 128

# 置换表标志
TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2


class _Timeout(Exception):
    """内部超时异常，不向调用方泄漏。"""


class _Searcher:
    def __init__(self, board, time_limit: float, depth_limit: int):
        self.board = board
        self.start = time.perf_counter()
        limit = float(time_limit)
        if limit < 0.0:
            limit = 0.0
        self.deadline = self.start + limit
        self.depth_limit = max(1, int(depth_limit))
        self.nodes = 0
        self.tt = [None] * TT_SIZE
        self.killer = [[None, None] for _ in range(MAX_PLY + 2)]
        # history[颜色][from*90+to]
        self.history = [[0] * 8100 for _ in range(2)]
        self.pv_table = [[None] * (MAX_PLY + 1) for _ in range(MAX_PLY + 1)]
        self.pv_len = [0] * (MAX_PLY + 1)

    # ------------------------------------------------------------------
    # 时间与置换表
    # ------------------------------------------------------------------
    def _tick(self) -> None:
        self.nodes += 1
        if (self.nodes & 1023) == 0:
            if time.perf_counter() >= self.deadline:
                raise _Timeout

    def _ensure_time(self) -> None:
        if time.perf_counter() >= self.deadline:
            raise _Timeout

    def _probe(self, key: int):
        e = self.tt[key & TT_MASK]
        if e is not None and e[0] == key:
            return e
        return None

    def _store(self, key: int, depth: int, score: int, flag: int, move, ply: int) -> None:
        # 将杀分转换成与根节点无关的形式，避免不同 ply 复用 TT 时出错
        if score >= MATE_THRESHOLD:
            score += ply
        elif score <= -MATE_THRESHOLD:
            score -= ply
        idx = key & TT_MASK
        old = self.tt[idx]
        if old is None or old[0] != key or depth >= old[1]:
            self.tt[idx] = (key, depth, score, flag, move)

    # ------------------------------------------------------------------
    # 走法排序
    # ------------------------------------------------------------------
    def _order(self, moves, ply: int, tt_move=None):
        a = self.board.sq
        side_idx = 0 if self.board.side == RED else 1
        hist = self.history[side_idx]
        k0, k1 = self.killer[ply] if ply < MAX_PLY else (None, None)
        scored = []

        for m in moves:
            f, t = m
            if m == tt_move:
                s = 1 << 30
            else:
                victim = a[t]
                if victim:
                    s = 1_000_000 + ORDER_VALUE[abs(victim)] * 16 - ORDER_VALUE[abs(a[f])]
                elif m == k0:
                    s = 900_000
                elif m == k1:
                    s = 890_000
                else:
                    s = hist[f * 90 + t]
            scored.append((s, m))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored]

    def _remember_cutoff(self, move, depth: int, ply: int) -> None:
        if ply < MAX_PLY:
            k = self.killer[ply]
            if move != k[0]:
                k[1] = k[0]
                k[0] = move
        f, t = move
        idx = f * 90 + t
        side_idx = 0 if self.board.side == RED else 1
        hist = self.history[side_idx]
        v = hist[idx] + depth * depth
        hist[idx] = v if v < 1_000_000 else 1_000_000

    # ------------------------------------------------------------------
    # 静态搜索
    # ------------------------------------------------------------------
    def _quiescence(self, alpha: int, beta: int, ply: int, qdepth: int) -> int:
        self._tick()
        if ply >= MAX_PLY:
            return side_evaluate(self.board)

        self.pv_len[ply] = ply
        checked = movegen.in_check(self.board)

        if checked:
            if qdepth >= 12:
                # 极端情况下避免无限将军；至少判断是否已经被将死
                moves = movegen.legal_moves(self.board)
                if not moves:
                    return -MATE + ply
                return side_evaluate(self.board)
            moves = movegen.legal_moves(self.board)
            if not moves:
                return -MATE + ply
            best = -INF
        else:
            stand = side_evaluate(self.board)
            if stand >= beta:
                return stand
            if stand > alpha:
                alpha = stand
            if qdepth >= 8:
                return alpha
            moves = movegen.legal_captures(self.board)
            if not moves:
                return alpha
            best = alpha

        moves = self._order(moves, ply)
        for m in moves:
            self.board.make(m)
            score = -self._quiescence(-beta, -alpha, ply + 1, qdepth + 1)
            self.board.unmake()

            if score > best:
                best = score
                if score > alpha:
                    alpha = score
            if alpha >= beta:
                break
        return best

    # ------------------------------------------------------------------
    # 主搜索
    # ------------------------------------------------------------------
    def _negamax(self, depth: int, alpha: int, beta: int, ply: int) -> int:
        self._tick()
        if ply >= MAX_PLY:
            return side_evaluate(self.board)

        self.pv_len[ply] = ply
        key = self.board.hash
        entry = self._probe(key)
        tt_move = None
        if entry is not None:
            tt_move = entry[4]
            if entry[1] >= depth:
                score = entry[2]
                if score >= MATE_THRESHOLD:
                    score -= ply
                elif score <= -MATE_THRESHOLD:
                    score += ply
                flag = entry[3]
                if flag == TT_EXACT:
                    return score
                if flag == TT_LOWER:
                    if score > alpha:
                        alpha = score
                else:  # TT_UPPER
                    if score < beta:
                        beta = score
                if alpha >= beta:
                    return score

        if depth <= 0:
            return self._quiescence(alpha, beta, ply, 0)

        moves = movegen.legal_moves(self.board)
        if not moves:
            # 象棋中无子可动同样判负（将死或困毙）
            return -MATE + ply

        moves = self._order(moves, ply, tt_move)
        alpha_orig = alpha
        best = -INF
        best_move = None
        first = True

        for m in moves:
            capture = self.board.sq[m[1]] != 0
            self.board.make(m)
            if first:
                score = -self._negamax(depth - 1, -beta, -alpha, ply + 1)
                first = False
            else:
                # PVS：先用零窗口试探，失败高再全窗口重搜
                score = -self._negamax(depth - 1, -alpha - 1, -alpha, ply + 1)
                if alpha < score < beta:
                    score = -self._negamax(depth - 1, -beta, -alpha, ply + 1)
            self.board.unmake()

            if score > best:
                best = score
                best_move = m
                # 三角 PV 表
                self.pv_table[ply][ply] = m
                child_len = self.pv_len[ply + 1]
                for j in range(ply + 1, child_len):
                    self.pv_table[ply][j] = self.pv_table[ply + 1][j]
                self.pv_len[ply] = child_len if child_len > ply + 1 else ply + 1

            if best > alpha:
                alpha = best
            if alpha >= beta:
                if not capture:
                    self._remember_cutoff(m, depth, ply)
                break

        if best <= alpha_orig:
            flag = TT_UPPER
        elif best >= beta:
            flag = TT_LOWER
        else:
            flag = TT_EXACT
        self._store(key, depth, best, flag, best_move, ply)
        return best

    # ------------------------------------------------------------------
    # 根节点
    # ------------------------------------------------------------------
    def _search_root(self, depth: int, prev_best):
        moves = movegen.legal_moves(self.board)
        if not moves:
            return -MATE, None
        moves = self._order(moves, 0, prev_best)

        self.pv_len[0] = 0
        alpha = -INF
        beta = INF
        best = -INF
        best_move = None
        first = True

        for m in moves:
            self._ensure_time()
            self.board.make(m)
            if first:
                score = -self._negamax(depth - 1, -beta, -alpha, 1)
                first = False
            else:
                score = -self._negamax(depth - 1, -alpha - 1, -alpha, 1)
                if score > alpha:
                    score = -self._negamax(depth - 1, -beta, -alpha, 1)
            self.board.unmake()

            if score > best:
                best = score
                best_move = m
                self.pv_table[0][0] = m
                child_len = self.pv_len[1]
                for j in range(1, child_len):
                    self.pv_table[0][j] = self.pv_table[1][j]
                self.pv_len[0] = child_len if child_len > 1 else 1
            if best > alpha:
                alpha = best

        pv = [x for x in self.pv_table[0][:self.pv_len[0]] if x is not None]
        if best_move is not None and (not pv or pv[0] != best_move):
            pv = [best_move] + pv
        return best, pv

    # ------------------------------------------------------------------
    # 迭代加深入口
    # ------------------------------------------------------------------
    def run(self) -> dict:
        board = self.board
        root_moves = movegen.legal_moves(board)
        if not root_moves:
            # 红方视角：轮到红方无棋可走即红负；轮到黑方无棋可走即红胜
            score = -MATE if board.side == RED else MATE
            return {"move": None, "score": score, "depth": 0, "pv": [], "nodes": 0}

        best_move = root_moves[0]
        best_pv = [best_move]
        best_score = 0
        completed_depth = 0
        prev_best = None

        for depth in range(1, self.depth_limit + 1):
            if time.perf_counter() >= self.deadline:
                break
            try:
                score, pv = self._search_root(depth, prev_best)
            except _Timeout:
                break
            if pv is None:
                break
            best_score = score
            best_pv = pv
            best_move = pv[0]
            prev_best = best_move
            completed_depth = depth
            if abs(score) >= MATE_THRESHOLD:
                break

        # 根节点是黑方时，内部 negamax 分是黑方视角，需要转回红方视角
        score_red = best_score if board.side == RED else -best_score
        return {
            "move": best_move,
            "score": int(score_red),
            "depth": completed_depth,
            "pv": list(best_pv),
            "nodes": self.nodes,
        }


def best_move(board, time_limit: float = 2.0, depth_limit: int = 64) -> dict:
    """搜索最佳走法。

    返回 ``{"move": (f,t), "score": int, "depth": int, "pv": [...], "nodes": int}``。
    score 为红方视角；将死分为 ±(30000 - ply)。
    """
    search_board = board.copy()
    s = _Searcher(search_board, time_limit, depth_limit)
    return s.run()
