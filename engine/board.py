"""中国象棋棋盘表示。

对外接口保持稳定：``Board.from_fen``、``fen``、``turn``、``legal_moves``、
``is_legal``、``make``、``unmake``、``king_square``、``piece_at``、``copy``。

内部棋盘用 90 个整数表示，红正黑负；同时增量维护 Zobrist 哈希，
供搜索里的置换表使用。
"""

from __future__ import annotations

from . import movegen
from .movegen import BLACK, RED, KING, CODE_TO_FEN, FEN_TO_CODE, ZOBRIST, ZOBRIST_SIDE

FEN_START = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"


class Board:
    """90 格中国象棋棋盘。"""

    __slots__ = ("sq", "turn", "side", "kings", "history",
                 "halfmove", "fullmove", "hash")

    def __init__(self, fen: str = FEN_START):
        self.sq = [0] * 90
        self.turn = "w"
        self.side = RED
        self.kings = {"w": -1, "b": -1}
        self.history = []
        self.halfmove = 0
        self.fullmove = 1
        self.hash = 0
        self._load_fen(fen)

    # ------------------------------------------------------------------
    # FEN
    # ------------------------------------------------------------------
    @classmethod
    def from_fen(cls, fen: str) -> "Board":
        """从 FEN 建立棋盘。允许省略后面的走子方/回合字段。"""
        obj = cls.__new__(cls)
        obj.sq = [0] * 90
        obj.turn = "w"
        obj.side = RED
        obj.kings = {"w": -1, "b": -1}
        obj.history = []
        obj.halfmove = 0
        obj.fullmove = 1
        obj.hash = 0
        obj._load_fen(fen)
        return obj

    def _load_fen(self, fen: str) -> None:
        parts = fen.strip().split()
        if not parts:
            raise ValueError("空 FEN")
        rows = parts[0].split("/")
        if len(rows) != 10:
            raise ValueError(f"FEN 棋盘部分应有 10 行，实际 {len(rows)} 行: {parts[0]!r}")

        sq = [0] * 90
        for r, row in enumerate(rows):
            f = 0
            for ch in row:
                if "1" <= ch <= "9":
                    f += ord(ch) - 48
                elif ch in FEN_TO_CODE:
                    if f >= 9:
                        raise ValueError(f"FEN 第 {r} 行超过 9 列: {row!r}")
                    sq[r * 9 + f] = FEN_TO_CODE[ch]
                    f += 1
                else:
                    raise ValueError(f"FEN 非法字符 {ch!r}（第 {r} 行）")
            if f != 9:
                raise ValueError(f"FEN 第 {r} 行只有 {f} 列: {row!r}")

        # 走子方：缺省红方
        side = "w"
        if len(parts) >= 2 and parts[1]:
            t = parts[1].lower()
            if t in ("w", "r", "red"):
                side = "w"
            elif t in ("b", "black"):
                side = "b"
            else:
                raise ValueError(f"FEN 非法走子方: {parts[1]!r}")

        self.sq = sq
        self.turn = side
        self.side = RED if side == "w" else BLACK
        self.kings = {"w": -1, "b": -1}
        for i, c in enumerate(sq):
            if c == KING:
                self.kings["w"] = i
            elif c == -KING:
                self.kings["b"] = i

        def _int_field(idx: int, default: int) -> int:
            if len(parts) > idx and parts[idx].lstrip("+-").isdigit():
                return int(parts[idx])
            return default

        self.halfmove = max(0, _int_field(3, 0))
        self.fullmove = max(1, _int_field(4, 1))
        self.history = []
        self.hash = movegen.zobrist_hash(self)

    def fen(self) -> str:
        """输出完整 FEN（走子方、王车易位占位、半回合、回合数）。"""
        rows = []
        for r in range(10):
            out = []
            empty = 0
            for f in range(9):
                c = self.sq[r * 9 + f]
                if c == 0:
                    empty += 1
                else:
                    if empty:
                        out.append(str(empty))
                        empty = 0
                    out.append(CODE_TO_FEN[c])
            if empty:
                out.append(str(empty))
            rows.append("".join(out))
        side = "w" if self.side == RED else "b"
        return f"{'/'.join(rows)} {side} - - {self.halfmove} {self.fullmove}"

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def piece_at(self, sq: int):
        """返回 'R'/'n'...；空格返回 None。"""
        if not 0 <= sq < 90:
            raise IndexError(sq)
        c = self.sq[sq]
        return CODE_TO_FEN[c] if c else None

    def king_square(self, color: str):
        """color 为 'w' 或 'b'，返回将帅所在格；不存在返回 None。"""
        if color not in ("w", "b"):
            raise ValueError("color 必须是 'w' 或 'b'")
        k = self.kings[color]
        return k if k >= 0 else None

    def legal_moves(self):
        return movegen.legal_moves(self)

    def is_legal(self, move) -> bool:
        return movegen.is_move_legal(self, move)

    # ------------------------------------------------------------------
    # 走子 / 撤销
    # ------------------------------------------------------------------
    def make(self, move) -> None:
        """执行走法。不做合法性校验（由上层保证），但正确维护历史与状态。"""
        f, t = move
        a = self.sq
        piece = a[f]
        captured = a[t]
        if piece == 0:
            raise ValueError(f"起点没有棋子: {move!r}")

        # 保存撤销所需的信息
        self.history.append((
            f, t, piece, captured,
            self.turn, self.hash,
            self.kings["w"], self.kings["b"],
            self.halfmove, self.fullmove,
        ))

        a[f] = 0
        a[t] = piece
        if piece == KING:
            self.kings["w"] = t
        elif piece == -KING:
            self.kings["b"] = t

        # 增量更新哈希
        h = self.hash
        h ^= ZOBRIST[piece + 7][f]
        h ^= ZOBRIST[piece + 7][t]
        if captured:
            h ^= ZOBRIST[captured + 7][t]
        h ^= ZOBRIST_SIDE
        self.hash = h

        if captured or (piece if piece > 0 else -piece) == movegen.PAWN:
            self.halfmove = 0
        else:
            self.halfmove += 1
        if self.side == BLACK:
            self.fullmove += 1

        self.side = -self.side
        self.turn = "w" if self.side == RED else "b"

    def unmake(self) -> None:
        """撤销上一步。"""
        if not self.history:
            raise IndexError("没有可撤销的走法")
        (f, t, piece, captured, turn, old_hash,
         kr, kb, halfmove, fullmove) = self.history.pop()
        self.sq[f] = piece
        self.sq[t] = captured
        self.turn = turn
        self.side = RED if turn == "w" else BLACK
        self.hash = old_hash
        self.kings["w"] = kr
        self.kings["b"] = kb
        self.halfmove = halfmove
        self.fullmove = fullmove

    # ------------------------------------------------------------------
    # 复制与调试
    # ------------------------------------------------------------------
    def copy(self) -> "Board":
        b = Board.__new__(Board)
        b.sq = self.sq.copy()
        b.turn = self.turn
        b.side = self.side
        b.kings = dict(self.kings)
        b.history = list(self.history)
        b.halfmove = self.halfmove
        b.fullmove = self.fullmove
        b.hash = self.hash
        return b

    def __str__(self) -> str:
        lines = []
        for r in range(10):
            row = []
            for f in range(9):
                c = self.sq[r * 9 + f]
                row.append(CODE_TO_FEN[c] if c else ".")
            lines.append(f"{r} " + " ".join(row))
        lines.append("  a b c d e f g h i")
        lines.append(f"turn={'w' if self.side == RED else 'b'} hash={self.hash:016x}")
        return "\n".join(lines)

    __repr__ = __str__
