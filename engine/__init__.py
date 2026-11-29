"""纯 Python 中国象棋引擎核心。

用法::

    from engine.board import Board
    from engine.search import best_move
    from engine.notate import to_chinese, to_iccs
"""

from .board import Board, FEN_START
from .eval import evaluate
from .movegen import perft
from .notate import to_chinese, to_iccs
from .search import best_move

__all__ = [
    "Board", "FEN_START", "evaluate", "perft",
    "to_chinese", "to_iccs", "best_move",
]
