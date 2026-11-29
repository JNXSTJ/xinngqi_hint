# -*- coding: utf-8 -*-
"""端到端自测：开一个假的「游戏窗口」显示合成棋盘，然后走真实的
窗口枚举 -> 截屏 -> 识别 流程，验证整条链路（含 DPI 缩放）。

运行：python -m xiangqi_hint.tests.e2e_fake
"""
from __future__ import annotations

import time
import tkinter as tk

import numpy as np
from PIL import ImageTk

from xiangqi_hint import boardview as bv
from xiangqi_hint import calibration, capture, recognize as rc
from xiangqi_hint.tests import synth

TITLE = "天天象棋(测试窗口)"


class FakeGame:
    def __init__(self, cell: int = 64, skin: str = "wood") -> None:
        self.cell = cell
        self.skin = skin
        self.root = tk.Tk()
        self.root.title(TITLE)
        self.root.geometry("+60+60")
        self.root.attributes("-topmost", True)
        self.root.lift()
        self.root.focus_force()
        self.board = rc.start_board()
        self.canvas = tk.Canvas(self.root, highlightthickness=0, bd=0)
        self.canvas.pack()
        self._photo = None
        self.redraw()

    def redraw(self, highlight=None) -> None:
        img, self.view = synth.render(self.board, cell=self.cell, skin=self.skin, highlight=highlight)
        self._photo = ImageTk.PhotoImage(img)
        self.canvas.config(width=img.width, height=img.height)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._photo)
        self.root.update()

    def step(self, frm: int, to: int) -> None:
        self.board[to] = self.board[frm]
        self.board[frm] = None
        self.redraw(highlight=(frm, to))

    def close(self) -> None:
        try:
            self.root.destroy()
        except Exception:  # noqa: BLE001
            pass


def main() -> int:
    capture.set_dpi_aware()
    game = FakeGame()
    time.sleep(0.6)
    game.root.update()

    win = capture.find_window("天天象棋(测试")
    if not win:
        print("没找到测试窗口")
        return 1
    print("窗口:", win)

    frame, origin = capture.grab_window(win["hwnd"])
    print("截图:", frame.shape, "客户区原点:", origin)

    # 已知棋盘外框：图里棋盘线框 = (margin, margin, 8*cell, 9*cell)
    m = 34
    view = bv.BoardView(m, m, 8 * game.cell, 9 * game.cell)
    print("view:", view)

    frames = [frame]
    for _ in range(2):
        time.sleep(0.15)
        frames.append(capture.grab_window(win["hwnd"])[0])

    res = calibration.calibrate(frames, view)
    print(f"标定: 翻转={res['flipped']} 错={res['errors']} 字色差={res['color_sep']:.0f} "
          f"判空分离度={res['occ_margin']:.0f}")
    rec = rc.Recognizer(res["templates"])
    ok = res["errors"] == 0

    # 走几步再认一次
    for frm, to in [(81, 63), (0, 18), (63, 54), (18, 27)]:
        game.step(frm, to)
        time.sleep(0.2)
        fr, _ = capture.grab_window(win["hwnd"])
        board, diag = rec.classify(view.patches(fr))
        truth = game.board
        bad = [s for s in range(90) if truth[s] != board[s]]
        print(f"走 {frm}->{to}: 认错 {len(bad)} 个 {[(s, truth[s], board[s]) for s in bad[:6]]}")
        ok = ok and not bad

    game.close()
    print("结果:", "通过" if ok else "有问题")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
