# -*- coding: utf-8 -*-
"""整机联调自测：假游戏窗口 + 真 App 主循环（截图→识别→认走法→引擎→画箭头）。

运行：python -m xiangqi_hint.tests.e2e_app
窗口会短暂出现在屏幕上，几秒后自动关闭。
"""
from __future__ import annotations

import time

from xiangqi_hint import calibration, capture, engine_api
from xiangqi_hint import profile as pf
from xiangqi_hint import recognize as rc
from xiangqi_hint.app import App
from xiangqi_hint.tests.e2e_fake import FakeGame


def pump(app: App, seconds: float) -> None:
    t0 = time.time()
    while time.time() - t0 < seconds:
        app.root.update()
        time.sleep(0.03)


def main() -> int:
    capture.set_dpi_aware()
    game = FakeGame()
    time.sleep(0.6)
    game.root.update()

    app = App()
    app.root.geometry("+900+80")          # 别挡住测试窗口
    app.root.update()

    win = capture.find_window("天天象棋(测试")
    if not win:
        print("找不到测试窗口")
        return 1
    frame, _ = capture.grab_window(win["hwnd"])
    fh, fw = frame.shape[:2]
    view = calibration.bv.BoardView(34, 34, 8 * game.cell, 9 * game.cell)

    res = calibration.calibrate([frame], view)
    print(f"标定: 翻转={res['flipped']} 错={res['errors']}")
    app.templates = res["templates"]
    app.recognizer = rc.Recognizer(app.templates)
    app.profile = pf.Profile(window_title=win["title"],
                             view_rel=res["view"].to_rel(fw, fh),
                             flipped=res["flipped"], frame_size=(fw, fh), think_seconds=0.5)
    app.hwnd = win["hwnd"]
    app.running = True
    app._pending = None
    app.think_var.set("0.5")

    ok = True
    pump(app, 2.5)
    print("初始局面: turn =", app.turn, " 建议 =", app.hint_label.cget("text"))
    if app.logical != rc.start_board():
        print("初始局面识别不对")
        ok = False

    # 红走 炮二平五 (b2 -> e2)
    game.step(70, 67)
    pump(app, 3.0)
    print("红走后: turn =", app.turn, " 上一步 =", app.last_move, " 建议 =", app.hint_label.cget("text"))
    if app.last_move != (70, 67) or app.turn != "b":
        print("没认对红方这步")
        ok = False

    # 黑走 马8进7 (b9 -> c7): (1 -> 20)
    game.step(1, 20)
    pump(app, 3.0)
    print("黑走后: turn =", app.turn, " 上一步 =", app.last_move, " 建议 =", app.hint_label.cget("text"))
    if app.last_move != (1, 20) or app.turn != "w":
        print("没认对黑方这步")
        ok = False

    hint = app._last_hint
    if not hint or not hint.get("move"):
        print("没有给出建议")
        ok = False
    else:
        legal = engine_api.legal_moves(app.fen_var.get())
        inside = tuple(hint["move"]) in legal
        print("建议 =", hint.get("chinese"), " 在合法列表里:", inside, " 分数:", hint["score"],
              " 深度:", hint["depth"])
        ok = ok and inside

    drew = len(app.overlay.canvas.find_all())
    print("提示层图元数量:", drew)
    ok = ok and drew > 0

    app.running = False
    game.close()
    app.on_close()
    print("结果:", "通过" if ok else "有问题")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
