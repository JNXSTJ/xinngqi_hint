# -*- coding: utf-8 -*-
"""主程序：控制面板 + 自动截图识别 + 引擎分析 + 棋盘上画箭头。

用法：python -m xiangqi_hint.app
"""
from __future__ import annotations

import os
import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import List, Optional, Tuple

import numpy as np

from . import boardview as bv
from . import calib_gui, calibration, capture, debugviz, engine_api, profile as pf, recognize as rc
from .overlay import Overlay

CHARS = {
    "K": "帅", "A": "仕", "B": "相", "N": "马", "R": "车", "C": "炮", "P": "兵",
    "k": "将", "a": "士", "b": "象", "n": "马", "r": "车", "c": "炮", "p": "卒",
}


def board_desc(board: List[Optional[str]]) -> str:
    rows = []
    for r in range(bv.RANKS):
        rows.append("".join(CHARS.get(p, "?") if p else "·" for p in board[r * 9:(r + 1) * 9]))
    return "\n".join(rows)


class App:
    INTERVAL = 500          # 截图间隔 ms
    SETTLE = 0.25           # 检测到变化后再等一会儿，避开走子动画

    def __init__(self) -> None:
        capture.set_dpi_aware()
        self.root = tk.Tk()
        self.root.title("天天象棋 · 智能提示")
        self.root.geometry("560x520+80+80")
        self.overlay = Overlay(self.root)

        self.hwnd: Optional[int] = None
        self.profile: Optional[pf.Profile] = pf.load_profile()
        self.templates: Optional[rc.TemplateSet] = None
        self.recognizer: Optional[rc.Recognizer] = None
        self.running = False
        self.turn = "w"
        self.logical: Optional[List[Optional[str]]] = None
        self.last_move: Optional[Tuple[int, int]] = None
        self._pending: Optional[str] = None
        self._change_at = 0.0
        self._gen = 0
        self._q: "queue.Queue" = queue.Queue()
        self._frame: Optional[np.ndarray] = None
        self._view: Optional[bv.BoardView] = None
        self._last_hint: Optional[dict] = None

        self._build_ui()
        self._load_templates()
        self.refresh_windows()
        self.root.after(200, self.tick)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        ok, msg = engine_api.engine_ready()
        self.set_status(msg if ok else msg + "（无法给出建议）")

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        pad = dict(padx=10, pady=5)
        top = ttk.Frame(self.root)
        top.pack(fill="x", **pad)

        ttk.Label(top, text="游戏窗口：").pack(side="left")
        self.win_var = tk.StringVar()
        self.win_box = ttk.Combobox(top, textvariable=self.win_var, state="readonly", width=34)
        self.win_box.pack(side="left", fill="x", expand=True)
        ttk.Button(top, text="刷新", width=6, command=self.refresh_windows).pack(side="left", padx=(6, 0))

        bar = ttk.Frame(self.root)
        bar.pack(fill="x", **pad)
        self.calib_btn = ttk.Button(bar, text="① 标定棋盘", command=self.on_calibrate)
        self.calib_btn.pack(side="left")
        self.start_btn = ttk.Button(bar, text="② 开始提示", command=self.on_start)
        self.start_btn.pack(side="left", padx=6)
        self.stop_btn = ttk.Button(bar, text="停止", command=self.on_stop, state="disabled")
        self.stop_btn.pack(side="left")
        ttk.Button(bar, text="看识别图", command=self.on_debug_image).pack(side="left", padx=6)

        opt = ttk.Frame(self.root)
        opt.pack(fill="x", **pad)
        ttk.Label(opt, text="思考时间(秒)：").pack(side="left")
        self.think_var = tk.StringVar(value=str(self.profile.think_seconds if self.profile else 1.5))
        ttk.Spinbox(opt, from_=0.3, to=10.0, increment=0.2, width=6,
                    textvariable=self.think_var).pack(side="left")
        ttk.Label(opt, text="   轮到：").pack(side="left")
        self.turn_var = tk.StringVar(value={"auto": "自动", "w": "红方", "b": "黑方"}.get(
            self.profile.turn_mode if self.profile else "auto", "自动"))
        ttk.Combobox(opt, textvariable=self.turn_var, values=["自动", "红方", "黑方"],
                     state="readonly", width=6).pack(side="left")

        self.status = tk.Label(self.root, text="", anchor="w", justify="left",
                               fg="#1b5e20", font=("Microsoft YaHei UI", 11), wraplength=520)
        self.status.pack(fill="x", **pad)

        big = tk.Frame(self.root, bg="#FFF8E1", bd=1, relief="solid")
        big.pack(fill="x", padx=10, pady=6)
        self.hint_label = tk.Label(big, text="—", bg="#FFF8E1", fg="#D32F2F",
                                   font=("Microsoft YaHei UI", 26, "bold"))
        self.hint_label.pack(pady=(8, 2))
        self.score_label = tk.Label(big, text="", bg="#FFF8E1", fg="#37474F",
                                    font=("Microsoft YaHei UI", 10))
        self.score_label.pack(pady=(0, 8))

        ttk.Label(self.root, text="当前局面（FEN）：").pack(anchor="w", padx=10)
        self.fen_var = tk.StringVar()
        ttk.Entry(self.root, textvariable=self.fen_var, state="readonly").pack(fill="x", padx=10)

        ttk.Label(self.root, text="识别到的棋盘（调试用）：", foreground="#666").pack(anchor="w", padx=10, pady=(8, 0))
        self.board_label = tk.Label(self.root, text="", anchor="nw", justify="left",
                                    font=("Consolas", 12), fg="#455A64")
        self.board_label.pack(anchor="w", padx=12)

        ttk.Label(self.root, text="F8 开始/停止 · F9 重新识别 · 提示层默认可穿透鼠标",
                  foreground="#888").pack(anchor="w", padx=10, pady=(6, 0))
        self.root.bind("<F8>", lambda e: self.on_stop() if self.running else self.on_start())
        self.root.bind("<F9>", lambda e: self.force_reinit())

    # ------------------------------------------------------------------ 窗口
    #: 列表里要过滤掉的窗口标题（自己这个面板、以及跑着本程序的宿主编排窗口）
    IGNORE_TITLES = ("智能提示", "DeepSeek Harness")
    #: 猜「哪个是游戏窗口」时用的关键字，命中越多越靠前
    GAME_HINTS = ("象棋", "模拟器", "投屏", "scrcpy", "mumu", "雷电", "应用宝",
                  "手游", "引擎", "夜神", "bluestacks", "远程", "mirror")

    def refresh_windows(self) -> None:
        me = os.getpid()
        wins = [w for w in capture.list_windows()
                if w["pid"] != me and not any(k in w["title"] for k in self.IGNORE_TITLES)]
        self._wins = wins
        titles = [f'{w["title"]}   [{w["w"]}×{w["h"]}] {w.get("exe", "")}'.strip() for w in wins]
        self.win_box["values"] = titles
        if not titles:
            self.set_status("没找到可截图的窗口。先把游戏窗口打开。")
            return

        # 优先选上次用的那个窗口
        want = self.profile.window_title if self.profile else ""
        chosen = -1
        if want:
            for i, w in enumerate(wins):
                if want in w["title"]:
                    chosen = i
                    break
        if chosen < 0:
            # 否则按关键字打分猜一个（python.exe 这类自己人的窗口要压下去）
            best, best_score = 0, -1
            for i, w in enumerate(wins):
                t = w["title"].lower()
                sc = sum(1 for k in self.GAME_HINTS if k in t)
                if w.get("exe", "").lower() in ("python.exe", "pythonw.exe"):
                    sc -= 5
                if sc > best_score:
                    best, best_score = i, sc
            chosen = best
        self.win_box.current(chosen)
        w = wins[chosen]
        self.set_status(f"已选窗口：{w['title']}  [{w['w']}×{w['h']}]。"
                        f"如果不对，请在下拉框里自己选。")

    def selected_window(self) -> Optional[dict]:
        idx = self.win_box.current()
        if 0 <= idx < len(getattr(self, "_wins", [])):
            return self._wins[idx]
        return None

    # ------------------------------------------------------------------ 模板
    def _load_templates(self) -> None:
        if not os.path.exists(pf.TEMPLATE_PATH):
            return
        try:
            self.templates = rc.TemplateSet.load(pf.TEMPLATE_PATH)
            if self.templates.occ_w is None:
                # 老格式的标定文件没有判空模型，识别会不稳，直接要求重标
                self.templates = None
                self.set_status("标定数据是旧格式，请重新点【① 标定棋盘】。")
                return
            self.recognizer = rc.Recognizer(self.templates)
            if self.profile:
                self.set_status(f"已加载标定数据（{'翻转棋盘' if self.profile.flipped else '正常棋盘'}）")
        except Exception as e:  # noqa: BLE001
            self.set_status(f"模板加载失败：{e}")

    def on_calibrate(self) -> None:
        win = self.selected_window()
        if not win:
            messagebox.showwarning("提示", "先在上面选一个游戏窗口。")
            return
        capture.activate(win["hwnd"])
        time.sleep(0.35)
        try:
            frame, _ = capture.grab_window(win["hwnd"])
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("截图失败", str(e))
            return

        picker = calib_gui.RectPicker(self.root, frame)
        self.root.wait_window(picker)
        rect = picker.result
        if not rect:
            return
        view = bv.BoardView(*rect)

        self.set_status("正在采集模板…")
        self.root.update()
        frames = [frame]
        for _ in range(2):
            time.sleep(0.22)
            try:
                f2, _ = capture.grab_window(win["hwnd"])
                if f2.shape == frame.shape:
                    frames.append(f2)
            except Exception:  # noqa: BLE001
                break

        try:
            result = calibration.calibrate(frames, view)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("标定失败", str(e))
            return

        errors = result["errors"]
        view = result["view"]          # 自动吸附后的框
        margin = float(result.get("occ_margin", 0.0))
        sep = float(result.get("color_sep", 0.0))
        debug_path = os.path.join(pf.DATA_DIR, "debug_calibration.png")
        marks = {sq: "✗" for sq in range(90) if result["layout"][sq] != result["board"][sq]}
        debugviz.annotate(frames[-1], view, result["board"], marks or None, debug_path)

        problems = []
        if errors:
            problems.append(f"开局局面有 {errors} 个格子没认对")
        if margin <= 0:
            problems.append("「棋子 / 空位」两类完全分不开，判空模型失效")
        elif margin < rc.Recognizer.MIN_OCC_MARGIN:
            problems.append(f"判空分离度偏低（{margin:.0f}）")
        if sep < 5:
            problems.append(f"红黑字色几乎一样（{sep:.0f}）")
        if problems:
            ok = messagebox.askyesno(
                "标定可疑",
                "\n".join("· " + p for p in problems) +
                "\n\n最常见的原因：\n"
                "1. 画面没有停在【标准开局局面】（残局、中局、有弹窗都不行）；\n"
                "2. 棋盘框没贴住最外圈线；\n"
                "3. 游戏窗口选错了。\n\n"
                f"已存标注图：{debug_path}\n仍要保存这次标定吗？")
            if not ok:
                return

        pf.ensure_dir()
        result["templates"].save(pf.TEMPLATE_PATH)
        rel = view.to_rel(frame.shape[1], frame.shape[0])
        self.profile = pf.Profile(
            window_title=win["title"], view_rel=rel, flipped=result["flipped"],
            frame_size=(frame.shape[1], frame.shape[0]),
            think_seconds=float(self.think_var.get() or 1.5),
            turn_mode={"自动": "auto", "红方": "w", "黑方": "b"}.get(self.turn_var.get(), "auto"),
        )
        pf.save_profile(self.profile)
        self.templates = result["templates"]
        self.recognizer = rc.Recognizer(self.templates)
        self.set_status(f"标定完成：{'翻转' if result['flipped'] else '正常'}棋盘，"
                        f"判空分离度 {margin:.0f}，字色差 {sep:.0f}。点『② 开始提示』。")
        debugviz.annotate(frames[-1], view, result["board"], None,
                          os.path.join(pf.DATA_DIR, "debug_calibration.png"))

    # ------------------------------------------------------------------ 运行
    def on_start(self) -> None:
        win = self.selected_window()
        if not win:
            messagebox.showwarning("提示", "先选游戏窗口。")
            return
        if not self.recognizer or not self.profile:
            messagebox.showwarning("提示", "先点【① 标定棋盘】。需要让游戏停在标准开局局面。")
            return
        self.hwnd = win["hwnd"]
        self.running = True
        self.logical = None
        self.last_move = None
        self._last_hint = None
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        capture.activate(self.hwnd)
        self.set_status("已开始：每 0.5 秒看一次棋盘，识别到你的回合就给建议。")

    def on_stop(self) -> None:
        self.running = False
        self.stop_btn.config(state="disabled")
        self.start_btn.config(state="normal")
        self.overlay.hide()
        self.set_status("已停止。")

    def force_reinit(self) -> None:
        self.logical = None
        self.last_move = None
        self.overlay.clear()
        self.set_status("已重置，重新识别当前局面…")

    # ------------------------------------------------------------------ 主循环
    def tick(self) -> None:
        try:
            self._poll_results()
            if self.running and self.hwnd:
                self._scan_once()
        except Exception as e:  # noqa: BLE001
            self.set_status(f"出错：{e}")
        self.root.after(self.INTERVAL, self.tick)

    def _scan_once(self) -> None:
        try:
            frame, origin = capture.grab_window(self.hwnd)
        except Exception as e:  # noqa: BLE001
            self.set_status(f"截图失败：{e}")
            return
        self._frame = frame
        view = self.profile.view(frame.shape[1], frame.shape[0])
        self._view = view
        if not view.is_valid(frame.shape[1], frame.shape[0]):
            self.set_status("棋盘框超出窗口（窗口被缩放/移动了？），请重新标定。")
            return
        visual, diag = self.recognizer.classify(view.patches(frame))
        n_piece = sum(1 for p in visual if p)
        if n_piece > 34:
            self.set_status(f"识别到 {n_piece} 个棋子，但象棋最多 32 个 —— 多半是窗口或棋盘框选错了。"
                            f"重新点【① 标定棋盘】。")
            return
        if n_piece == 0:
            self.set_status("一个棋子都没看到：窗口被挡住了？还是棋盘框不对？")
            return
        if "?" in visual:
            bad = visual.count("?")
            self.set_status(f"有 {bad} 个棋子没认出来（可能是动画/遮挡）。可点『看识别图』排查。")
            return
        logical = bv.visual_to_logical(visual, self.profile.flipped)
        if self.logical is None:
            self._init_position(logical)
            return
        if logical == self.logical:
            self._follow_window()
            return
        # 局面变了：连续两帧都一样才认（避开走子动画/棋子淡入淡出）
        now = time.time()
        key = _bkey(logical)
        if self._pending != key:
            self._pending = key
            self._change_at = now
            return
        if now - self._change_at < self.SETTLE:
            return
        self._pending = None
        self._handle_change(logical)

    def _init_position(self, logical: List[Optional[str]]) -> None:
        start = rc.start_board()
        if logical == start:
            self.turn = "w"
        else:
            mode = {"自动": "auto", "红方": "w", "黑方": "b"}.get(self.turn_var.get(), "auto")
            if mode == "auto":
                # 默认按「我方执红」推断：如果红方少子/局面被动也说不准，先给红方
                self.turn = "w"
            else:
                self.turn = mode
        self.logical = list(logical)
        self.last_move = None
        self._update_view_labels()
        if logical != start:
            self.set_status(f"已按当前局面识别（假定轮到{'红方' if self.turn == 'w' else '黑方'}）。"
                            f"如果方向不对：把上面『轮到』改成另一边，再按 F9。")
        self._analyze()

    def _handle_change(self, logical: List[Optional[str]]) -> None:
        prev = self.logical or []
        cands = _diff_moves(prev, logical)
        fen = bv.board_to_fen(prev, self.turn)
        legal: List[Tuple[int, int]] = []
        try:
            legal = engine_api.legal_moves(fen)
        except Exception:  # noqa: BLE001
            legal = []
        hit = [m for m in cands if m in legal]
        if not hit and len(cands) == 1:
            # 走法在棋盘上看得见但引擎说不合法：多半是上一手识别漏了，直接以新画面为准
            hit = cands
        if hit:
            self.last_move = hit[0]
            self.logical = list(logical)
            self.turn = "b" if self.turn == "w" else "w"
            self._update_view_labels()
            self._analyze()
        else:
            self.logical = list(logical)
            self.last_move = None
            self._update_view_labels()
            self.set_status("局面变了但找不出合法走法（可能有棋子没认对）。先按当前画面分析。")
            self._analyze()

    # ------------------------------------------------------------------ 分析
    def _analyze(self) -> None:
        if not self.logical:
            return
        fen = bv.board_to_fen(self.logical, self.turn)
        self.fen_var.set(fen)
        try:
            secs = max(0.3, float(self.think_var.get()))
        except Exception:  # noqa: BLE001
            secs = 1.5
        self._gen += 1
        gen = self._gen
        # 新局面先清掉旧箭头，免得你看错一步
        self.hint_label.config(text="思考中…")
        self.score_label.config(text="")
        self.overlay.clear()

        def worker() -> None:
            try:
                res = engine_api.analyze(fen, secs)
            except Exception as e:  # noqa: BLE001
                res = {"error": str(e)}
            self._q.put((gen, res))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_results(self) -> None:
        try:
            while True:
                gen, res = self._q.get_nowait()
                if gen != self._gen:
                    continue
                self._apply_result(res)
        except queue.Empty:
            return

    def _apply_result(self, res: dict) -> None:
        if "error" in res:
            self.set_status(f"引擎出错：{res['error']}")
            return
        move = res.get("move") or ()
        if len(move) != 2:
            self.hint_label.config(text="没有可走的棋")
            return
        txt = res.get("chinese") or res.get("iccs") or f"{move[0]}→{move[1]}"
        me = "b" if (self.profile and self.profile.flipped) else "w"
        if res.get("turn") == me:
            self.hint_label.config(text=f"建议：{txt}")
        else:
            self.hint_label.config(text=f"对方可能：{txt}")
        self.score_label.config(text=f"{engine_api.score_text(res['score'], res['turn'])}"
                                     f"   ·   深度 {res['depth']}   ·   {res['seconds']:.1f}s")
        self._last_hint = res
        self._draw_hint(move)

    def _draw_hint(self, move: Tuple[int, int]) -> None:
        if self.hwnd is None or self._view is None or self._frame is None:
            return
        try:
            x, y, w, h = capture.client_rect(self.hwnd)
        except Exception:  # noqa: BLE001
            return
        self.overlay.place(x, y, w, h)
        self.overlay.show()
        view = self._view
        if self._frame.shape[1] != w or self._frame.shape[0] != h:
            view = self.profile.view(w, h)
        txt = self._last_hint.get("chinese") if self._last_hint else ""
        sub = engine_api.score_text(self._last_hint["score"], self._last_hint["turn"]) if self._last_hint else ""
        self.overlay.draw_hint(view, (0, 0), move, txt or "", sub, self.profile.flipped)

    def _follow_window(self) -> None:
        """窗口被拖动/缩放时，让提示层跟着走。"""
        if not self.hwnd:
            return
        if self._last_hint and self._last_hint.get("move"):
            self._draw_hint(tuple(self._last_hint["move"]))

    # ------------------------------------------------------------------ 杂项
    def _update_view_labels(self) -> None:
        if not self.logical:
            return
        self.board_label.config(text=board_desc(self.logical))
        self.fen_var.set(bv.board_to_fen(self.logical, self.turn))
        me = "b" if (self.profile and self.profile.flipped) else "w"
        side = "红方" if self.turn == "w" else "黑方"
        who = "（你）" if self.turn == me else "（对方）"
        self.set_status(f"轮到{side}走{who}。")

    def set_status(self, msg: str) -> None:
        self.status.config(text=msg)

    def on_debug_image(self) -> None:
        if self._frame is None or self._view is None:
            messagebox.showinfo("提示", "还没有截图，先开始提示。")
            return
        path = os.path.join(pf.DATA_DIR, "debug_now.png")
        board = self.logical if self.logical else None
        debugviz.annotate(self._frame, self._view, board, None, path)
        try:
            os.startfile(path)  # noqa: S606
        except Exception:  # noqa: BLE001
            messagebox.showinfo("已保存", path)

    def on_close(self) -> None:
        self.running = False
        try:
            self.overlay.win.destroy()
        except Exception:  # noqa: BLE001
            pass
        self.root.destroy()


def _bkey(board: List[Optional[str]]) -> str:
    return "".join(p or "." for p in board)


def _diff_moves(prev: List[Optional[str]], cur: List[Optional[str]]) -> List[Tuple[int, int]]:
    """从两帧棋盘差集里推断「上一步」。(from, to) 候选。"""
    changed = [i for i in range(90) if prev[i] != cur[i]]
    if not 2 <= len(changed) <= 4:
        return []
    starts = [i for i in changed if prev[i] is not None and cur[i] is None]
    ends = [i for i in changed if cur[i] is not None and cur[i] != prev[i]]
    out = []
    for s in starts:
        for t in ends:
            if prev[s] == cur[t]:
                out.append((s, t))
    return out


def main() -> None:
    App().root.mainloop()


if __name__ == "__main__":
    main()
