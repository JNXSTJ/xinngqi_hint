# -*- coding: utf-8 -*-
"""配置/标定结果的保存与读取。"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Optional

from . import boardview as bv

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PROFILE_PATH = os.path.join(DATA_DIR, "profile.json")
TEMPLATE_PATH = os.path.join(DATA_DIR, "templates.npz")


def ensure_dir() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)


@dataclass
class Profile:
    window_title: str = ""
    view_rel: dict = field(default_factory=dict)     # 相对帧尺寸的棋盘外框
    flipped: bool = False                             # 棋盘是否上下翻转（我方执黑）
    frame_size: tuple = (0, 0)
    think_seconds: float = 1.5
    turn_mode: str = "auto"                           # auto / w / b
    empty_margin: float = 0.05
    note: str = ""

    def view(self, frame_w: int, frame_h: int) -> bv.BoardView:
        return bv.BoardView.from_rel(self.view_rel, frame_w, frame_h)

    def to_json(self) -> dict:
        d = asdict(self)
        d["frame_size"] = list(self.frame_size)
        return d


def save_profile(p: Profile) -> None:
    ensure_dir()
    with open(PROFILE_PATH, "w", encoding="utf-8") as f:
        json.dump(p.to_json(), f, ensure_ascii=False, indent=2)


def load_profile() -> Optional[Profile]:
    if not os.path.exists(PROFILE_PATH):
        return None
    try:
        with open(PROFILE_PATH, "r", encoding="utf-8") as f:
            d = json.load(f)
        d["frame_size"] = tuple(d.get("frame_size", (0, 0)))
        return Profile(**{k: v for k, v in d.items() if k in Profile.__dataclass_fields__})
    except Exception:
        return None
