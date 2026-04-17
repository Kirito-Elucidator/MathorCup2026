"""Common utilities: config loader, logger, matplotlib zh font, save helpers."""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "config/config.yaml") -> dict:
    cfg_path = ROOT / path if not Path(path).is_absolute() else Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ensure_dir(p: str | Path) -> Path:
    pp = Path(p)
    if not pp.is_absolute():
        pp = ROOT / pp
    pp.mkdir(parents=True, exist_ok=True)
    return pp


def setup_logger(name: str = "mathorcup", log_file: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s | %(message)s", "%H:%M:%S")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    if log_file is not None:
        log_path = Path(log_file)
        if not log_path.is_absolute():
            log_path = ROOT / log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def setup_matplotlib_zh(font_candidates: list[str]) -> None:
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in font_candidates:
        if name in available:
            matplotlib.rcParams["font.family"] = name
            break
    matplotlib.rcParams["axes.unicode_minus"] = False


def save_json(obj: Any, path: str | Path) -> None:
    pp = Path(path)
    if not pp.is_absolute():
        pp = ROOT / pp
    pp.parent.mkdir(parents=True, exist_ok=True)
    with pp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=str)
