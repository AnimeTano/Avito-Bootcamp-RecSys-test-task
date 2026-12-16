"""Проверка защиты от переполнения рангов в больших сегментах. Запуск: python tests/test_baselines.py"""
import os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines import top_per_group
from src.pipeline import fill_per_group


def _big_catalog(n=70_000):
    # один сегмент из 70 000 объявлений: больше, чем помещается в int16 (32 767)
    return pd.DataFrame({"item_id": np.arange(n, dtype="int32"), "microcat_id": np.zeros(n, "int32"),
                         "location_id": np.zeros(n, "int32"), "region_id": np.zeros(n, "int32")})


def test_top_per_group_big_segment():
    cat = _big_catalog()
    scores = pd.Series(np.arange(len(cat), 0, -1, dtype="float32"), index=cat.item_id.values)   # item 0 — самый популярный
    top = top_per_group(cat, scores, ["microcat_id", "region_id"], 100)
    assert len(top) == 100, f"ожидали 100 строк, получили {len(top)}"
    assert top["rank"].min() == 0 and top["rank"].max() == 99
    assert set(top.item_id[top["rank"] < 3]) == {0, 1, 2}


def test_fill_per_group_big_segment():
    fill = fill_per_group(_big_catalog(), ["microcat_id", "region_id"], 30)
    assert len(fill) == 30 and fill["rank"].min() == 0 and fill["rank"].max() == 29


if (__name__ == "__main__"):
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)