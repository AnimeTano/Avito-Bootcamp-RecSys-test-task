"""Проверка метрик на примерах, посчитанных вручную. Запуск: python tests/test_metrics.py (или pytest)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import evaluate


def _recs(req, items):
    return pd.DataFrame({"req_id": req, "item_id": items, "rank": range(len(items))})


def test_single_relevant_first():
    m = evaluate(_recs(1, [10, 11, 12]), pd.DataFrame({"req_id": [1], "item_id": [10]}), 1, k=3, recall_k=3)
    assert abs(m["ndcg@3_pos"] - 1.0) < 1e-12 and abs(m["recall@3_pos"] - 1.0) < 1e-12


def test_single_relevant_second():
    m = evaluate(_recs(1, [10, 11, 12]), pd.DataFrame({"req_id": [1], "item_id": [11]}), 1, k=3, recall_k=3)
    assert abs(m["ndcg@3_pos"] - 1 / np.log2(3)) < 1e-12


def test_two_relevant():
    pos = pd.DataFrame({"req_id": [1, 1], "item_id": [10, 12]})
    m = evaluate(_recs(1, [10, 11, 12]), pos, 1, k=3, recall_k=3)
    dcg = 1 + 1 / np.log2(4)
    idcg = 1 + 1 / np.log2(3)
    assert abs(m["ndcg@3_pos"] - dcg / idcg) < 1e-12
    assert abs(m["recall@3_pos"] - 1.0) < 1e-12


def test_cutoff_k_and_recall():
    pos = pd.DataFrame({"req_id": [1, 1], "item_id": [10, 12]})
    m = evaluate(_recs(1, [10, 11, 12]), pos, 1, k=2, recall_k=2)
    assert abs(m["ndcg@2_pos"] - 1 / (1 + 1 / np.log2(3))) < 1e-12   # idcg по min(k, |R|) = 2
    assert abs(m["recall@2_pos"] - 0.5) < 1e-12


def test_request_without_recs_and_all_averaging():
    pos = pd.DataFrame({"req_id": [1, 2], "item_id": [10, 99]})
    m = evaluate(_recs(1, [10, 11]), pos, 4, k=2, recall_k=2)        # у запроса 2 нет рекомендаций, всего 4 запроса
    assert abs(m["ndcg@2_pos"] - 0.5) < 1e-12                         # (1 + 0) / 2
    assert abs(m["ndcg@2_all"] - 0.25) < 1e-12                        # 1 / 4
    assert m["n_requests_with_pos"] == 2


def test_duplicates_rejected():
    recs = pd.DataFrame({"req_id": [1, 1], "item_id": [10, 10], "rank": [0, 1]})
    try:
        evaluate(recs, pd.DataFrame({"req_id": [1], "item_id": [10]}), 1)
    except AssertionError:
        return
    raise RuntimeError("дубликаты должны отклоняться")




def test_request_scores_match_evaluate():
    from src.metrics import request_scores
    rng = np.random.default_rng(0)
    recs = pd.DataFrame({"req_id": np.repeat(np.arange(50), 20), "item_id": np.tile(np.arange(20), 50),
                         "rank": np.tile(np.arange(20), 50)})
    pos = pd.DataFrame({"req_id": rng.integers(0, 60, 120), "item_id": rng.integers(0, 40, 120)}).drop_duplicates()
    m = evaluate(recs, pos, 60, k=10, recall_k=20)
    sc = request_scores(recs, pos, k=10, recall_k=20)
    assert abs(sc["ndcg"].mean() - m["ndcg@10_pos"]) < 1e-12 and abs(sc["recall"].mean() - m["recall@20_pos"]) < 1e-12


def test_bootstrap_paired_difference():
    from src.metrics import bootstrap_summary
    rng = np.random.default_rng(1)
    n = 400
    a = pd.DataFrame({"n_req": 3.0, "n_posreq": 1.0, "ndcg": rng.random(n) * 0.5, "recall": rng.random(n) * 0.5},
                     index=pd.Index(np.arange(n), name="user_id"))
    b = a.copy()
    c = a.assign(ndcg=a["ndcg"] + 0.2)                                   # заведомо лучше
    summary, diffs = bootstrap_summary({"base": a, "same": b, "better": c}, base="base", n_boot=200)
    assert abs(summary["base"]["ndcg_pos"][0] - a["ndcg"].sum() / a["n_posreq"].sum()) < 1e-12
    lo, hi = diffs["same"]["ndcg_pos"][1:]
    assert lo <= 0.0 <= hi and diffs["same"]["ndcg_pos"][0] == 0.0
    assert diffs["better"]["ndcg_pos"][1] > 0.15                          # интервал разности не содержит нуля


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)