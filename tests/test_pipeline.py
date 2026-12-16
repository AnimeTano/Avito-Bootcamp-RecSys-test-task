"""Сквозная проверка пайплайна на маленьких синтетических данных. Запуск: python tests/test_pipeline.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import evaluate
from src.pipeline import prepare_requests, build_context, run_pipeline, to_answer, validate_answer
from src.simulate import build_sim_requests, build_positives

H = 3_600_000_000


def make_data(seed=0, n_items=3000, n_users=800, n_events=120_000):
    rng = np.random.default_rng(seed)
    ids = (np.arange(n_items) * 7919 % 100003 - 50000).astype("int32")
    region = rng.integers(0, 3, n_items).astype("int32")
    catalog = pd.DataFrame({"item_id": ids, "microcat_id": rng.integers(0, 3, n_items).astype("int32"),
                            "location_id": rng.integers(0, 15, n_items).astype("int32"), "region_id": region})
    hi = rng.integers(0, n_items, n_events)
    history = pd.DataFrame({
        "user_id": rng.integers(0, n_users, n_events).astype("int32"), "item_id": ids[hi],
        "event_type": pd.Categorical(rng.choice(["view", "favorite", "first_text_message"], n_events, p=[.88, .07, .05]),
                                     categories=["view", "favorite", "first_text_message"]),
        "event_time_offset_us": -(rng.random(n_events) * 28 * 24 * H).astype("int64")})
    v = history[(history.event_type == "view") & (history.event_time_offset_us > -6 * H)]
    v = v.groupby(["user_id", "item_id"]).event_time_offset_us.max().reset_index().iloc[:500]
    requests = pd.DataFrame({"request_id": [f"r_{u}_{i}" for u, i in zip(v.user_id, v.item_id)],
                             "user_id": v.user_id.values, "anchor_item_id": v.item_id.values,
                             "anchor_view_offset_us": v.event_time_offset_us.values})
    return catalog, history, requests


P_TEST = {"window_days": 7, "popularity_top_n": 50, "fill_n": 20, "personal_max_events": 100, "chunk_users": 200,
          "covisit": {"days": 7, "max_user_events": 100, "max_anchor_events": 20, "pair_window_h": 24, "tau_h": 6.0,
                      "n_chunks": 4, "top_n": 50}}


def test_real_cutoff_answer_is_valid_and_deterministic():
    catalog, history, requests = make_data()
    cat_idx = catalog.set_index("item_id")
    answers = []
    for _ in range(2):
        req = prepare_requests(requests, cat_idx)
        ctx = build_context(history, catalog, cat_idx, req, 0, -6 * H, P_TEST, verbose=False)
        recs = run_pipeline(ctx, req, k=10, chunk_users=200, verbose=False)
        ans = to_answer(recs, req)
        stats = validate_answer(ans, req, cat_idx, ctx["msgd"], k=10)
        answers.append(ans)
    assert answers[0].equals(answers[1]), "два запуска дали разный результат"
    assert stats["запросов"] == len(requests) and stats["в среднем объявлений"] > 5


def test_simulation_metrics_are_sane():
    catalog, history, requests = make_data(seed=1)
    cat_idx = catalog.set_index("item_id")
    T = -24 * H
    sim = build_sim_requests(history, cat_idx, T, n_users=300, seed=1)
    pos = build_positives(history, cat_idx, sim, T)
    ctx = build_context(history, catalog, cat_idx, sim, T, T - 6 * H, P_TEST, verbose=False)
    recs = run_pipeline(ctx, sim, k=100, chunk_users=100, verbose=False)
    m = evaluate(recs, pos[["req_id", "item_id"]], len(sim), k=10, recall_k=100)
    assert 0.0 <= m["ndcg@10_pos"] <= 1.0 and 0.0 <= m["recall@100_pos"] <= 1.0


def test_validator_catches_violations():
    catalog, history, requests = make_data(seed=2)
    cat_idx = catalog.set_index("item_id")
    req = prepare_requests(requests, cat_idx)
    ctx = build_context(history, catalog, cat_idx, req, 0, -6 * H, P_TEST, verbose=False)
    ans = to_answer(run_pipeline(ctx, req, k=10, chunk_users=200, verbose=False), req)
    bad = ans.copy()
    first = bad.index[bad.item_ids != ""][0]
    anchor = requests.loc[first, "anchor_item_id"]
    bad.loc[first, "item_ids"] = f"{anchor} " + bad.loc[first, "item_ids"]
    try:
        validate_answer(bad, req, cat_idx, ctx["msgd"], k=10)
    except ValueError:
        return
    raise RuntimeError("валидатор не заметил anchor в выдаче")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)