"""Строит answer.csv и answer_extra.csv с использованием обученного ансамбля ранкера.
Запуск из корня проекта:
    python scripts/make_answer.py
"""
import hashlib
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.common import load_config, load_all
from src.pipeline import prepare_requests, build_context, run_pipeline, to_answer, validate_answer
from src.ranker import build_ranker_context, load_ranker, predict_with_ranker

H = 3_600_000_000


def main():
    cfg, P = load_config()
    random.seed(cfg["SEED"])
    np.random.seed(cfg["SEED"])
    p = cfg["pipeline"]
    t_start = time.time()

    catalog, history, requests, requests_extra = load_all(P)
    cat_idx = catalog.set_index("item_id")
    print(
        f"данные загружены: {time.time() - t_start:.0f} с | requests: {len(requests)} | requests_extra: {len(requests_extra)}",
        flush=True,
    )

    T = int(p["cutoff_hours"] * H)
    S = T - int(p["snapshot_lag_hours"] * H)

    req_main = prepare_requests(requests, cat_idx)
    req_extra = prepare_requests(requests_extra, cat_idx)

    ensemble_path = os.path.join(ROOT, "models", "ensemble_ranker.pkl")
    lgb_path = os.path.join(ROOT, "models", "lgb_ranker.pkl")
    model_path = ensemble_path if os.path.exists(ensemble_path) else (lgb_path if os.path.exists(lgb_path) else None)

    out_dir = os.path.join(ROOT, cfg["paths"]["outputs_dir"])
    os.makedirs(out_dir, exist_ok=True)

    if model_path is not None:
        print(f"Используем модель ранкера: {model_path}", flush=True)
        bundle = load_ranker(model_path)
        ctx = build_ranker_context(history, catalog, cat_idx, req_extra, T, S, p)
        recs_extra = predict_with_ranker(ctx, req_extra, bundle, k=cfg["output"]["top_k"], chunk_users=p["chunk_users"])
    else:
        print("Модель не найдена, используем бейзлайн-пайплайн", flush=True)
        ctx = build_context(history, catalog, cat_idx, req_extra, T, S, p)
        recs_extra = run_pipeline(ctx, req_extra, k=cfg["output"]["top_k"], chunk_users=p["chunk_users"])

    ans_extra = to_answer(recs_extra, req_extra)
    stats_extra = validate_answer(ans_extra, req_extra, cat_idx, ctx["msgd"], k=cfg["output"]["top_k"])
    print("Проверка answer_extra.csv пройдена:", stats_extra)

    ans_main = req_main[["request_id"]].merge(ans_extra, on="request_id", how="left")
    ans_main["item_ids"] = ans_main["item_ids"].fillna("")
    stats_main = validate_answer(ans_main, req_main, cat_idx, ctx["msgd"], k=cfg["output"]["top_k"])
    print("Проверка answer.csv пройдена:", stats_main)

    for fname, df_out in [("answer.csv", ans_main), ("answer_extra.csv", ans_extra)]:
        fpath = os.path.join(out_dir, fname)
        df_out.to_csv(fpath, index=False, encoding="utf-8")
        size_mb = os.path.getsize(fpath) / (1024 * 1024)
        digest = hashlib.md5(open(fpath, "rb").read()).hexdigest()
        print(f"сохранено: {fpath} | {size_mb:.2f} МБ | md5 = {digest}")

    print(f"готово за {time.time() - t_start:.0f} с")


if __name__ == "__main__":
    main()