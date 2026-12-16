"""Строит answer.csv и answer_extra.csv с использованием обученного ансамбля ранкера.
Запуск из корня проекта:
    python scripts/make_answer.py
"""
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.common import load_config, load_all
from src.pipeline import prepare_requests, build_context, run_pipeline, to_answer, validate_answer
from src.ranker import build_ranker_context, load_ranker, predict_with_ranker

H = 3_600_000_000


def _cv_cache_path(cache_dir, S, p, req_extra, req_main):
    """Формирует путь кэша co-visitation с учётом среза S, параметров и якорей."""
    anchors = np.unique(
        np.concatenate([
            req_extra["anchor_item_id"].dropna().unique(),
            req_main["anchor_item_id"].dropna().unique(),
        ])
    )
    anchor_digest = hashlib.md5(np.asarray(anchors).tobytes()).hexdigest()[:12]
    cov_cfg = json.dumps(p.get("covisit", {}), sort_keys=True)
    cov_digest = hashlib.md5(f"{S}|{cov_cfg}|{anchor_digest}".encode("utf-8")).hexdigest()[:12]
    return os.path.join(cache_dir, f"cv_cache_S{S}_{cov_digest}.parquet")


def _load_or_build_cv(cache_path, history, catalog, cat_idx, req_extra, req_main, T, S, p, verbose=True):
    """Загружает закэшированный cv_df либо строит его через build_ranker_context."""
    if os.path.exists(cache_path):
        print(f"Загружаем кэш co-visitation: {cache_path}", flush=True)
        return pd.read_parquet(cache_path)

    req_all = pd.concat([req_extra, req_main], ignore_index=True).drop_duplicates(subset=["req_id"])
    tmp_ctx = build_ranker_context(history, catalog, cat_idx, req_all, T, S, p, cv_df=None, verbose=verbose)
    cv_df = tmp_ctx["cv"]
    try:
        cv_df.to_parquet(cache_path, index=False)
        print(f"Кэш co-visitation сохранён: {cache_path} ({len(cv_df):,} строк)", flush=True)
    except Exception as exc:
        print(f"Не удалось сохранить кэш co-visitation ({exc}), продолжаем без кэша", flush=True)
    return cv_df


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
    cache_dir = os.path.join(out_dir, "cache")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    if model_path is not None:
        print(f"Используем модель ранкера: {model_path}", flush=True)
        bundle = load_ranker(model_path)
        cache_path = _cv_cache_path(cache_dir, S, p, req_extra, req_main)
        cv_df = _load_or_build_cv(cache_path, history, catalog, cat_idx, req_extra, req_main, T, S, p, verbose=True)
        ctx = build_ranker_context(history, catalog, cat_idx, req_extra, T, S, p, cv_df=cv_df)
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