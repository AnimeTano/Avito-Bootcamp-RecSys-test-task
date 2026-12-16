"""Обучение ансамбля LightGBM + CatBoost + XGBoost на T=-48h и T=-72h и валидация на T=-24h.
Запуск из корня проекта:
    python scripts/train_ranker.py
"""
import argparse
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.common import load_config, load_table
from src.metrics import evaluate, request_scores, user_aggregates, bootstrap_summary
from src.pipeline import candidate_lists, rank_priority, BASELINE_ORDER
from src.ranker import (
    FEATURE_COLS, build_ranker_context, build_training_dataset,
    train_lgb_ranker, train_cb_ranker, train_xgb_ranker,
    save_ensemble_ranker, predict_with_ranker
)
from src.simulate import build_sim_requests, build_positives

H = 3_600_000_000


def fmt(t, digits=4):
    return f"{t[0]:.{digits}f} [{t[1]:.{digits}f}; {t[2]:.{digits}f}]"


def collect_cutoff_train(history, catalog, cat_idx, cutoff_h, n_users, neg_per_pos, p, horizon_h, seed):
    T = int(cutoff_h * H)
    S = T - int(p["snapshot_lag_hours"] * H)
    sim = build_sim_requests(history, cat_idx, T, window_h=6, anchor_rule="max", n_users=n_users, seed=seed)
    pos = build_positives(history, cat_idx, sim, T, horizon_h=horizon_h)[["req_id", "item_id"]]
    print(f"[TRAIN T={cutoff_h}h] запросов: {len(sim)} | с позитивами: {pos.req_id.nunique()}", flush=True)
    ctx = build_ranker_context(history, catalog, cat_idx, sim, T, S, p)
    df = build_training_dataset(ctx, sim, pos, chunk_users=p["chunk_users"], neg_per_pos=neg_per_pos, seed=seed)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-cutoff-h", type=float, default=-24.0)
    ap.add_argument("--train-users", type=int, default=100_000)
    ap.add_argument("--val-users", type=int, default=60_000)
    ap.add_argument("--neg-per-pos", type=int, default=25)
    ap.add_argument("--model-out", type=str, default="models/ensemble_ranker.pkl")
    args = ap.parse_args()

    cfg, P = load_config()
    p = cfg["pipeline"]
    catalog = load_table(P["catalog"])
    history = load_table(P["history"], categories=["event_type"])
    cat_idx = catalog.set_index("item_id")

    df_48 = collect_cutoff_train(history, catalog, cat_idx, -48.0, args.train_users, args.neg_per_pos, p,
                                 cfg["time"]["target_window_hours"], cfg["SEED"])
    df_72 = collect_cutoff_train(history, catalog, cat_idx, -72.0, args.train_users, args.neg_per_pos, p,
                                 cfg["time"]["target_window_hours"], cfg["SEED"] + 1)
    train_df = pd.concat([df_48, df_72], ignore_index=True)
    print(f"Итого обучающих строк (2 отсечки): {len(train_df):,} | позитивов: {train_df['label'].sum():,}", flush=True)

    print("\nОбучение LightGBM...", flush=True)
    lgb_models, _ = train_lgb_ranker(train_df, n_folds=5, seed=cfg["SEED"])

    print("\nОбучение CatBoost...", flush=True)
    cb_models, _ = train_cb_ranker(train_df, n_folds=5, seed=cfg["SEED"])

    print("\nОбучение XGBoost...", flush=True)
    xgb_models, _ = train_xgb_ranker(train_df, n_folds=5, seed=cfg["SEED"])

    weights = (0.45, 0.35, 0.20)
    save_ensemble_ranker(lgb_models, cb_models, xgb_models, os.path.join(ROOT, args.model_out), weights=weights)
    print(f"\nТройной ансамбль сохранён в {args.model_out}", flush=True)

    T_va = int(args.val_cutoff_h * H)
    S_va = T_va - int(p["snapshot_lag_hours"] * H)
    sim_va = build_sim_requests(history, cat_idx, T_va, window_h=6, anchor_rule="max",
                                n_users=args.val_users, seed=cfg["SEED"])
    pos_va = build_positives(history, cat_idx, sim_va, T_va, horizon_h=cfg["time"]["target_window_hours"])[["req_id", "item_id"]]
    print(f"\n[VAL T={args.val_cutoff_h}h] запросов: {len(sim_va)} | с позитивами: {pos_va.req_id.nunique()}", flush=True)

    cache_cv = os.path.join(ROOT, cfg["paths"]["interim_dir"], "covisit_T-24h.parquet")
    cv_va = pd.read_parquet(cache_cv) if (args.val_cutoff_h == -24.0 and os.path.exists(cache_cv)) else None
    ctx_va = build_ranker_context(history, catalog, cat_idx, sim_va, T_va, S_va, p, cv_df=cv_va)

    bundle_ens = {"lgb_models": lgb_models, "cb_models": cb_models, "xgb_models": xgb_models,
                  "weights": weights, "features": FEATURE_COLS}
    recs_ens = predict_with_ranker(ctx_va, sim_va, bundle_ens, k=cfg["output"]["candidates_k"], chunk_users=p["chunk_users"])
    m_ens = evaluate(recs_ens, pos_va, len(sim_va), k=10, recall_k=100)
    print("\nМетрики Triple Ensemble (LGB + CB + XGB) на валидации:")
    print(m_ens)

    base_parts = []
    users_va = sim_va["user_id"].unique()
    cu = p["chunk_users"]
    for i in range(0, len(users_va), cu):
        u = users_va[i:i + cu]
        s = sim_va[sim_va["user_id"].isin(u)]
        md = ctx_va["msgd"][ctx_va["msgd"]["user_id"].isin(u)]
        pos_c = pos_va[pos_va["req_id"].isin(s["req_id"])]
        recs_b = rank_priority(candidate_lists(ctx_va, s), s, md, 100, BASELINE_ORDER)
        base_parts.append(user_aggregates(request_scores(recs_b, pos_c, k=10, recall_k=100), s[["req_id", "user_id"]]))

    agg_base = pd.concat(base_parts)
    agg_ens = user_aggregates(request_scores(recs_ens, pos_va, k=10, recall_k=100), sim_va[["req_id", "user_id"]])
    summary, diffs = bootstrap_summary({"BASE": agg_base, "Triple_Ensemble": agg_ens}, base="BASE", n_boot=300, seed=cfg["SEED"])

    print("\nСравнение (95% CI):")
    for name, sm in summary.items():
        print(f"  {name:16s} | NDCG@10_pos: {fmt(sm['ndcg_pos'])} | Recall@100_pos: {fmt(sm['recall_pos'])} | NDCG@10_all: {fmt(sm['ndcg_all'], 5)}")
    d = diffs["Triple_Ensemble"]
    print(f"  Прирост Ensemble - BASE: NDCG@10_pos = {fmt(d['ndcg_pos'])} | Recall@100_pos = {fmt(d['recall_pos'])}")


if __name__ == "__main__":
    main()