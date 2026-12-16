"""Локальная валидация на имитации отсечки. Запуск из корня проекта:
    python scripts/run_validation.py [--users 60000] [--cutoff-hours -24]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.common import load_config, load_table
from src.metrics import evaluate
from src.pipeline import build_context, run_pipeline
from src.simulate import build_sim_requests, build_positives

H = 3_600_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=60_000, help="подвыборка пользователей имитации")
    ap.add_argument("--cutoff-hours", type=float, default=-24.0, help="имитируемая отсечка, часов от конца истории")
    args = ap.parse_args()

    cfg, P = load_config()
    p = cfg["pipeline"]
    catalog = load_table(P["catalog"])
    history = load_table(P["history"], categories=["event_type"])
    cat_idx = catalog.set_index("item_id")

    T = int(args.cutoff_hours * H)
    S = T - int(p["snapshot_lag_hours"] * H)
    sim = build_sim_requests(history, cat_idx, T, window_h=6, anchor_rule="max", n_users=args.users, seed=cfg["SEED"])
    pos = build_positives(history, cat_idx, sim, T, horizon_h=cfg["time"]["target_window_hours"])
    print(f"запросов: {len(sim)} | с положительными: {pos.req_id.nunique()} | положительных пар: {len(pos)}", flush=True)

    ctx = build_context(history, catalog, cat_idx, sim, T, S, p)
    k_rec = cfg["output"]["candidates_k"]
    recs = run_pipeline(ctx, sim, k=k_rec, chunk_users=p["chunk_users"])
    res = evaluate(recs, pos[["req_id", "item_id"]], len(sim), k=cfg["output"]["top_k"], recall_k=k_rec)
    print(json.dumps(res, ensure_ascii=False, indent=2))

    out_dir = os.path.join(ROOT, cfg["paths"]["outputs_dir"])
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"validation_T{int(args.cutoff_hours)}h.json"), "w", encoding="utf-8") as f:
        json.dump({"cutoff_hours": args.cutoff_hours, "users": args.users, "metrics": res}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()