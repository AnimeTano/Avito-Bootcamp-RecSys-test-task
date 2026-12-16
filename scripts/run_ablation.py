"""Сравнение источников кандидатов и порядков выдачи на имитации отсечки, с доверительными интервалами.
Запуск из корня проекта:  python scripts/run_ablation.py [--users 60000] [--cutoff-hours -24]

Для каждой стратегии считаются NDCG@10 и Recall@100 по запросам с релевантными (_pos), 95%-й интервал —
кластерный bootstrap по пользователям; разности с базовой стратегией считаются парным bootstrap.
Строка «потолок» — Recall объединения ВСЕХ кандидатов (глубина 3000): выше этого числа никакой ранкер подняться не может.
"""
import argparse
import os
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.common import load_config, load_table
from src.metrics import request_scores, user_aggregates, bootstrap_summary
from src.pipeline import build_context, candidate_lists, rank_priority, BASELINE_ORDER
from src.simulate import build_sim_requests, build_positives

H = 3_600_000_000
BASE = "ТЕКУЩАЯ: персональные → covis(сообщ.) → covis → популярность → запас"

# имя -> (порядок источников, глубина выдачи, K для Recall)
STRATEGIES = {
    "популярность: сегмент": (["seg"], 100, 100),
    "популярность: сегмент×локация → сегмент": (["loc", "seg"], 100, 100),
    "персональные": (["pers"], 100, 100),
    "covis (score)": (["cv"], 100, 100),
    "covis (сообщения)": (["cvm"], 100, 100),
    "персональные → сегмент×локация → сегмент": (["pers", "loc", "seg"], 100, 100),
    "персональные → covis(сообщ.) → covis": (["pers", "cvm", "cv"], 100, 100),
    "персональные → covis → covis(сообщ.) → популярность → запас": (["pers", "cv", "cvm", "loc", "seg", "fill"], 100, 100),
    BASE: (BASELINE_ORDER, 100, 100),
    "ПОТОЛОК: объединение всех кандидатов (глубина 3000)": (BASELINE_ORDER, 3000, 3000),
}


def fmt(t, digits=4):
    return f"{t[0]:.{digits}f} [{t[1]:.{digits}f}; {t[2]:.{digits}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=60_000)
    ap.add_argument("--cutoff-hours", type=float, default=-24.0)
    ap.add_argument("--boot", type=int, default=300)
    args = ap.parse_args()

    cfg, P = load_config()
    p = cfg["pipeline"]
    catalog = load_table(P["catalog"])
    history = load_table(P["history"], categories=["event_type"])
    cat_idx = catalog.set_index("item_id")

    T = int(args.cutoff_hours * H)
    S = T - int(p["snapshot_lag_hours"] * H)
    sim = build_sim_requests(history, cat_idx, T, window_h=6, anchor_rule="max", n_users=args.users, seed=cfg["SEED"])
    pos = build_positives(history, cat_idx, sim, T, horizon_h=cfg["time"]["target_window_hours"])[["req_id", "item_id"]]
    print(f"запросов: {len(sim)} | с положительными: {pos.req_id.nunique()} | положительных пар: {len(pos)}", flush=True)

    ctx = build_context(history, catalog, cat_idx, sim, T, S, p)

    acc = {name: [] for name in STRATEGIES}
    pool_sizes, n_seen = [], 0
    users = sim["user_id"].unique()
    cu = p["chunk_users"]
    t0 = time.time()
    for i in range(0, len(users), cu):
        u = users[i:i + cu]
        s = sim[sim["user_id"].isin(u)]
        md = ctx["msgd"][ctx["msgd"]["user_id"].isin(u)]
        pos_c = pos[pos["req_id"].isin(s["req_id"])]
        req_users = s[["req_id", "user_id"]]
        L = candidate_lists(ctx, s)
        for name, (order, depth, rk) in STRATEGIES.items():
            recs = rank_priority(L, s, md, depth, order)
            acc[name].append(user_aggregates(request_scores(recs, pos_c, k=10, recall_k=rk), req_users))
            if name.startswith("ПОТОЛОК"):
                pool_sizes.append(len(recs))
        n_seen += len(s)
        print(f"  порция {i // cu + 1}/{(len(users) + cu - 1) // cu}: {time.time() - t0:.0f} с", flush=True)

    aggs = {name: pd.concat(parts) for name, parts in acc.items()}
    summary, diffs = bootstrap_summary(aggs, base=BASE, n_boot=args.boot, seed=cfg["SEED"])

    rows = []
    for name in STRATEGIES:
        sm = summary[name]
        rows.append({"стратегия": name, "NDCG@10 (по запросам с положительными)": fmt(sm["ndcg_pos"]),
                     "Recall@K (по запросам с положительными)": fmt(sm["recall_pos"]),
                     "NDCG@10 (все запросы)": fmt(sm["ndcg_all"], 5)})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print("\n" + table.to_string(index=False))
    print(f"\nсреднее число кандидатов в объединённом пуле на запрос: {sum(pool_sizes) / max(n_seen, 1):.0f}")

    print(f"\nРазность с «{BASE}» (парный bootstrap, 95% интервал):")
    for name, d in diffs.items():
        if name.startswith("ПОТОЛОК"):
            continue
        dn, dr = d["ndcg_pos"], d["recall_pos"]
        sig_n = "значимо" if dn[1] > 0 or dn[2] < 0 else "в пределах шума"
        sig_r = "значимо" if dr[1] > 0 or dr[2] < 0 else "в пределах шума"
        print(f"  {name}\n     NDCG@10: {fmt(dn)} ({sig_n}) | Recall@100: {fmt(dr)} ({sig_r})")

    out_dir = os.path.join(ROOT, cfg["paths"]["outputs_dir"])
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(os.path.join(out_dir, f"ablation_T{int(args.cutoff_hours)}h.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()