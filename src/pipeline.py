"""Сквозной пайплайн: запросы -> кандидаты -> выдача -> answer.csv.

Один и тот же код используется на реальной отсечке (T = 0, make_answer.py) и на имитации (T = -24 ч, run_validation.py),
поэтому цифры валидации относятся именно к тому, что отправляется.

Правила против утечек:
  * глобальные статистики (популярность, co-visitation) считаются по снимку S = T - 6 ч;
  * события пользователя берутся не позже момента anchor (anchor_t);
  * из выдачи убираются anchor и объявления, по которым пользователь уже писал продавцу (в пределах истории до T).
"""
import time

import numpy as np
import pandas as pd

from src.baselines import (item_scores, top_per_group, recs_from_top, recs_from_covis, merge_lists,
                           prepare_user_events, personal_from_events)
from src.covisit import build_covisit
from src.simulate import messaged_pairs

H = 3_600_000_000
SEG, LOC = ["a_micro", "a_region"], ["a_micro", "a_region", "a_loc"]
SEG_T, LOC_T = ["microcat_id", "region_id"], ["microcat_id", "region_id", "location_id"]

# порядок источников в итоговой выдаче (меньше индекс — выше приоритет)
BASELINE_ORDER = ["pers", "cvm", "cv", "loc", "seg", "fill"]


def prepare_requests(requests, cat_idx):
    """Приводит реальные запросы к формату пайплайна (как у имитации).

    Запрос без anchor в каталоге помечается valid=False и получит пустую выдачу."""
    req = requests.reset_index(drop=True).copy()
    req["req_id"] = np.arange(len(req), dtype="int64")
    req = req.rename(columns={"anchor_view_offset_us": "anchor_t"})
    a = cat_idx.reindex(req["anchor_item_id"].values)
    req["valid"] = a["microcat_id"].notna().values
    req["a_micro"] = a["microcat_id"].fillna(-1).values.astype("int32")
    req["a_region"] = a["region_id"].fillna(-1).values.astype("int32")
    req["a_loc"] = a["location_id"].fillna(-1).values.astype("int32")
    return req


def fill_per_group(catalog, keys, n):
    """Запасные кандидаты: первые n объявлений каталога в группе (детерминированно, в порядке каталога)."""
    df = catalog[["item_id"] + keys]
    df = df.assign(rank=df.groupby(keys).cumcount().astype("int32"))
    return df[df["rank"] < n].reset_index(drop=True)


def build_context(history, catalog, cat_idx, req, T, S, p, verbose=True):
    """Считает общие для всех запросов таблицы: популярность, co-visitation, события пользователей, «уже писал»."""
    ctx = {}
    users = req["user_id"].unique()
    t0 = time.time()

    def tick(msg):
        if verbose:
            print(f"[{time.time() - t0:6.0f} с] {msg}", flush=True)

    scores = item_scores(history, S, days=p["window_days"])
    ctx["top_seg"] = top_per_group(catalog, scores, SEG_T, p["popularity_top_n"])
    ctx["top_loc"] = top_per_group(catalog, scores, LOC_T, p["popularity_top_n"])
    ctx["fill"] = fill_per_group(catalog, SEG_T, p["fill_n"])
    tick("популярность и запасные кандидаты готовы")

    c = p["covisit"]
    ctx["cv"] = build_covisit(history, cat_idx, req["anchor_item_id"].unique(), S=S, days=c["days"],
                              max_user_events=c["max_user_events"], max_anchor_events=c["max_anchor_events"],
                              pair_window_h=c["pair_window_h"], tau_h=c["tau_h"], n_chunks=c["n_chunks"],
                              top_n=c["top_n"], verbose=verbose)
    tick("co-visitation готов")

    ctx["ev"] = prepare_user_events(history, cat_idx, users, T, days=p["window_days"], max_events=p["personal_max_events"])
    ctx["msgd"] = messaged_pairs(history, users, T=T)
    tick(f"события пользователей ({len(ctx['ev']):,}) и пары «уже писал» ({len(ctx['msgd']):,}) готовы")
    return ctx


def candidate_lists(ctx, s):
    """Списки кандидатов всех источников для порции запросов s (у каждого списка: req_id, item_id, rank, prio)."""
    u = s["user_id"].unique()
    ev = ctx["ev"]
    return {
        "pers": personal_from_events(ev[ev["user_id"].isin(u)], s, 0),
        "cv": recs_from_covis(s, ctx["cv"], "rank", 0),
        "cvm": recs_from_covis(s, ctx["cv"], "rank_msg", 0),
        "loc": recs_from_top(s, ctx["top_loc"], LOC, LOC_T, 0),
        "seg": recs_from_top(s, ctx["top_seg"], SEG, SEG_T, 0),
        "fill": recs_from_top(s, ctx["fill"], SEG, SEG_T, 0),
    }


def rank_priority(L, s, md, k, order=BASELINE_ORDER):
    """Выдача по приоритету источников: сначала список с меньшим индексом в order, внутри — по рангу."""
    lists = [L[name].assign(prio=i) for i, name in enumerate(order)]
    return merge_lists(lists, s, md, k)


def run_pipeline(ctx, req, k, chunk_users=2500, order=BASELINE_ORDER, verbose=True):
    """Выдача top-k для запросов req (только valid). Возвращает DataFrame[req_id, item_id, rank]."""
    req = req[req["valid"]] if "valid" in req.columns else req
    users = req["user_id"].unique()
    n_chunks = (len(users) + chunk_users - 1) // chunk_users
    out = []
    t0 = time.time()
    for i in range(0, len(users), chunk_users):
        u = users[i:i + chunk_users]
        s = req[req["user_id"].isin(u)]
        md = ctx["msgd"][ctx["msgd"]["user_id"].isin(u)]
        out.append(rank_priority(candidate_lists(ctx, s), s, md, k, order))
        if verbose:
            print(f"  порция {i // chunk_users + 1}/{n_chunks}: {time.time() - t0:.0f} с", flush=True)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["req_id", "item_id", "rank"])


def to_answer(recs, req_all):
    """DataFrame[request_id, item_ids]: все запросы, item_ids через пробел по убыванию релевантности (пусто, если нет выдачи)."""
    r = recs.sort_values(["req_id", "rank"], kind="stable")
    g = r.groupby("req_id")["item_id"].agg(lambda x: " ".join(map(str, x.tolist()))).rename("item_ids")
    ans = req_all[["req_id", "request_id"]].merge(g, on="req_id", how="left")
    ans["item_ids"] = ans["item_ids"].fillna("")
    return ans[["request_id", "item_ids"]]


def validate_answer(ans, req_all, cat_idx, msgd, k=10):
    """Проверяет формат и ограничения задачи. Бросает ValueError при нарушении, иначе возвращает статистику."""
    errs = []
    if list(ans["request_id"]) != list(req_all["request_id"]):
        errs.append("набор или порядок request_id не совпадает с requests.parquet")
    if ans["request_id"].duplicated().any():
        errs.append("повторяются request_id")

    long = ans.assign(item=ans["item_ids"].str.split()).explode("item")
    long = long[long["item"].notna()].copy()
    long["item"] = long["item"].astype("int64")
    if (long.groupby("request_id").size() > k).any():
        errs.append(f"у некоторых запросов больше {k} объявлений")
    if long.duplicated(["request_id", "item"]).any():
        errs.append("в выдаче есть повторяющиеся объявления")

    m = long.merge(req_all[["request_id", "user_id", "anchor_item_id"]], on="request_id")
    c = cat_idx.reindex(m["item"].values)
    a = cat_idx.reindex(m["anchor_item_id"].values)
    in_cat = c["microcat_id"].notna().values
    if (~in_cat).any():
        errs.append(f"объявлений вне каталога: {int((~in_cat).sum())}")
    seg_bad = in_cat & ((c["microcat_id"].values != a["microcat_id"].values) | (c["region_id"].values != a["region_id"].values))
    if seg_bad.any():
        errs.append(f"объявлений из другого сегмента: {int(seg_bad.sum())}")
    if (m["item"] == m["anchor_item_id"]).any():
        errs.append("anchor попал в выдачу")
    wrote = m.merge(msgd.assign(_m=1), left_on=["user_id", "item"], right_on=["user_id", "item_id"], how="left")["_m"].notna().sum()
    if wrote:
        errs.append(f"объявлений, по которым пользователь уже писал: {int(wrote)}")
    if errs:
        raise ValueError("answer.csv не прошёл проверку: " + "; ".join(errs))

    sizes = ans["item_ids"].str.split().str.len().fillna(0)
    return {"запросов": len(ans), "в среднем объявлений": float(sizes.mean()),
            "пустых выдач": int((sizes == 0).sum()), "выдач короче k": int((sizes < k).sum())}