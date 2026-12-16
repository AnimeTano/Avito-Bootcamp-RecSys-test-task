"""Обучение и инференс ансамбля GBDT-ранкеров (LightGBM + CatBoost + XGBoost)
поверх расширенного пула кандидатов (включая multi-anchor и 2-hop co-visitation).

Правила против утечек:
  * все статистики айтемов и co-visitation берутся строго по снимку S = T - snapshot_lag_hours;
  * персональные взаимодействия пользователя фильтруются строго по event_time_offset_us <= anchor_t;
  * уже написанные объявления (<= T) и сам anchor исключаются до ранжирования.
"""
import os
import pickle
import time

from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import xgboost as xgb

H = 3_600_000_000
SEG = ["a_micro", "a_region"]
LOC = ["a_micro", "a_region", "a_loc"]
SEG_T = ["microcat_id", "region_id"]
LOC_T = ["microcat_id", "region_id", "location_id"]

FEATURE_COLS = [
    # Источники и ранги
    "in_pers", "in_cv", "in_cvm", "in_mcv", "in_cv2", "in_loc", "in_seg", "in_fill", "n_sources",
    "pers_rank", "cv_rank", "cvm_rank", "mcv_rank", "cv2_rank", "loc_rank", "seg_rank", "fill_rank",
    "cv_inv_rank", "cvm_inv_rank", "mcv_inv_rank", "cv2_inv_rank",
    "min_source_rank", "base_prio",
    # Персональные фичи (user -> candidate)
    "pers_score", "pers_views", "pers_favs", "has_fav",
    "pers_recency_h", "pers_recency_decay", "pers_span_h", "pers_count",
    "pers_share_of_user_seg",
    # Co-visitation от текущего anchor и 2-hop
    "cv_v", "cv_vm", "cv_score", "cv_score_msg", "cv_msg_ratio", "cv_msg_lift",
    "cv2_score_sum", "cv2_score_max", "cv2_paths",
    # Multi-anchor co-visitation (по всем недавним просмотрам пользователя в сегменте)
    "mcv_score_sum", "mcv_score_max", "mcv_msg_sum", "mcv_msg_max", "mcv_msg_n_anchors", "mcv_n_anchors",
    # Популярность и география
    "cand_pop", "anchor_pop", "pop_ratio", "cand_conv_rate",
    "same_loc",
    # Активность пользователя в сегменте до anchor_t
    "user_seg_events", "user_seg_favs", "user_fav_ratio", "user_seg_items",
]


def prepare_rich_user_events(history, cat_idx, users, T, days, max_events=300):
    """Выбирает события пользователей в окне (T - days, T] с разделением по типам действий."""
    t = history.event_time_offset_us
    m = history.user_id.isin(users) & (t <= T) & (t > T - days * 24 * H)
    ev = history.loc[m, ["user_id", "item_id", "event_type", "event_time_offset_us"]].copy()
    c = cat_idx.reindex(ev["item_id"].values)
    ev["e_micro"] = c["microcat_id"].values
    ev["e_region"] = c["region_id"].values
    ev = ev[ev["e_micro"].notna()].copy()
    ev["e_micro"] = ev["e_micro"].astype("int32")
    ev["e_region"] = ev["e_region"].astype("int32")

    codes = ev["event_type"].cat.codes.values
    cats = list(ev["event_type"].cat.categories)
    view_c = cats.index("view")
    fav_c = cats.index("favorite")
    ev["is_view"] = (codes == view_c).astype("int8")
    ev["is_fav"] = (codes == fav_c).astype("int8")
    ev = ev.drop(columns="event_type")

    ev = ev.sort_values(["user_id", "event_time_offset_us"], ascending=[True, False])
    return ev.groupby(["user_id", "e_micro", "e_region"]).head(max_events).reset_index(drop=True)


def build_ranker_context(history, catalog, cat_idx, req, T, S, p, cv_df=None, verbose=True):
    """Собирает контекст для генерации кандидатов и признаков ранкера без утечек."""
    from src.baselines import item_scores, top_per_group, prepare_user_events
    from src.covisit import build_covisit
    from src.pipeline import fill_per_group
    from src.simulate import messaged_pairs

    ctx = {}
    users = req["user_id"].unique()
    t0 = time.time()

    scores_all = item_scores(history, S, days=p["window_days"],
                             weights={"view": 1.0, "favorite": 3.0, "first_text_message": 5.0})
    scores_msg = item_scores(history, S, days=p["window_days"],
                             weights={"view": 0.0, "favorite": 0.0, "first_text_message": 1.0})

    ctx["item_pop"] = scores_all.astype("float32")
    ctx["item_msg_pop"] = scores_msg.astype("float32")
    ctx["top_seg"] = top_per_group(catalog, scores_all, SEG_T, p["popularity_top_n"])
    ctx["top_loc"] = top_per_group(catalog, scores_all, LOC_T, p["popularity_top_n"])
    ctx["fill"] = fill_per_group(catalog, SEG_T, p["fill_n"])
    if verbose:
        print(f"[{time.time() - t0:6.0f} с] популярность и справочники готовы", flush=True)

    ctx["ev"] = prepare_user_events(history, cat_idx, users, T, days=p["window_days"],
                                    max_events=p["personal_max_events"])
    ctx["rich_ev"] = prepare_rich_user_events(
        history, cat_idx, users, T, days=p["window_days"], max_events=max(300, p["personal_max_events"])
    )

    if cv_df is not None:
        ctx["cv"] = cv_df
    else:
        extra_anchors = ctx["rich_ev"].groupby(["user_id", "e_micro", "e_region"]).head(5)["item_id"].unique()
        all_anchors = np.unique(np.concatenate([req["anchor_item_id"].unique(), extra_anchors]))
        c = p["covisit"]
        ctx["cv"] = build_covisit(
            history, cat_idx, all_anchors, S=S, days=c["days"],
            max_user_events=c["max_user_events"], max_anchor_events=c["max_anchor_events"],
            pair_window_h=c["pair_window_h"], tau_h=c["tau_h"], n_chunks=c["n_chunks"],
            top_n=c["top_n"], verbose=verbose,
        )
    if verbose:
        print(f"[{time.time() - t0:6.0f} с] co-visitation готов", flush=True)

    # Предрасчитываем 2-hop таблицу только для anchor_item_id из текущих запросов (очень компактно)
    req_anchors = req["anchor_item_id"].unique()
    hop1 = ctx["cv"][ctx["cv"]["a_item_id"].isin(req_anchors) & (ctx["cv"]["rank"] < 5)][
        ["a_item_id", "item_id", "score"]
    ].rename(columns={"a_item_id": "anchor_id", "item_id": "mid_id", "score": "s1"})

    hop2 = hop1.merge(
        ctx["cv"][ctx["cv"]["rank"] < 15][["a_item_id", "item_id", "score"]],
        left_on="mid_id", right_on="a_item_id", how="inner"
    )
    hop2 = hop2[hop2["anchor_id"] != hop2["item_id"]]
    if len(hop2):
        hop2["w12"] = (hop2["s1"] * hop2["score"]).astype("float32")
        cv2 = hop2.groupby(["anchor_id", "item_id"], as_index=False).agg(
            cv2_score_sum=("w12", "sum"),
            cv2_score_max=("w12", "max"),
            cv2_paths=("mid_id", "nunique"),
        )
        cv2 = cv2.sort_values(["anchor_id", "cv2_score_sum"], ascending=[True, False])
        cv2["cv2_rank"] = cv2.groupby("anchor_id").cumcount().astype("int32")
        ctx["cv2"] = cv2[cv2["cv2_rank"] < 30].reset_index(drop=True)
    else:
        ctx["cv2"] = pd.DataFrame(columns=["anchor_id", "item_id", "cv2_score_sum", "cv2_score_max", "cv2_paths", "cv2_rank"])

    if verbose:
        print(f"[{time.time() - t0:6.0f} с] 2-hop co-visitation готов ({len(ctx['cv2']):,} пар)", flush=True)

    ctx["msgd"] = messaged_pairs(history, users, T=T)
    ctx["cat_loc"] = cat_idx["location_id"]
    return ctx


def build_chunk_features(ctx, s, md):
    """Формирует пул кандидатов и матрицу признаков для порции запросов s."""
    u = s["user_id"].unique()
    ev_u = ctx["rich_ev"]
    ev_u = ev_u[ev_u["user_id"].isin(u)]

    # 1. Персональные взаимодействия (строго <= anchor_t, != anchor_item_id)
    px = s[["req_id", "user_id", "anchor_item_id", "anchor_t", "a_micro", "a_region"]].merge(
        ev_u, left_on=["user_id", "a_micro", "a_region"], right_on=["user_id", "e_micro", "e_region"], how="inner"
    )
    px = px[(px["event_time_offset_us"] <= px["anchor_t"]) & (px["item_id"] != px["anchor_item_id"])]

    u_seg = px.groupby("req_id").agg(
        user_seg_events=("item_id", "size"),
        user_seg_favs=("is_fav", "sum"),
        user_seg_items=("item_id", "nunique"),
    )

    pers = px.groupby(["req_id", "item_id"], as_index=False).agg(
        pers_views=("is_view", "sum"),
        pers_favs=("is_fav", "sum"),
        last_t=("event_time_offset_us", "max"),
        first_t=("event_time_offset_us", "min"),
        pers_count=("item_id", "size"),
    )
    if len(pers):
        pers = pers.merge(s[["req_id", "anchor_t"]], on="req_id", how="left")
        pers["pers_score"] = (pers["pers_views"] * 1.0 + pers["pers_favs"] * 3.0).astype("float32")
        pers["pers_recency_h"] = ((pers["anchor_t"] - pers["last_t"]) / H).astype("float32")
        pers["pers_span_h"] = ((pers["last_t"] - pers["first_t"]) / H).astype("float32")
        pers = pers.sort_values(["req_id", "pers_score", "last_t"], ascending=[True, False, False])
        pers["pers_rank"] = pers.groupby("req_id").cumcount().astype("int32")
        pers = pers.drop(columns=["anchor_t", "last_t", "first_t"])
    else:
        pers = pd.DataFrame(columns=["req_id", "item_id", "pers_views", "pers_favs",
                                     "pers_count", "pers_score", "pers_recency_h",
                                     "pers_span_h", "pers_rank"])

    # 2. Co-visitation от текущего anchor_item_id + 2-hop
    anchors = s["anchor_item_id"].unique()
    cv_sub = ctx["cv"][ctx["cv"]["a_item_id"].isin(anchors)]
    cv = s[["req_id", "anchor_item_id"]].merge(
        cv_sub[["a_item_id", "item_id", "v", "vm", "score", "score_msg", "rank", "rank_msg"]],
        left_on="anchor_item_id", right_on="a_item_id", how="inner"
    ).drop(columns=["anchor_item_id", "a_item_id"])
    cv = cv.rename(columns={
        "v": "cv_v", "vm": "cv_vm", "score": "cv_score", "score_msg": "cv_score_msg",
        "rank": "cv_rank", "rank_msg": "cvm_rank"
    })

    cv2_sub = ctx["cv2"][ctx["cv2"]["anchor_id"].isin(anchors)]
    cv2 = s[["req_id", "anchor_item_id"]].merge(
        cv2_sub, left_on="anchor_item_id", right_on="anchor_id", how="inner"
    ).drop(columns=["anchor_item_id", "anchor_id"])

    # 2b. Multi-anchor co-visitation
    mcv_cols = [
        "req_id", "item_id", "mcv_score_sum", "mcv_score_max",
        "mcv_msg_sum", "mcv_msg_max", "mcv_msg_n_anchors",
        "mcv_n_anchors", "mcv_rank"
    ]
    
    if len(pers):
        recent_u_items = pers[pers["pers_rank"] < 5][["req_id", "item_id", "pers_score"]].rename(
            columns={"item_id": "hist_item_id"}
        )
        mcv_raw = recent_u_items.merge(
            ctx["cv"][["a_item_id", "item_id", "score", "score_msg", "rank", "rank_msg"]],
            left_on="hist_item_id", right_on="a_item_id", how="inner"
        )
        mcv_score_sub = mcv_raw[mcv_raw["rank"] < 30].copy()
        mcv_msg_sub = mcv_raw[(mcv_raw["rank_msg"] < 20) & (mcv_raw["score_msg"] > 0)].copy()

        if len(mcv_score_sub):
            mcv_score_sub["w_score"] = mcv_score_sub["score"] * np.log1p(mcv_score_sub["pers_score"])
            mcv = mcv_score_sub.groupby(["req_id", "item_id"], as_index=False).agg(
                mcv_score_sum=("w_score", "sum"),
                mcv_score_max=("w_score", "max"),
                mcv_n_anchors=("hist_item_id", "nunique"),
            )
            mcv = mcv.sort_values(["req_id", "mcv_score_sum"], ascending=[True, False])
            mcv["mcv_rank"] = mcv.groupby("req_id").cumcount().astype("int32")
            mcv = mcv[mcv["mcv_rank"] < 50]
        else:
            mcv = pd.DataFrame(columns=["req_id", "item_id", "mcv_score_sum", "mcv_score_max",
                                        "mcv_n_anchors", "mcv_rank"])

        if len(mcv_msg_sub):
            mcv_msg_sub["w_msg"] = mcv_msg_sub["score_msg"] * np.log1p(mcv_msg_sub["pers_score"])
            mcv_msg = mcv_msg_sub.groupby(["req_id", "item_id"], as_index=False).agg(
                mcv_msg_sum=("w_msg", "sum"),
                mcv_msg_max=("w_msg", "max"),
                mcv_msg_n_anchors=("hist_item_id", "nunique"),
            )
            mcv = mcv.merge(mcv_msg, on=["req_id", "item_id"], how="outer")
            for col in ["mcv_score_sum", "mcv_score_max", "mcv_msg_sum", "mcv_msg_max", "mcv_msg_n_anchors", "mcv_n_anchors"]:
                if col not in mcv.columns:
                    mcv[col] = np.float32(0.0)
                else:
                    mcv[col] = mcv[col].fillna(0.0).astype("float32")
            mcv["mcv_rank"] = mcv["mcv_rank"].fillna(50).astype("int32")
            mcv = mcv[mcv["mcv_rank"] < 50]
        else:
            mcv["mcv_msg_sum"] = np.float32(0.0)
            mcv["mcv_msg_max"] = np.float32(0.0)
            mcv["mcv_msg_n_anchors"] = np.float32(0.0)

        for col in mcv_cols:
            if col not in mcv.columns:
                mcv[col] = np.float32(0.0) if col != "mcv_rank" else np.int32(50)
        mcv = mcv[mcv_cols]
    else:
        mcv = pd.DataFrame(columns=mcv_cols)

    # 3. Локальный топ, сегментный топ и запасные кандидаты
    loc = s[["req_id"] + LOC].merge(ctx["top_loc"], left_on=LOC, right_on=LOC_T, how="inner")[["req_id", "item_id", "rank"]]
    loc = loc.rename(columns={"rank": "loc_rank"})

    seg = s[["req_id"] + SEG].merge(ctx["top_seg"], left_on=SEG, right_on=SEG_T, how="inner")[["req_id", "item_id", "rank"]]
    seg = seg.rename(columns={"rank": "seg_rank"})

    fill = s[["req_id"] + SEG].merge(ctx["fill"], left_on=SEG, right_on=SEG_T, how="inner")[["req_id", "item_id", "rank"]]
    fill = fill.rename(columns={"rank": "fill_rank"})

    # 4. Объединение кандидатов с сохранением базового приоритета источника + фильтрация
    tagged = pd.concat([
        pers[["req_id", "item_id"]].assign(_prio=0),
        cv[cv["cvm_rank"] < 25][["req_id", "item_id"]].assign(_prio=1),
        cv[cv["cv_rank"] < 25][["req_id", "item_id"]].assign(_prio=2),
        mcv[["req_id", "item_id"]].assign(_prio=3),
        cv2[["req_id", "item_id"]].assign(_prio=4),
        loc[["req_id", "item_id"]].assign(_prio=5),
        seg[["req_id", "item_id"]].assign(_prio=6),
        fill[["req_id", "item_id"]].assign(_prio=7),
    ], ignore_index=True)

    pool = tagged.sort_values(["req_id", "_prio"], kind="stable").drop_duplicates(["req_id", "item_id"])
    pool = pool.merge(s[["req_id", "user_id", "anchor_item_id", "a_loc"]], on="req_id", how="inner")
    pool = pool[pool["item_id"] != pool["anchor_item_id"]]

    if len(md):
        pool = pool.merge(md.assign(_m=1), on=["user_id", "item_id"], how="left")
        pool = pool[pool["_m"].isna()].drop(columns=["_m"])

    pool = pool.sort_values(["req_id", "_prio"], kind="stable")
    pool["_p_ord"] = pool.groupby("req_id").cumcount()
    pool = pool[pool["_p_ord"] < 100].drop(columns=["_p_ord"])
    pool["base_prio"] = pool["_prio"].astype("float32")
    pool = pool.drop(columns=["_prio"])

    # 5. Джойн признаков источников
    pool = pool.merge(pers, on=["req_id", "item_id"], how="left")
    pool = pool.merge(cv.drop_duplicates(["req_id", "item_id"]), on=["req_id", "item_id"], how="left")
    pool = pool.merge(mcv.drop_duplicates(["req_id", "item_id"]), on=["req_id", "item_id"], how="left")
    pool = pool.merge(cv2.drop_duplicates(["req_id", "item_id"]), on=["req_id", "item_id"], how="left")
    pool = pool.merge(loc, on=["req_id", "item_id"], how="left")
    pool = pool.merge(seg, on=["req_id", "item_id"], how="left")
    pool = pool.merge(fill, on=["req_id", "item_id"], how="left")
    pool = pool.merge(u_seg, on="req_id", how="left")

    pool["in_pers"] = pool["pers_rank"].notna().astype("int8")
    pool["in_cv"] = (pool["cv_rank"].fillna(10_000) < 10_000).astype("int8")
    pool["in_cvm"] = (pool["cvm_rank"].fillna(10_000) < 10_000).astype("int8")
    pool["in_mcv"] = pool["mcv_rank"].notna().astype("int8")
    pool["in_cv2"] = pool["cv2_rank"].notna().astype("int8")
    pool["in_loc"] = pool["loc_rank"].notna().astype("int8")
    pool["in_seg"] = pool["seg_rank"].notna().astype("int8")
    pool["in_fill"] = pool["fill_rank"].notna().astype("int8")
    pool["n_sources"] = (
        pool["in_pers"] + pool["in_cv"] + pool["in_cvm"] + pool["in_mcv"]
        + pool["in_cv2"] + pool["in_loc"] + pool["in_seg"] + pool["in_fill"]
    ).astype("int8")

    for col in ["pers_rank", "cv_rank", "cvm_rank", "mcv_rank", "cv2_rank", "loc_rank", "seg_rank", "fill_rank"]:
        pool[col] = pool[col].fillna(10_000).astype("float32")
    pool["cv_inv_rank"] = np.where(pool["cv_rank"] < 10_000, 1.0 / (1.0 + pool["cv_rank"]), 0.0).astype("float32")
    pool["cvm_inv_rank"] = np.where(pool["cvm_rank"] < 10_000, 1.0 / (1.0 + pool["cvm_rank"]), 0.0).astype("float32")
    pool["mcv_inv_rank"] = np.where(pool["mcv_rank"] < 10_000, 1.0 / (1.0 + pool["mcv_rank"]), 0.0).astype("float32")
    pool["cv2_inv_rank"] = np.where(pool["cv2_rank"] < 10_000, 1.0 / (1.0 + pool["cv2_rank"]), 0.0).astype("float32")
    pool["min_source_rank"] = pool[["pers_rank", "cv_rank", "cvm_rank", "mcv_rank", "cv2_rank", "loc_rank", "seg_rank", "fill_rank"]].min(axis=1)

    for col in ["pers_score", "pers_views", "pers_favs", "pers_count", "user_seg_events", "user_seg_favs", "user_seg_items"]:
        pool[col] = pool[col].fillna(0.0).astype("float32")
    pool["has_fav"] = (pool["pers_favs"] > 0).astype("int8")
    pool["pers_recency_h"] = pool["pers_recency_h"].fillna(999.0).astype("float32")
    pool["pers_recency_decay"] = np.where(
        pool["in_pers"] == 1, np.exp(-np.clip(pool["pers_recency_h"], 0.0, 200.0) / 12.0), 0.0
    ).astype("float32")
    pool["pers_span_h"] = pool["pers_span_h"].fillna(0.0).astype("float32")
    pool["pers_share_of_user_seg"] = (pool["pers_count"] / (pool["user_seg_events"] + 1.0)).astype("float32")
    pool["user_fav_ratio"] = (pool["user_seg_favs"] / (pool["user_seg_events"] + 1.0)).astype("float32")

    for col in ["cv_v", "cv_vm", "cv_score", "cv_score_msg", "cv2_score_sum", "cv2_score_max", "cv2_paths",
                "mcv_score_sum", "mcv_score_max", "mcv_msg_sum", "mcv_msg_max", "mcv_msg_n_anchors", "mcv_n_anchors"]:
        pool[col] = pool[col].fillna(0.0).astype("float32")
    pool["cv_msg_ratio"] = (pool["cv_vm"] / (pool["cv_v"] + 1e-5)).astype("float32")

    ipop = ctx["item_pop"]
    mpop = ctx["item_msg_pop"]
    cloc = ctx["cat_loc"]
    pool["cand_pop"] = ipop.reindex(pool["item_id"].values).fillna(0.0).values.astype("float32")
    pool["anchor_pop"] = ipop.reindex(pool["anchor_item_id"].values).fillna(0.0).values.astype("float32")
    pool["pop_ratio"] = (pool["cand_pop"] / (pool["anchor_pop"] + 1.0)).astype("float32")
    cand_msg = mpop.reindex(pool["item_id"].values).fillna(0.0).values.astype("float32")
    pool["cand_conv_rate"] = (cand_msg / (pool["cand_pop"] + 5.0)).astype("float32")
    pool["cv_msg_lift"] = (pool["cv_vm"] / (cand_msg + 0.5)).astype("float32")

    cand_loc = cloc.reindex(pool["item_id"].values).fillna(-999999).values
    pool["same_loc"] = (cand_loc == pool["a_loc"].values).astype("int8")

    return pool


def build_training_dataset(ctx, sim, pos, chunk_users=2500, neg_per_pos=25, seed=42, verbose=True):
    """Формирует датасет для GBDT-ранкеров p(first_text_message) с равномерным сэмплированием негативов."""
    rng = np.random.default_rng(seed)
    pos_req_ids = pos["req_id"].unique()
    sim_pos = sim[sim["req_id"].isin(pos_req_ids)].copy()
    pos_set = pos[["req_id", "item_id"]].drop_duplicates().assign(label=1)

    users = sim_pos["user_id"].unique()
    n_chunks = (len(users) + chunk_users - 1) // chunk_users
    parts = []
    t0 = time.time()

    for i in range(0, len(users), chunk_users):
        u = users[i:i + chunk_users]
        s = sim_pos[sim_pos["user_id"].isin(u)]
        md = ctx["msgd"][ctx["msgd"]["user_id"].isin(u)]
        df = build_chunk_features(ctx, s, md)
        df = df.merge(pos_set, on=["req_id", "item_id"], how="left")
        df["label"] = df["label"].fillna(0).astype("int8")

        has_pos = df.groupby("req_id")["label"].transform("sum") > 0
        df = df[has_pos].copy()
        if not len(df):
            continue

        pos_df = df[df["label"] == 1]
        neg_df = df[df["label"] == 0].copy()
        neg_df["_rand"] = rng.random(len(neg_df))
        neg_df = neg_df.sort_values(["req_id", "_rand"], ascending=[True, True])
        neg_df["_nrank"] = neg_df.groupby("req_id").cumcount()
        n_pos_per_req = pos_df.groupby("req_id").size().reindex(neg_df["req_id"].values).values
        neg_df = neg_df[neg_df["_nrank"] < n_pos_per_req * neg_per_pos].drop(columns=["_rand", "_nrank"])

        chunk_ds = pd.concat([pos_df, neg_df], ignore_index=True)
        keep_cols = ["req_id", "user_id", "item_id", "label"] + FEATURE_COLS
        parts.append(chunk_ds[keep_cols])
        if verbose:
            print(f"  train-сборка {i // chunk_users + 1}/{n_chunks}: строк={len(chunk_ds):,} ({time.time() - t0:.0f} с)", flush=True)

    return pd.concat(parts, ignore_index=True).reset_index(drop=True)


def train_lgb_ranker(train_df, n_folds=5, seed=42, lr=0.03, num_leaves=31, n_estimators=600):
    gkf = GroupKFold(n_splits=n_folds)
    models = []
    oof = np.zeros(len(train_df), dtype="float32")
    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": lr,
        "num_leaves": num_leaves,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 2.0,
        "reg_lambda": 10.0,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_df, train_df["label"], groups=train_df["user_id"])):
        tr, va = train_df.iloc[tr_idx], train_df.iloc[va_idx]
        model = lgb.LGBMClassifier(**params, n_estimators=n_estimators)
        model.fit(tr[FEATURE_COLS], tr["label"], eval_set=[(va[FEATURE_COLS], va["label"])],
                  callbacks=[lgb.early_stopping(40, verbose=False)])
        oof[va_idx] = model.predict_proba(va[FEATURE_COLS])[:, 1].astype("float32")
        models.append(model)
        print(f"  [LGB] Fold {fold + 1}/{n_folds}: best_iter={model.best_iteration_} | val_auc={model.best_score_['valid_0']['auc']:.5f}", flush=True)
    return models, oof


def train_cb_ranker(train_df, n_folds=5, seed=42, lr=0.04, depth=6, iterations=700):
    gkf = GroupKFold(n_splits=n_folds)
    models = []
    oof = np.zeros(len(train_df), dtype="float32")
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_df, train_df["label"], groups=train_df["user_id"])):
        tr, va = train_df.iloc[tr_idx], train_df.iloc[va_idx]
        model = CatBoostClassifier(
            iterations=iterations, learning_rate=lr, depth=depth,
            loss_function="Logloss", eval_metric="AUC", l2_leaf_reg=8.0,
            random_seed=seed + fold, thread_count=-1, verbose=False,
        )
        model.fit(tr[FEATURE_COLS], tr["label"], eval_set=(va[FEATURE_COLS], va["label"]),
                  early_stopping_rounds=40, verbose=False)
        oof[va_idx] = model.predict_proba(va[FEATURE_COLS])[:, 1].astype("float32")
        models.append(model)
        print(f"  [CB]  Fold {fold + 1}/{n_folds}: best_iter={model.get_best_iteration()} | val_auc={model.get_best_score()['validation']['AUC']:.5f}", flush=True)
    return models, oof


def train_xgb_ranker(train_df, n_folds=5, seed=42, lr=0.03, max_depth=6, n_estimators=600):
    gkf = GroupKFold(n_splits=n_folds)
    models = []
    oof = np.zeros(len(train_df), dtype="float32")
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_df, train_df["label"], groups=train_df["user_id"])):
        tr, va = train_df.iloc[tr_idx], train_df.iloc[va_idx]
        model = xgb.XGBClassifier(
            n_estimators=n_estimators, learning_rate=lr, max_depth=max_depth,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=2.0, reg_lambda=10.0,
            min_child_weight=50, eval_metric="auc", early_stopping_rounds=40,
            tree_method="hist", random_state=seed + fold, n_jobs=-1,
        )
        model.fit(tr[FEATURE_COLS], tr["label"], eval_set=[(va[FEATURE_COLS], va["label"])], verbose=False)
        oof[va_idx] = model.predict_proba(va[FEATURE_COLS])[:, 1].astype("float32")
        models.append(model)
        print(f"  [XGB] Fold {fold + 1}/{n_folds}: best_iter={model.best_iteration} | val_auc={model.best_score:.5f}", flush=True)
    return models, oof


def save_ensemble_ranker(lgb_models, cb_models, xgb_models, path, weights=(0.45, 0.35, 0.20)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({
            "lgb_models": lgb_models,
            "cb_models": cb_models,
            "xgb_models": xgb_models,
            "weights": tuple(float(w) for w in weights),
            "features": FEATURE_COLS,
        }, f)


def load_ranker(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _predict_probs(pool_df, bundle):
    X = pool_df[bundle["features"]]
    lgb_models = bundle.get("lgb_models") or bundle.get("models") or []
    cb_models = bundle.get("cb_models") or []
    xgb_models = bundle.get("xgb_models") or []
    w_lgb, w_cb, w_xgb = bundle.get("weights", (0.45, 0.35, 0.20))

    total_w = 0.0
    out = np.zeros(len(pool_df), dtype="float32")
    for models, w in [(lgb_models, w_lgb), (cb_models, w_cb), (xgb_models, w_xgb)]:
        if models and w > 0:
            p = np.zeros(len(pool_df), dtype="float32")
            for m in models:
                p += m.predict_proba(X)[:, 1].astype("float32") / len(models)
            out += w * p
            total_w += w
    return out / max(total_w, 1e-6)


def predict_with_ranker(ctx, req, ranker_bundle, k=10, chunk_users=2500, verbose=True):
    """Гибридное ранжирование с учётом избранного, свежести и вероятности ансамбля."""
    req_v = req[req["valid"]] if "valid" in req.columns else req

    users = req_v["user_id"].unique()
    n_chunks = (len(users) + chunk_users - 1) // chunk_users
    out = []
    t0 = time.time()

    for i in range(0, len(users), chunk_users):
        u = users[i:i + chunk_users]
        s = req_v[req_v["user_id"].isin(u)]
        md = ctx["msgd"][ctx["msgd"]["user_id"].isin(u)]
        pool = build_chunk_features(ctx, s, md)
        if not len(pool):
            continue

        pool["prob"] = _predict_probs(pool, ranker_bundle)

        is_pers = pool["in_pers"].values == 1
        fav_boost = np.where(pool["has_fav"].values == 1, 0.25, 0.0)
        rank_prior = 0.05 / np.log2(pool["pers_rank"].values + 2.0)
        recency_boost = 0.08 * np.where(
            is_pers,
            np.exp(-np.clip(pool["pers_recency_h"].values, 0.0, 200.0) / 8.0),
            0.0,
        )
        pers_bonus = np.where(
            is_pers,
            10.0 + rank_prior + fav_boost + recency_boost,
            0.0,
        )
        loc_bonus = np.where(pool["same_loc"].values == 1, 0.02, 0.0)
        pool["final_score"] = (pers_bonus + loc_bonus + pool["prob"].values).astype("float32")

        pool = pool.sort_values(["req_id", "final_score"], ascending=[True, False], kind="stable")
        pool["rank"] = pool.groupby("req_id").cumcount().astype("int32")
        out.append(pool.loc[pool["rank"] < k, ["req_id", "item_id", "rank"]])
        if verbose:
            print(f"  инференс {i // chunk_users + 1}/{n_chunks}: {time.time() - t0:.0f} с", flush=True)

    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["req_id", "item_id", "rank"])