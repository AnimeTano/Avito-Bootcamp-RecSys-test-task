"""
Имитация теста на собственной отсечке T (смещение в микросекундах, обычно -24 ч).

Все признаки и источники кандидатов должны использовать только события до T (и до anchor_t для данных пользователя);
цель — первые сообщения в окне (T, T + horizon].
"""

import numpy as np
import pandas as pd

H = 3_600_000_000  # микросекунд в часе


def build_sim_requests(history, cat_idx, T, window_h=6, anchor_rule="max", n_users=None, seed=42):
    """
    Запросы: пары (пользователь, просмотренное объявление) в окне window_h часов до отсечки T
    """
    t = history.event_time_offset_us
    win = (t > T - window_h * H) & (t <= T) & (history.event_type == "view")
    sv = history.loc[win, ["user_id", "item_id", "event_time_offset_us"]]
    agg = sv.groupby(["user_id", "item_id"]).event_time_offset_us.agg(["min", "max"]).reset_index()
    sim = agg.rename(columns={"item_id": "anchor_item_id", anchor_rule: "anchor_t"})[["user_id", "anchor_item_id", "anchor_t"]]

    if (n_users is not None):
        users = sim.user_id.unique()
        rng = np.random.default_rng(seed)
        keep = rng.choice(users, size=min(n_users, len(users)), replace=False)
        sim = sim[sim.user_id.isin(keep)]

    a = cat_idx.reindex(sim.anchor_item_id.values)
    sim = sim.assign(a_micro=a.microcat_id.values, a_region=a.region_id.values, a_loc=a.location_id.values)
    sim = sim[sim.a_micro.notna()].reset_index(drop=True)
    for c in ("a_micro", "a_region", "a_loc"):
        sim[c] = sim[c].astype("int32")
    sim.insert(0, "req_id", np.arange(len(sim), dtype="int64"))

    return sim


def messaged_pairs(history, users, T=None):
    """
    Пары (user, item), по которым пользователь уже писал продавцу (до T включительно, если T задан)
    """
    m = (history.event_type == "first_text_message") & history.user_id.isin(users)
    if (T is not None):
        m &= history.event_time_offset_us <= T

    return history.loc[m, ["user_id", "item_id"]].drop_duplicates()


def build_positives(history, cat_idx, sim, T, horizon_h=24):
    """
    Релевантные объявления R_q: первые сообщения в (T, T+horizon], которых не было до T,
    объявление есть в каталоге, в сегменте anchor (микрокатегория + регион) и не равно anchor
    """

    users = sim.user_id.unique()
    t = history.event_time_offset_us
    m = (history.event_type == "first_text_message") & history.user_id.isin(users) & (t > T) & (t <= T + horizon_h * H)
    pos = history.loc[m, ["user_id", "item_id"]].drop_duplicates()

    prior = messaged_pairs(history, users, T=T).assign(_p=1)
    pos = pos.merge(prior, on=["user_id", "item_id"], how="left")
    pos = pos[pos._p.isna()].drop(columns="_p")

    c = cat_idx.reindex(pos.item_id.values)
    pos = pos.assign(p_micro=c.microcat_id.values, p_region=c.region_id.values, p_loc=c.location_id.values)
    pos = pos[pos.p_micro.notna()].rename(columns={"item_id": "pos_item"})

    pairs = sim[["req_id", "user_id", "anchor_item_id", "a_micro", "a_region", "a_loc"]].merge(pos, on="user_id")
    pairs = pairs[(pairs.a_micro == pairs.p_micro) & (pairs.a_region == pairs.p_region)
                  & (pairs.pos_item != pairs.anchor_item_id)]
    pairs = pairs.rename(columns={"pos_item": "item_id"})
    
    return pairs[["req_id", "item_id", "a_micro", "a_region", "a_loc", "p_loc"]].reset_index(drop=True)