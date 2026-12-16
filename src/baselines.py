"""Базовые источники кандидатов: популярность в сегменте / локации и персональные объявления пользователя.

Правила против утечек:
  * глобальные статистики объявлений берутся по снимку t_end (T - 6 ч: все anchor лежат позже);
  * данные пользователя — только события не позже момента anchor (anchor_t);
  * исключаются anchor и объявления, по которым пользователь уже писал до отсечки.
"""
import numpy as np
import pandas as pd

H = 3_600_000_000
WEIGHTS = {"view": 1.0, "favorite": 3.0, "first_text_message": 5.0}
PERSONAL_WEIGHTS = {"view": 1.0, "favorite": 3.0, "first_text_message": 0.0}


def _event_weights(event_type, weights):
    cats = list(event_type.cat.categories)
    wmap = np.array([weights.get(c, 0.0) for c in cats], dtype="float32")
    return wmap[event_type.cat.codes.values]


def item_scores(history, t_end, days, weights=WEIGHTS):
    """Взвешенное число событий по объявлению в окне (t_end - days, t_end]."""
    t = history.event_time_offset_us
    m = (t <= t_end) & (t > t_end - days * 24 * H)
    sub = history.loc[m, ["item_id", "event_type"]]
    w = _event_weights(sub.event_type, weights)
    return pd.Series(w).groupby(sub.item_id.values).sum()


def top_per_group(catalog, scores, keys, n):
    """Топ-n объявлений каталога внутри каждой группы keys по score (только score > 0)."""
    df = catalog[["item_id"] + keys].copy()
    df["score"] = scores.reindex(df["item_id"].values).fillna(0).values.astype("float32")
    df = df[df.score > 0].sort_values("score", ascending=False, kind="stable")
    df["rank"] = df.groupby(keys).cumcount().astype("int32")
    return df[df["rank"] < n].reset_index(drop=True)


def recs_from_top(sim, top, sim_keys, top_keys, prio):
    """Для каждого запроса берём топ его группы."""
    x = sim[["req_id"] + sim_keys].merge(top, left_on=sim_keys, right_on=top_keys, how="inner")
    return x[["req_id", "item_id", "rank"]].assign(prio=prio)


def prepare_user_events(history, cat_idx, users, T, days, weights=PERSONAL_WEIGHTS, max_events=200):
    """Один раз выбирает события нужных пользователей (до T, за days суток) вместе с сегментом объявления в каталоге.

    На пару (пользователь, сегмент) оставляем не более max_events самых свежих событий, чтобы не получить
    квадратичный рост у очень активных пользователей."""
    t = history.event_time_offset_us
    m = history.user_id.isin(users) & (t <= T) & (t > T - days * 24 * H)
    ev = history.loc[m, ["user_id", "item_id", "event_type", "event_time_offset_us"]]
    ev = ev.assign(w=_event_weights(ev.event_type, weights))
    ev = ev[ev.w > 0]
    c = cat_idx.reindex(ev.item_id.values)
    ev = ev.assign(e_micro=c.microcat_id.values, e_region=c.region_id.values)
    ev = ev[ev.e_micro.notna()].drop(columns="event_type")
    ev["e_micro"] = ev.e_micro.astype("int32")
    ev["e_region"] = ev.e_region.astype("int32")
    ev = ev.sort_values(["user_id", "event_time_offset_us"], ascending=[True, False])
    return ev.groupby(["user_id", "e_micro", "e_region"]).head(max_events).reset_index(drop=True)


def personal_from_events(ev, sim, prio):
    """Персональные кандидаты по заранее подготовленным событиям (события не позже anchor_t)."""
    x = sim[["req_id", "user_id", "anchor_item_id", "anchor_t", "a_micro", "a_region"]].merge(
        ev, left_on=["user_id", "a_micro", "a_region"], right_on=["user_id", "e_micro", "e_region"])
    x = x[(x.event_time_offset_us <= x.anchor_t) & (x.item_id != x.anchor_item_id)]
    g = x.groupby(["req_id", "item_id"]).agg(score=("w", "sum"), last_t=("event_time_offset_us", "max")).reset_index()
    g = g.sort_values(["req_id", "score", "last_t"], ascending=[True, False, False])
    g["rank"] = g.groupby("req_id").cumcount().astype("int32")
    return g[["req_id", "item_id", "rank"]].assign(prio=prio)


def personal_recs(history, cat_idx, sim, T, days, prio, weights=PERSONAL_WEIGHTS, max_events=200):
    """Объявления из недавней истории пользователя в сегменте anchor (события не позже anchor_t)."""
    ev = prepare_user_events(history, cat_idx, sim.user_id.unique(), T, days, weights, max_events)
    return personal_from_events(ev, sim, prio)


def recs_from_covis(sim, cv, rank_col, prio):
    """Кандидаты co-visitation для anchor каждого запроса (rank_col: 'rank' или 'rank_msg')."""
    x = sim[["req_id", "anchor_item_id"]].merge(cv[["a_item_id", "item_id", rank_col]],
                                               left_on="anchor_item_id", right_on="a_item_id")
    x = x[x[rank_col] < 10_000]
    return x.rename(columns={rank_col: "rank"})[["req_id", "item_id", "rank"]].assign(prio=prio)


def merge_lists(lists, sim, msgd, k, mode="prio"):
    """Объединяет списки кандидатов, убирает anchor и уже написанные, оставляет топ-k.

    mode="prio": сначала весь список источника с меньшим prio, потом следующий;
    mode="interleave": по очереди берём лучшие из каждого источника (сортировка по рангу, затем по prio)."""
    x = pd.concat(lists, ignore_index=True)
    x = x.merge(sim[["req_id", "user_id", "anchor_item_id"]], on="req_id")
    x = x[x.item_id != x.anchor_item_id]
    x = x.merge(msgd.assign(_m=1), on=["user_id", "item_id"], how="left")
    x = x[x._m.isna()]
    order = ["req_id", "prio", "rank"] if mode == "prio" else ["req_id", "rank", "prio"]
    x = x.sort_values(order).drop_duplicates(["req_id", "item_id"])
    x["rank"] = x.groupby("req_id").cumcount()
    return x.loc[x["rank"] < k, ["req_id", "item_id", "rank"]].reset_index(drop=True)