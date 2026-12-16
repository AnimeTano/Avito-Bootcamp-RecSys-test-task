"""Co-visitation (item-to-item) по совместным событиям пользователей.

Для каждого anchor считаем, какие объявления того же сегмента (микрокатегория + регион) встречаются
у пользователей рядом по времени с anchor. Используются только события до снимка S (= T - 6 ч):
все anchor лежат позже, поэтому утечки из будущего нет, и такой расчёт соответствует суточному батчу в проде.

Ограничения, чтобы не получить квадратичный взрыв у очень активных пользователей:
  * окно расчёта days суток до S;
  * у пользователя берутся не более max_user_events последних событий и не более max_anchor_events событий с anchor;
  * пара учитывается, только если события ближе pair_window_h часов друг к другу;
  * пользователи обрабатываются порциями (n_chunks).
"""
import numpy as np
import pandas as pd

H = 3_600_000_000
WEIGHTS = {"view": 1.0, "favorite": 3.0, "first_text_message": 5.0}
NOT_APPLICABLE = 10_000  # ранг для списка по сообщениям, если сообщений в паре не было


def build_covisit(history, cat_idx, anchors, S, days=7, max_user_events=100, max_anchor_events=20,
                  pair_window_h=24, tau_h=6.0, n_chunks=16, top_n=100, weights=WEIGHTS, verbose=True):
    """Возвращает DataFrame[a_item_id, item_id, v, vm, pop, score, score_msg, rank, rank_msg].

    v        — взвешенная сумма совместных событий (вес типов событий x затухание по времени между ними);
    vm       — то же, но только когда у кандидата событие «первое сообщение»;
    score    — v / sqrt(популярность кандидата), score_msg — vm / sqrt(популярность);
    rank     — ранг кандидата для anchor по score, rank_msg — по score_msg (NOT_APPLICABLE, если сообщений не было).
    """
    t = history.event_time_offset_us
    m = (t <= S) & (t > S - days * 24 * H)
    sub = history.loc[m, ["user_id", "item_id", "event_type", "event_time_offset_us"]]
    cats = list(sub.event_type.cat.categories)
    wmap = np.array([weights.get(c, 0.0) for c in cats], dtype="float32")
    msg_code = cats.index("first_text_message") if "first_text_message" in cats else -1
    codes = sub.event_type.cat.codes.values
    ipos = cat_idx.index.get_indexer(sub.item_id.values)          # позиция объявления в каталоге (-1, если нет)
    ok = ipos >= 0
    E = pd.DataFrame({"user": sub.user_id.values[ok], "ipos": ipos[ok].astype("int32"),
                      "t": sub.event_time_offset_us.values[ok], "w": wmap[codes[ok]],
                      "msg": codes[ok] == msg_code})
    if verbose:
        print(f"событий в окне: {len(sub):,} | из них по объявлениям каталога: {len(E):,}")
    del sub, ipos, ok, codes

    n_items = len(cat_idx)
    pop = np.bincount(E["ipos"].values, minlength=n_items).astype("float32")
    micro, region = cat_idx.microcat_id.values, cat_idx.region_id.values
    cat_ids = cat_idx.index.values

    apos = cat_idx.index.get_indexer(np.asarray(anchors))
    apos = np.unique(apos[apos >= 0])
    is_a_item = np.zeros(n_items, dtype=bool)
    is_a_item[apos] = True
    E["is_a"] = is_a_item[E["ipos"].values]
    ua = E.loc[E["is_a"], "user"].unique()
    EU = E[E["user"].isin(ua)]
    del E
    if verbose:
        print(f"anchor-объявлений: {len(apos):,} | пользователей с событиями по anchor: {len(ua):,} | их событий: {len(EU):,}")

    bucket = np.mod(EU["user"].values.astype("int64"), n_chunks)
    tau, win = tau_h * H, pair_window_h * H
    parts = []
    for b in range(n_chunks):
        Eb = EU[bucket == b].sort_values(["user", "t"], ascending=[True, False])
        C = Eb.groupby("user").head(max_user_events)
        A = Eb[Eb["is_a"]].groupby("user").head(max_anchor_events)
        x = A[["user", "ipos", "t", "w"]].rename(columns={"ipos": "a", "t": "ta", "w": "wa"}).merge(
            C[["user", "ipos", "t", "w", "msg"]].rename(columns={"ipos": "c", "t": "tc", "w": "wc"}), on="user")
        x = x[x["a"] != x["c"]]
        ad = np.abs(x["ta"].values - x["tc"].values)
        keep = ad <= win
        x, ad = x[keep], ad[keep]
        a, c = x["a"].values, x["c"].values
        same = (micro[a] == micro[c]) & (region[a] == region[c])
        x, ad = x[same], ad[same]
        v = (x["wa"].values * x["wc"].values * np.exp(-ad / tau)).astype("float32")
        g = pd.DataFrame({"a": x["a"].values, "c": x["c"].values, "v": v,
                          "vm": v * x["msg"].values}).groupby(["a", "c"]).sum().reset_index()
        parts.append(g)
        if verbose:
            print(f"  порция {b + 1}/{n_chunks}: пар (a, c) = {len(g):,}")
    del EU
    cv = pd.concat(parts, ignore_index=True).groupby(["a", "c"]).sum().reset_index()
    del parts

    cv["pop"] = pop[cv["c"].values]
    den = np.sqrt(np.maximum(cv["pop"].values, 1.0))
    cv["score"] = (cv["v"].values / den).astype("float32")
    cv["score_msg"] = (cv["vm"].values / den).astype("float32")

    cv = cv.sort_values("score", ascending=False, kind="stable")
    cv["rank"] = cv.groupby("a").cumcount().astype("int32")
    cv = cv.sort_values("score_msg", ascending=False, kind="stable")
    cv["rank_msg"] = cv.groupby("a").cumcount().astype("int32")
    cv.loc[cv["vm"] <= 0, "rank_msg"] = NOT_APPLICABLE
    cv = cv[(cv["rank"] < top_n) | (cv["rank_msg"] < top_n)]

    cv = cv.assign(a_item_id=cat_ids[cv["a"].values], item_id=cat_ids[cv["c"].values])
    out = cv[["a_item_id", "item_id", "v", "vm", "pop", "score", "score_msg", "rank", "rank_msg"]].reset_index(drop=True)
    if verbose:
        print(f"итого пар (anchor, кандидат): {len(out):,} | anchor со списком: {out.a_item_id.nunique():,}")
    return out