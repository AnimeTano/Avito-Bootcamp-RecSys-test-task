"""Метрики качества: NDCG@k и Recall@k по определению из условия задачи, плюс bootstrap по пользователям.

Форматы:
  recs: DataFrame[req_id, item_id, rank]   (rank начинается с 0, внутри запроса уникален)
  pos:  DataFrame[req_id, item_id]         (релевантные объявления, R_q)
Позиции в формуле нумеруются с единицы, поэтому скидка = 1 / log2(rank + 2).
"""
import numpy as np
import pandas as pd


def _idcg_table(k: int) -> np.ndarray:
    """idcg[m] = идеальный DCG@k при m релевантных (m от 0 до k)."""
    return np.concatenate([[0.0], np.cumsum(1.0 / np.log2(np.arange(2, k + 2)))])


def request_scores(recs: pd.DataFrame, pos: pd.DataFrame, k: int = 10, recall_k: int = 100) -> pd.DataFrame:
    """Метрики по каждому запросу, у которого есть релевантные: DataFrame[n_pos, ndcg, recall], индекс req_id."""
    assert not recs.duplicated(["req_id", "item_id"]).any(), "в рекомендациях есть дубликаты (req_id, item_id)"
    pos = pos[["req_id", "item_id"]].drop_duplicates()
    n_pos = pos.groupby("req_id").size()

    hits = recs[["req_id", "item_id", "rank"]].merge(pos, on=["req_id", "item_id"], how="inner")
    hits["disc"] = 1.0 / np.log2(hits["rank"].astype("float64") + 2)
    dcg = hits.loc[hits["rank"] < k].groupby("req_id")["disc"].sum()
    n_hit = hits.loc[hits["rank"] < recall_k].groupby("req_id").size()

    idcg = _idcg_table(k)[np.minimum(n_pos.values, k)]
    return pd.DataFrame({"n_pos": n_pos.values,
                         "ndcg": dcg.reindex(n_pos.index).fillna(0.0).values / idcg,
                         "recall": n_hit.reindex(n_pos.index).fillna(0.0).values / n_pos.values},
                        index=n_pos.index)


def evaluate(recs: pd.DataFrame, pos: pd.DataFrame, n_requests: int, k: int = 10, recall_k: int = 100) -> dict:
    """ndcg_pos / recall_pos — среднее по запросам с релевантными; ndcg_all / recall_all — запросы без релевантных
    считаются нулём (знаменатель n_requests)."""
    sc = request_scores(recs, pos, k, recall_k)
    return {
        f"ndcg@{k}_pos": float(sc["ndcg"].mean()) if len(sc) else 0.0,
        f"ndcg@{k}_all": float(sc["ndcg"].sum() / n_requests),
        f"recall@{recall_k}_pos": float(sc["recall"].mean()) if len(sc) else 0.0,
        f"recall@{recall_k}_all": float(sc["recall"].sum() / n_requests),
        "n_requests_with_pos": int(len(sc)),
    }


def user_aggregates(sc: pd.DataFrame, req_users: pd.DataFrame) -> pd.DataFrame:
    """Агрегаты по пользователям для bootstrap: n_req (все запросы), n_posreq (запросы с релевантными), суммы ndcg и recall.

    req_users: DataFrame[req_id, user_id] со ВСЕМИ запросами."""
    s = sc.reset_index().merge(req_users, on="req_id")
    a = s.groupby("user_id").agg(n_posreq=("req_id", "size"), ndcg=("ndcg", "sum"), recall=("recall", "sum"))
    n_req = req_users.groupby("user_id").size().rename("n_req")
    return n_req.to_frame().join(a).fillna(0.0)


def _ratios(W, a):
    nreq, nposreq = W @ a["n_req"].values, W @ a["n_posreq"].values
    nd, rc = W @ a["ndcg"].values, W @ a["recall"].values
    return {"ndcg_pos": nd / nposreq, "recall_pos": rc / nposreq, "ndcg_all": nd / nreq, "recall_all": rc / nreq}


def bootstrap_summary(aggs: dict, base: str = None, n_boot: int = 300, seed: int = 0):
    """Кластерный bootstrap по пользователям (запросы одного пользователя зависимы).

    aggs: имя стратегии -> user_aggregates(...). Для всех стратегий используются одни и те же перевыборки,
    поэтому разности с base (парный bootstrap) точнее, чем сравнение двух отдельных интервалов.
    Возвращает (summary, diffs): {имя: {метрика: (оценка, 2.5%, 97.5%)}}; diffs — разности с base."""
    users = None
    for a in aggs.values():
        users = a.index if users is None else users.intersection(a.index)
    n = len(users)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype("float64")
    ones = np.ones((1, n))

    def ci(draws, point):
        return (float(point), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))

    summary, boots = {}, {}
    for name, a in aggs.items():
        a = a.loc[users]
        point, draws = _ratios(ones, a), _ratios(W, a)
        boots[name] = (point, draws)
        summary[name] = {m: ci(draws[m], point[m][0]) for m in draws}
    diffs = {}
    if base is not None:
        pb, db = boots[base]
        for name, (p, d) in boots.items():
            if name != base:
                diffs[name] = {m: ci(d[m] - db[m], p[m][0] - pb[m][0]) for m in d}
    return summary, diffs