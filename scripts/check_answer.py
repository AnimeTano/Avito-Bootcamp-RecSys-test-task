"""Независимая проверка answer.csv / answer_extra.csv по правилам задачи. Код пайплайна не используется:
файл проверяется только по исходным данным (requests, catalog, при желании history).

Запуск из корня проекта:
    python scripts/check_answer.py outputs/answer.csv       --requests data/raw/requests.parquet       --history
    python scripts/check_answer.py outputs/answer_extra.csv --requests data/raw/requests_extra.parquet --history
"""
import argparse
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NA = -2**31


def check_frames(ans, req, cat, msg=None, k=10):
    """ans: DataFrame[request_id, item_ids] (строки), req: requests, cat: catalog, msg: пары (user_id, item_id) «уже писал».
    Возвращает список найденных нарушений (пустой список — всё хорошо) и словарь со статистикой."""
    errs = []
    if ans["request_id"].duplicated().any():
        errs.append("request_id повторяются")
    if set(ans["request_id"]) != set(req["request_id"]) or len(ans) != len(req):
        errs.append(f"набор request_id не совпадает с исходным: в ответе {len(ans)}, в requests {len(req)}")

    sizes = ans["item_ids"].str.split().str.len().fillna(0).astype(int)
    if (sizes > k).any():
        errs.append(f"строк с более чем {k} объявлениями: {int((sizes > k).sum())}")

    long = ans.assign(item=ans["item_ids"].str.split()).explode("item")
    long = long[long["item"].notna()].copy()
    try:
        long["item"] = long["item"].astype("int64")
    except ValueError:
        errs.append("в item_ids есть не целые значения")
        return errs, {}
    if long.duplicated(["request_id", "item"]).any():
        errs.append("внутри запроса повторяются item_id")

    c = cat.assign(region_id=cat["region_id"].fillna(NA)).set_index("item_id")
    m = long.merge(req[["request_id", "user_id", "anchor_item_id"]], on="request_id", how="left")
    ci, ca = c.reindex(m["item"].values), c.reindex(m["anchor_item_id"].values)
    not_in = ci["microcat_id"].isna().values
    if not_in.any():
        errs.append(f"item_id вне каталога: {int(not_in.sum())}")
    bad_seg = (~not_in) & ((ci["microcat_id"].values != ca["microcat_id"].values) | (ci["region_id"].values != ca["region_id"].values))
    if bad_seg.any():
        errs.append(f"item_id из другой микрокатегории или региона, чем anchor: {int(bad_seg.sum())}")
    if (m["item"] == m["anchor_item_id"]).any():
        errs.append("anchor_item_id попал в выдачу")
    if msg is not None:
        w = m.merge(msg.drop_duplicates().assign(_w=1), left_on=["user_id", "item"], right_on=["user_id", "item_id"], how="left")
        if w["_w"].notna().any():
            errs.append(f"объявлений, по которым пользователь уже писал продавцу: {int(w['_w'].notna().sum())}")
    stats = {"запросов": len(ans), "в среднем объявлений": round(float(sizes.mean()), 4),
             "пустых выдач": int((sizes == 0).sum()), "короче 10": int((sizes < k).sum())}
    return errs, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answer")
    ap.add_argument("--requests", required=True)
    ap.add_argument("--history", action="store_true", help="проверить и «уже писал» (читает history.parquet, нужно ~2 ГБ памяти)")
    ap.add_argument("--max-mb", type=float, default=None, help="предел размера файла (для answer.csv на Stepik: 5)")
    args = ap.parse_args()

    path = args.answer if os.path.isabs(args.answer) else os.path.join(ROOT, args.answer)
    size_mb = os.path.getsize(path) / 1024 / 1024
    raw = open(path, "rb").read()
    errs = []
    if raw.startswith(b"\xef\xbb\xbf"):
        errs.append("файл начинается с BOM: нужен чистый UTF-8")
    first = raw.split(b"\n", 1)[0].decode("utf-8").strip("\r")
    if first != "request_id,item_ids":
        errs.append(f"неверный заголовок: {first!r}")
    if b"\r" in raw:
        print("замечание: в файле есть символы \\r (окончания строк Windows) — обычно это допустимо")
    if args.max_mb is not None and size_mb > args.max_mb:
        errs.append(f"размер {size_mb:.2f} МБ больше допустимых {args.max_mb} МБ")

    ans = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    req = pd.read_parquet(args.requests if os.path.isabs(args.requests) else os.path.join(ROOT, args.requests))
    cat = pd.read_parquet(os.path.join(ROOT, "data", "raw", "catalog.parquet"))
    msg = None
    if args.history:
        h = pd.read_parquet(os.path.join(ROOT, "data", "raw", "history.parquet"), columns=["user_id", "item_id", "event_type"])
        msg = h.loc[h["event_type"] == "first_text_message", ["user_id", "item_id"]]
        del h
    e, stats = check_frames(ans, req, cat, msg)
    errs += e
    print(f"файл: {path} | {size_mb:.2f} МБ | {stats}")
    if errs:
        print("НАРУШЕНИЯ:\n  - " + "\n  - ".join(errs))
        sys.exit(1)
    print("все проверки пройдены" + ("" if args.history else " (кроме «уже писал»: добавьте --history)"))


if __name__ == "__main__":
    main()