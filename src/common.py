"""Общие утилиты проекта: чтение конфига и загрузка таблиц."""
import os

import pandas as pd
import pyarrow.parquet as pq
import yaml

NA_REGION = -2**31  # метка для пропущенного region_id


def project_root() -> str:
    """Корень проекта: папка, в которой лежит src/ (не зависит от текущей рабочей папки)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config():
    """Возвращает (cfg, paths): конфиг и абсолютные пути к файлам."""
    root = project_root()
    with open(os.path.join(root, "configs", "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    paths = {k: os.path.join(root, v) for k, v in cfg["paths"].items()}
    return cfg, paths


def load_table(path: str, categories=None) -> pd.DataFrame:
    """Читает parquet; event_type сразу как category, region_id -> int32 с меткой NA_REGION."""
    tbl = pq.read_table(path)
    df = tbl.to_pandas(categories=categories or [])
    del tbl
    if "region_id" in df.columns:
        df["region_id"] = df["region_id"].fillna(NA_REGION).astype("int32")
    return df


def load_all(paths: dict):
    catalog = load_table(paths["catalog"])
    history = load_table(paths["history"], categories=["event_type"])
    requests = load_table(paths["requests"])
    requests_extra = load_table(paths["requests_extra"])
    return catalog, history, requests, requests_extra