"""Подготовка измерений для локального диагностического приложения."""
import numpy as np
import pandas as pd

FIELDS = ["report_id", "date", "equipment", "component", "parameter", "unit",
          "actual", "limit"]
TEXT_FIELDS = ["report_id", "equipment", "component", "parameter", "unit"]


def generate(count):
    """Синтетические измерения с фиксированным зерном."""
    rng = np.random.default_rng(2026)
    component = rng.integers(0, 4, count)
    limit = np.array([0.01, 0.005, 0.003, 0.015])[component]
    report = np.arange(count) // 8
    return pd.DataFrame({
        "report_id": np.char.add("DEMO-", report.astype(str)),
        "date": pd.Timestamp("2026-01-01") + pd.to_timedelta(report % 300, unit="D"),
        "equipment": np.array(["Сервопривод", "Серводвигатель"])[report % 2],
        "component": np.array(["Вал", "Передний щит", "Задний щит", "Корпус"])[component],
        "parameter": np.array(["Биение", "Параллельность", "Круглость", "Плоскостность"])[component],
        "unit": "мм",
        "actual": (limit * rng.lognormal(-0.4, 0.6, count)).round(6),
        "limit": limit,
    })


def validate(raw):
    missing = set(FIELDS) - set(raw.columns)
    if missing:
        raise ValueError("Отсутствуют поля: " + ", ".join(sorted(missing)))
    data = raw[FIELDS].copy()
    valid = pd.Series(True, index=data.index)
    for name in TEXT_FIELDS:
        data[name] = data[name].astype("string").str.strip()
        valid &= data[name].notna() & data[name].ne("").fillna(False)
    data["date"] = pd.to_datetime(data["date"], format="%Y-%m-%d", errors="coerce")
    valid &= data["date"].notna()
    for name in ("actual", "limit"):
        data[name] = pd.to_numeric(data[name], errors="coerce")
        valid &= np.isfinite(data[name])
    valid &= data["actual"].ge(0) & data["limit"].gt(0)
    errors = data.index[~valid].to_list()
    data = data.loc[valid].copy()
    data["exceeds"] = data["actual"] > data["limit"]
    return data, errors

