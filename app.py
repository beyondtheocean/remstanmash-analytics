"""Локальная панель визуализации диагностики."""
import sqlite3
from pathlib import Path
from io import BytesIO

import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from data import TEXT_FIELDS, generate, validate
from storage import DB_PATH, list_datasets, read_dataset, save_dataset

st.set_page_config(page_title="Аналитика диагностики", layout="wide")
st.title("Аналитика диагностики оборудования")
source = st.radio("Источник", ["Учебные данные", "Загрузить CSV", "Из базы SQLite"], horizontal=True)
if source == "Учебные данные":
    count = st.selectbox("Количество измерений", [1000, 100000, 1000000])
    key = (source, count)
    st.caption("Демонстрационные измерения с фиксированным зерном генератора.")
elif source == "Загрузить CSV":
    uploaded = st.file_uploader("CSV в UTF-8, даты ГГГГ-ММ-ДД, разделитель запятая", type="csv")
    if uploaded is None:
        st.stop()
    key = (source, uploaded.file_id)
else:
    try:
        sets = list_datasets()
        if not sets:
            st.info("Сохранённых наборов пока нет. Импортируйте CSV, чтобы создать набор.")
            st.stop()
        labels = {i: f"{name} · {stamp} UTC · №{i}" for i, name, stamp in sets}
        dataset_id = st.selectbox("Набор измерений", list(labels), format_func=labels.get)
        key = (source, dataset_id, DB_PATH.stat().st_mtime_ns)
    except (OSError, sqlite3.Error) as error:
        st.error(f"Не удалось открыть локальную базу: {error}")
        st.stop()

# Один набор на сессию. Изменения фильтров не перечитывают файл и базу.
cached = st.session_state.get("validated_source")
if cached is not None and cached[0] == key:
    _, data, errors = cached
else:
    try:
        if source == "Из базы SQLite":
            data, errors = read_dataset(dataset_id), []
        elif source == "Учебные данные":
            data, errors = validate(generate(count))
        else:
            raw = pd.read_csv(BytesIO(uploaded.getvalue()), encoding="utf-8-sig",
                              dtype=dict.fromkeys(TEXT_FIELDS, "string"), keep_default_na=False)
            data, errors = validate(raw)
    except (ValueError, sqlite3.Error) as error:
        st.error(f"Не удалось обработать выбранный источник: {error}")
        st.stop()
    st.session_state.validated_source = (key, data, errors)
if errors:
    st.warning(f"Отклонено строк: {len(errors)}. Первые позиции данных: {errors[:10]}.")
if data.empty:
    st.info("Корректные измерения отсутствуют.")
    st.stop()

if source == "Загрузить CSV":
    if st.button("Сохранить корректные измерения в SQLite"):
        try:
            dataset_id = save_dataset(Path(uploaded.name).name, data)
            st.success(f"Сохранён набор №{dataset_id}, измерений: {len(data)}.")
        except (ValueError, sqlite3.Error) as error:
            st.error(f"Импорт не выполнен: {error}")

equipment = st.sidebar.multiselect("Оборудование", sorted(data.equipment.unique()))
components = st.sidebar.multiselect("Узлы", sorted(data.component.unique()))
dates = st.sidebar.date_input("Период", (data.date.min().date(), data.date.max().date()))
only_exceeds = st.sidebar.checkbox("Только превышения")
if len(dates) != 2:
    st.info("Выберите начало и конец периода.")
    st.stop()
mask = data.date.between(*map(pd.Timestamp, dates))
if equipment:
    mask &= data.equipment.isin(equipment)
if components:
    mask &= data.component.isin(components)
if only_exceeds:
    mask &= data.exceeds
selected = data.loc[mask]
if selected.empty:
    st.info("Измерений по выбранным условиям нет.")
    st.stop()

overview, trend, parts, table, report, export = st.tabs(
    ["Обзор", "Динамика", "Узлы", "Измерения", "Карточка отчёта", "Выгрузка"]
)
with overview:
    cells = st.columns(3)
    cells[0].metric("Измерения", len(selected))
    cells[1].metric("Отчёты", selected.report_id.nunique())
    cells[2].metric("Доля превышений", f"{selected.exceeds.mean():.1%}")
with trend:
    monthly = selected.groupby(selected.date.dt.to_period("M").astype(str)).exceeds.agg(
        Измерения="size", Превышения="sum")
    fig = Figure(figsize=(9, 3.4), layout="constrained")
    ax = fig.subplots()
    for name, color in (("Измерения", "#316e9f"), ("Превышения", "#ae4b36")):
        ax.plot(monthly.index, monthly[name], marker="o", label=name, color=color)
    ax.set(ylabel="Количество", xlabel="Месяц")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left")
    if len(monthly) > 8:
        step = (len(monthly) + 7) // 8
        ax.set_xticks(range(0, len(monthly), step))
    st.pyplot(fig)
with parts:
    by_component = selected.groupby("component").exceeds.agg(Измерения="size", Превышения="sum")
    leaders = by_component["Превышения"].nlargest(12).sort_values()
    fig = Figure(figsize=(9, 3.4), layout="constrained")
    ax = fig.subplots()
    ax.barh(leaders.index, leaders.values, color="#316e9f")
    ax.set(xlabel="Число превышений", ylabel="Узел")
    ax.grid(axis="x", alpha=0.2)
    st.pyplot(fig)
    st.caption("На диаграмме показано до 12 узлов с наибольшим числом превышений.")
    st.dataframe(by_component)
with table:
    st.dataframe(selected.head(1000), hide_index=True)
    st.caption("Первые 1000 строк выборки.")
with report:
    report_id = st.text_input("Идентификатор отчёта", value=str(selected.report_id.iat[0]))
    part = selected.loc[selected.report_id.eq(report_id)]
    if part.empty:
        st.info("Отчёт отсутствует в текущей выборке.")
    st.dataframe(part.head(1000), hide_index=True)
with export:
    if st.checkbox("Подготовить CSV"):
        export_data = selected.copy()
        for name in ["report_id", "equipment", "component", "parameter", "unit"]:
            risky = export_data[name].str.startswith(("=", "+", "-", "@"))
            export_data.loc[risky, name] = "'" + export_data.loc[risky, name]
        st.download_button("Скачать выборку", export_data.to_csv(index=False).encode("utf-8-sig"),
                           "measurements.csv", "text/csv")





