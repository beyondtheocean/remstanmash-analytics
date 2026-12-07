"""Локальное хранилище проверенных наборов измерений."""
from contextlib import closing
from pathlib import Path
import sqlite3

import pandas as pd

DB_PATH = Path(__file__).with_name("diagnostics.sqlite3")
SCHEMA = """
CREATE TABLE IF NOT EXISTS dataset (
    dataset_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS equipment (
    equipment_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS component (
    component_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS parameter (
    parameter_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    unit TEXT NOT NULL,
    UNIQUE (name, unit)
);
CREATE TABLE IF NOT EXISTS report (
    dataset_id INTEGER NOT NULL REFERENCES dataset(dataset_id) ON DELETE CASCADE,
    report_id TEXT NOT NULL,
    report_date TEXT NOT NULL,
    equipment_id INTEGER NOT NULL REFERENCES equipment(equipment_id),
    PRIMARY KEY (dataset_id, report_id)
);
CREATE TABLE IF NOT EXISTS measurement (
    measurement_id INTEGER PRIMARY KEY,
    dataset_id INTEGER NOT NULL,
    report_id TEXT NOT NULL,
    component_id INTEGER NOT NULL REFERENCES component(component_id),
    parameter_id INTEGER NOT NULL REFERENCES parameter(parameter_id),
    actual REAL NOT NULL CHECK(actual >= 0),
    upper_limit REAL NOT NULL CHECK(upper_limit > 0),
    FOREIGN KEY (dataset_id, report_id) REFERENCES report(dataset_id, report_id)
        ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS measurement_report
    ON measurement (dataset_id, report_id);
"""
QUERY = """
SELECT r.report_id, r.report_date AS date, e.name AS equipment,
       c.name AS component, p.name AS parameter, p.unit, m.actual,
       m.upper_limit AS "limit", m.actual > m.upper_limit AS exceeds
FROM measurement m
JOIN report r ON (r.dataset_id, r.report_id) = (m.dataset_id, m.report_id)
JOIN equipment e USING (equipment_id)
JOIN component c USING (component_id)
JOIN parameter p USING (parameter_id)
WHERE m.dataset_id = ?
ORDER BY m.measurement_id
"""


def connect(path):
    db = sqlite3.connect(path)
    try:
        db.execute("PRAGMA foreign_keys = ON")
        db.executescript(SCHEMA)
        return db
    except Exception:
        db.close()
        raise


def list_datasets(path=DB_PATH):
    if not path.exists():
        return []
    with closing(connect(path)) as db:
        return db.execute(
            "SELECT dataset_id, name, imported_at FROM dataset ORDER BY dataset_id DESC"
        ).fetchall()


def save_dataset(name, frame, path=DB_PATH):
    reports = frame[["report_id", "date", "equipment"]].drop_duplicates()
    if reports.report_id.duplicated().any():
        raise ValueError("Для одного номера отчёта указаны разные даты или типы оборудования.")
    with closing(connect(path)) as db, db:
        batch = db.execute("INSERT INTO dataset(name) VALUES (?)", (name,)).lastrowid
        db.executemany("INSERT OR IGNORE INTO equipment(name) VALUES (?)",
                       ((x,) for x in frame.equipment.unique()))
        db.executemany("INSERT OR IGNORE INTO component(name) VALUES (?)",
                       ((x,) for x in frame.component.unique()))
        db.executemany("INSERT OR IGNORE INTO parameter(name, unit) VALUES (?, ?)",
                       frame[["parameter", "unit"]].drop_duplicates().itertuples(index=False, name=None))
        equipment_ids = dict(db.execute("SELECT name, equipment_id FROM equipment"))
        component_ids = dict(db.execute("SELECT name, component_id FROM component"))
        parameter_ids = {(name, unit): i for name, unit, i in db.execute(
            "SELECT name, unit, parameter_id FROM parameter")}
        db.executemany("INSERT INTO report VALUES (?, ?, ?, ?)", (
            (batch, report_id, date.strftime("%Y-%m-%d"), equipment_ids[equipment])
            for report_id, date, equipment in reports.itertuples(index=False, name=None)
        ))
        fields = ["report_id", "component", "parameter", "unit", "actual", "limit"]
        db.executemany("""INSERT INTO measurement
            (dataset_id, report_id, component_id, parameter_id, actual, upper_limit)
            VALUES (?, ?, ?, ?, ?, ?)""", (
            (batch, report_id, component_ids[component], parameter_ids[parameter, unit], actual, limit)
            for report_id, component, parameter, unit, actual, limit in
            frame[fields].itertuples(index=False, name=None)
        ))
    return batch


def read_dataset(dataset_id, path=DB_PATH):
    with closing(connect(path)) as db:
        result = pd.read_sql_query(QUERY, db, params=(dataset_id,), parse_dates=["date"])
    result["exceeds"] = result.exceeds.astype(bool)
    return result

