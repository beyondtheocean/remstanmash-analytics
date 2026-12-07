"""Измерение производительности табличного контура на синтетических данных."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import platform
import sqlite3
import time

import numpy as np
import pandas as pd

from data import generate, validate
from storage import read_dataset, save_dataset


def timed(operation):
    start = time.perf_counter()
    result = operation()
    return result, round(time.perf_counter() - start, 4)


def main():
    results = []
    for size in (1_000, 100_000, 1_000_000):
        generated, generation_s = timed(lambda: generate(size))
        (frame, invalid), validation_s = timed(lambda: validate(generated))
        assert not invalid and len(frame) == size
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.sqlite"
            dataset, import_s = timed(lambda: save_dataset("synthetic", frame, path))
            recovered, read_s = timed(lambda: read_dataset(dataset, path))
            summary, aggregation_s = timed(lambda: recovered.groupby(
                ["equipment", "component"]).exceeds.agg(["size", "sum"]))
            assert recovered.exceeds.equals(frame.exceeds)
            assert summary["size"].sum() == size
            assert summary["sum"].sum() == frame.exceeds.sum()
            results.append(dict(rows=size, reports=int(frame.report_id.nunique()),
                                exceeds=int(frame.exceeds.sum()), generation_s=generation_s,
                                validation_s=validation_s, import_s=import_s, read_s=read_s,
                                aggregation_s=aggregation_s, sqlite_bytes=path.stat().st_size))
    output = dict(python=platform.python_version(), numpy=np.__version__,
                  pandas=pd.__version__, sqlite=sqlite3.sqlite_version, rows=results)
    Path(__file__).with_name("pipeline_results.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

