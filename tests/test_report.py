import json

import pytest

from tsfm_bench.report import summarize


def _write(root, model, task, dataset, mase, wql):
    d = root / "metrics"
    d.mkdir(exist_ok=True)
    (d / f"{model}__{task}.json").write_text(json.dumps({
        "model": model, "task": task, "dataset": dataset, "mase": mase, "wql": wql,
        "coverage80": 0.8, "runtime_s": 1.0, "n_windows": 1, "horizon": 1}))


def test_summarize_normalizes_by_baseline(tmp_path):
    for task, ds in [("t1", "A"), ("t2", "B")]:
        _write(tmp_path, "seasonal_naive", task, ds, 2.0, 4.0)
        _write(tmp_path, "m", task, ds, 1.0, 2.0)       # twice as good everywhere
    s = summarize(tmp_path)
    row = s.iloc[0]
    assert row["model"] == "m"
    assert row["MASE gmean (all tasks)"] == pytest.approx(0.5)
    assert row["CRPS gmean (par dataset)"] == pytest.approx(0.5)


def test_summarize_baseline_only_is_empty(tmp_path):
    _write(tmp_path, "seasonal_naive", "t1", "A", 2.0, 4.0)
    assert summarize(tmp_path).empty
