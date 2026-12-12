"""Stage 4's Mac side (ml.deep_ranker.scale) on a synthetic run: the trainer's own outputs (one
process on the CPU) and the reference, evaluated; ONNX agrees with PyTorch on every checked row;
predictions that model.pt does not give are refused."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from ml.deep_ranker import ddp_train, kaggle, latency, pack, prepare, reference, scale
from ml.deep_ranker import split as sp
from ml.tests.test_deep_ranker_pack import write_samples
from ml.tests.test_kuairand_prepare import _raw


def test_scale_evaluates_the_downloaded_run_and_its_onnx(tmp_path, monkeypatch):
    raw, _ = _raw(tmp_path)
    prepare.run("1K", raw, tmp_path / "out")
    prepared, split = tmp_path / "out" / "KuaiRand-1K", sp.Split()
    write_samples(prepared, split)
    pack.run("1K", tmp_path / "out", tmp_path / "pack", split)
    reference.run("1K", 1.0, tmp_path / "out", tmp_path / "ref")
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(kaggle.settings() | {"batch": 64, "eval_batch": 100}))
    run, packed = tmp_path / "kaggle" / "1K", str(tmp_path / "pack" / "1K")
    common = ["--pack", packed, "--settings", str(settings), "--device", "cpu"]
    ddp_train.main(["train", *common, "--out", str(run / "train")])
    one = run / "bench_1x32.json"
    ddp_train.main(["bench", *common, "--out", str(one), "--batch", "32", "--steps", "3", "--warmup", "1", "--repeats", "1"])  # fmt: skip
    b = json.loads(one.read_text())  # two processes, as the report reads them: twice the samples/s
    two = b | {"world_size": 2, "global_batch": 64, "samples_per_second": 2 * b["samples_per_second"], "peak_memory_gb": [None, None]}  # fmt: skip
    (run / "bench_2x32.json").write_text(json.dumps(two))

    e = scale.run("1K", tmp_path / "kaggle", tmp_path / "pack", tmp_path / "ref", tmp_path / "scale", tmp_path / "r.md")  # fmt: skip
    for s, v in e["onnx"]["sets"].items():
        assert v["rows"] > 0 and v["onnx_logits"] <= scale.TOLERANCE, s
    m = e["results"]["random_test"]["is_click"]["models"]
    d = m["mmoe"]["minus_lgbm"]["auc"]["diff"]
    assert d == m["mmoe"]["auc"]["value"] - m["lgbm"]["auc"]["value"]
    report = (tmp_path / "r.md").read_text()
    assert "| 2 | 32 | 64 |" in report and "2.00×" in report and "MMoE − LightGBM" in report
    assert "Inference latency" not in report

    # The latency run on the same ONNX model: every (threads, rows) timed, then a report section.
    for k, v in {"BATCHES": (1, 3), "THREADS": (1, 2), "RUNS": 3, "WARMUP": 1}.items():
        monkeypatch.setattr(latency, k, v)
    lat = latency.run(
        "1K", tmp_path / "pack", tmp_path / "scale", quiet=False, report_path=tmp_path / "r.md"
    )
    assert [(r["threads"], r["batch"]) for r in lat["rows"]] == [(t, b) for t in latency.THREADS for b in latency.BATCHES]  # fmt: skip
    assert all(0 < r["p50_ms"] <= r["p99_ms"] for r in lat["rows"])
    scale.write_report(tmp_path / "scale", tmp_path / "r.md")
    report = (tmp_path / "r.md").read_text()
    assert "### Inference latency" in report and "load was not checked" in report

    p = np.load(run / "train" / "random_test.npy")
    np.save(run / "train" / "random_test.npy", np.clip(p + 0.01, 0, 1))  # not model.pt's
    shutil.rmtree(tmp_path / "scale")
    with pytest.raises(SystemExit, match="does not give the downloaded predictions"):
        scale.run("1K", tmp_path / "kaggle", tmp_path / "pack", tmp_path / "ref", tmp_path / "scale", tmp_path / "r.md")  # fmt: skip
