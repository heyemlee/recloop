"""The Kaggle trainer (ml.deep_ranker.ddp_train) on the CPU in one process: stage 3's fit and
predictions bit for bit on the same synthetic data; unpack's checks; the notebook
(ml.deep_ranker.kaggle) carries this checkout's code and train.py's settings."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import torch

from ml.deep_ranker import baselines, ddp_train, kaggle, pack, prepare, train
from ml.deep_ranker import split as sp
from ml.tests.test_deep_ranker_pack import write_samples
from ml.tests.test_kuairand_prepare import _raw

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ddp")
    raw, _ = _raw(tmp)
    prepare.run("1K", raw, tmp / "out")
    prepared, split = tmp / "out" / "KuaiRand-1K", sp.Split()
    write_samples(prepared, split)
    pack.run("1K", tmp / "out", tmp / "pack", split)
    return tmp / "pack" / "1K", prepared, split


def test_one_process_trains_stage_3s_model_bit_for_bit(packed, monkeypatch):
    root, prepared, split = packed
    monkeypatch.setattr(train, "BATCH", 64)  # several steps and checks an epoch
    monkeypatch.setattr(train, "EVAL_BATCH", 100)
    frames, tab, hist = baselines.parts(prepared, split, train.SETS)
    enc = train.Encoder(frames["train"], tab, hist, split.ranges()["valid"][0])
    data = {s: enc.rows(df) for s, df in frames.items()}
    p = ddp_train.Pack(root, CPU)
    for s in data:  # the inputs are the same numbers (pack's are within a float32 step in general)
        np.testing.assert_array_equal(p.sets[s]["num"], data[s].num)

    want, log = train.fit(train.FINAL, train.SEEDS[0], enc, data, CPU)
    got, glog = ddp_train.fit(p, kaggle.settings(), say=lambda _: None)
    assert len(log["checks"]) > 4
    for k, t in want.state_dict().items():
        assert torch.equal(t, got.state_dict()[k]), k
    assert glog["best_epoch"] == log["best_epoch"]
    for a, b in zip(glog["checks"], log["checks"], strict=True):
        assert (a["epoch"], a["train_loss"], a["valid_loss"]) == (b["epoch"], b["train_loss"], b["valid_loss"])  # fmt: skip
    for s in data:
        if s != "train":
            np.testing.assert_array_equal(ddp_train.predict(got, p, s, train.EVAL_BATCH)[2], train.predict(want, enc, data[s], CPU))  # fmt: skip


def test_a_time_limit_stops_at_a_check_keeping_the_best_state(packed):
    p = ddp_train.Pack(packed[0], CPU)
    model, log = ddp_train.fit(p, kaggle.settings() | {"batch": 64}, say=lambda _: None, hours=0)
    assert log["stopped"] == "time" and len(log["checks"]) == 1
    v = ddp_train.valid_loss(model, p, [0, 1, 2], (1, 1, 1), {"eval_batch": 100}, 1, 0)
    assert v == log["checks"][0]["valid_loss"]


def test_shares_are_array_splits():
    for n in (0, 1, 7, 4096, 4097):
        for world in (1, 2, 3):
            want = np.array_split(np.arange(n), world)
            for rank in range(world):
                lo, hi = ddp_train._share(n, world, rank)
                np.testing.assert_array_equal(np.arange(lo, hi), want[rank])


def test_unpack_takes_the_zip_or_the_files_and_checks_every_array(packed, tmp_path):
    root = packed[0]
    shutil.make_archive(str(tmp_path / "zipped" / "data"), "zip", root.parent, root.name)
    got = ddp_train.unpack(tmp_path / "zipped", tmp_path / "a")
    assert got == tmp_path / "a" / "1K"
    assert sorted(p.relative_to(got) for p in got.rglob("*")) == sorted(p.relative_to(root) for p in root.rglob("*"))  # fmt: skip

    shutil.copytree(root, tmp_path / "files" / "some-dataset")  # unpacked, under another name
    shutil.copy(tmp_path / "zipped" / "data.zip", tmp_path / "files")  # and its zip: files win
    assert ddp_train.unpack(tmp_path / "files", tmp_path / "b") == tmp_path / "b" / "1K"
    (tmp_path / "linked").mkdir()  # a mounted dataset may be a symlink to its directory
    (tmp_path / "linked" / "ds").symlink_to(tmp_path / "files" / "some-dataset")
    assert ddp_train.unpack(tmp_path / "linked", tmp_path / "e") == tmp_path / "e" / "1K"

    bad = tmp_path / "bad" / "x"
    shutil.copytree(root, bad)
    y = bytearray((bad / "test" / "y.npy").read_bytes())
    y[-1] ^= 1  # same size, another label
    (bad / "test" / "y.npy").write_bytes(bytes(y))
    with pytest.raises(SystemExit, match="test/y.npy"):
        ddp_train.unpack(tmp_path / "bad", tmp_path / "c")
    with pytest.raises(SystemExit, match="expected one pack"):
        ddp_train.unpack(tmp_path, tmp_path / "d")  # several


def test_the_notebook_carries_this_checkouts_code_and_settings():
    nb = kaggle.notebook("27K")
    json.dumps(nb)
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for f in kaggle.CODE:
        head = f"%%writefile ml/deep_ranker/{f}\n"
        (cell,) = [c for c in cells if c.startswith(head)]
        assert cell[len(head) :] == (kaggle.HERE / f).read_text()
    (cell,) = [c for c in cells if c.startswith("%%writefile settings.json\n")]
    s = json.loads(cell.split("\n", 1)[1])
    assert s == kaggle.settings()
    assert (s["batch"], s["lr"], s["patience"], s["seed"]) == (train.BATCH, train.LR, train.PATIENCE, train.SEEDS[0])  # fmt: skip
    commands = [c for c in cells if c.startswith("!")]
    assert sum("--nproc_per_node=2" in c and " train " in c for c in commands) == 1
    assert sum(c.count(" bench ") for c in commands) == len(kaggle.BENCH_GPUS) * len(kaggle.BENCH_BATCHES)  # fmt: skip
