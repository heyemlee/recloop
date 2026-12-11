"""The two-GPU check (ml.deep_ranker.ddp_check): the architecture rule, the toy model, the summary
and the report. Single process, CPU only: the launches themselves need a machine with GPUs (or
`--cpu`, which binds local ports)."""

from __future__ import annotations

import pytest
import torch

from ml.deep_ranker import ddp_check


@pytest.mark.parametrize(
    ("capability", "arch", "expected"),
    [
        ((7, 5), ["sm_75", "sm_80"], True),
        ((7, 5), ["sm_70", "sm_80"], True),  # a 7.0 cubin runs on a 7.5
        ((7, 5), ["sm_80", "sm_90", "compute_90"], False),
        ((7, 5), ["sm_80", "compute_70"], True),  # PTX of a lower capability is compiled
        ((7, 5), ["sm_75a"], True),
        ((9, 0), ["sm_90a"], True),
        ((10, 0), ["sm_90a", "sm_100"], True),
        ((12, 0), ["sm_90a", "sm_100"], False),
        ((7, 5), [], False),
    ],
)
def test_built_for(capability, arch, expected):
    assert ddp_check.built_for(capability, arch) is expected


def test_toy_ranker_trains_a_step_on_the_cpu():
    torch.manual_seed(0)
    model = ddp_check.ToyRanker(vocab=50, users=5, dim=8, hidden=16)
    logits = model(torch.tensor([0, 4]), torch.tensor([1, 49]), torch.randint(50, (2, 7)))
    assert logits.shape == (2, len(ddp_check.TASKS))
    before = ddp_check.param_digest(model)
    logits.sum().backward()
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    assert ddp_check.param_digest(model) != before


def _gpu(index, ok=True, built=True):
    kernels = (
        {"ok": True, "fp16_autocast": True} if ok else {"ok": False, "error": "no kernel image"}
    )
    return {"index": index, "name": "Tesla T4", "capability": "7.5", "memory_gb": 15.8,
            "built_for": built, "kernels": kernels}  # fmt: skip


def _run(n, rate, same=True, vocab=1000):
    return {"world_size": n, "vocab": vocab, "ok": True, "samples_per_second": rate,
            "ranks_identical": same, "seconds_per_step": 0.01, "peak_memory_gb": [1.0] * n,
            "allreduce": None if n == 1 else [{"mb": 16, "ms": 2.0, "busbw_gbps": 8.4}]}  # fmt: skip


def test_summary_reports_each_vocabularys_speedup():
    runs = [_run(1, 1000.0), _run(2, 1900.0), _run(1, 4000.0, vocab=50), _run(2, 7000.0, vocab=50)]
    s = ddp_check.summarize({"gpus": [_gpu(0), _gpu(1)]}, runs, False)
    assert s == {"ok": True, "problems": [], "notes": [], "speedup": {"1000": 1.9, "50": 1.75}}


def test_summary_problems():
    runs = [_run(1, 1000.0), _run(2, 1500.0, same=False)]
    s = ddp_check.summarize({"gpus": [_gpu(0), _gpu(1, ok=False)]}, runs, False)
    assert not s["ok"] and s["speedup"] == {"1000": 1.5}
    assert "GPU 1" in s["problems"][0] and "no kernel image" in s["problems"][0]
    assert s["problems"][1] == "2 process(es), vocabulary 1,000: the ranks ended with different weights"  # fmt: skip

    failed = {"world_size": 2, "vocab": 1000, "ok": False, "error": "RuntimeError: NCCL error"}
    s = ddp_check.summarize({"gpus": [_gpu(0)]}, [_run(1, 1000.0), failed], False)
    assert s["speedup"] == {}
    assert s["problems"] == ["1 GPU(s) visible; the check needs 2", "2 process(es), vocabulary 1,000: RuntimeError: NCCL error"]  # fmt: skip

    s = ddp_check.summarize({"gpus": [_gpu(0, built=False), _gpu(1)]}, [_run(1, 1.0), _run(2, 2.0)], False)  # fmt: skip
    assert s["ok"] and "not in torch's arch list" in s["notes"][0]


def test_error_line_finds_the_workers_exception():
    output = """[rank1]: Traceback (most recent call last):
[rank1]:   File "ddp_check.py", line 1, in <module>
torch.distributed.DistBackendError: NCCL error in: ProcessGroupNCCL.cpp:1, unhandled cuda error
Traceback (most recent call last):
torch.distributed.elastic.multiprocessing.errors.ChildFailedError:
============================================================
ddp_check.py FAILED
============================================================
"""
    assert ddp_check.error_line(output).startswith("torch.distributed.DistBackendError: NCCL")
    assert ddp_check.error_line("killed\n=====\n") == "killed"
    assert ddp_check.error_line("") is None


def test_cpu_runs_need_no_gpus():
    s = ddp_check.summarize({"gpus": []}, [_run(1, 100.0), _run(2, 150.0)], cpu=True)
    assert s["ok"] and s["speedup"] == {"1000": 1.5}


def test_report_lines_and_defaults(tmp_path):
    args = ddp_check.parse(["--cpu", "--out", str(tmp_path / "r.json")])
    assert (args.vocabs, args.batch, args.steps) == ([20_000], 256, 5)
    assert ddp_check.parse(["--steps", "7", "--vocabs", "300,20"]).vocabs == [300, 20]
    assert ddp_check.parse([]).vocabs == [1_000_000, 50_000]
    assert ddp_check._passthrough(args, 7)[:2] == ["--vocab", "7"]

    env = ddp_check.environment()
    assert env["torch"] == torch.__version__ and "gloo" in env["backends"]
    report = {"environment": env, "runs": [_run(1, 1000.0), _run(2, 1900.0)]}
    report |= ddp_check.summarize(env, report["runs"], cpu=True)
    lines = ddp_check.report_lines(report)
    assert "  all_reduce: 16 MB 2.0 ms (8.4 GB/s)" in lines
    assert "speedup at vocabulary 1,000: 1.90 (95% of linear)" in lines
    assert lines[-1] == "ok"
