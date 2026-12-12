"""What a timing was measured on: chip, CPU / GPU cores, memory, OS, power source, load; and the
quiet-machine protocol of the cost runs (measure_quietly).

Standard library only: imported by both the ml and the minionerec environments. Only these
fields are kept from system_profiler, which also reports serial numbers and UUIDs. (ml/ann/run.py
has the same probes for the ANN report.)
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable

BUSY_LOAD = 2.0  # 1-minute load average above which a timing is marked preliminary
QUIET_WAIT = 20 * 60  # longest wait for a quiet machine before a measurement, seconds
WATCH_INTERVAL = 10.0  # seconds between `docker ps` checks while a measurement runs


def _run(cmd: list[str], timeout: float = 30) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def _sysctl(name: str) -> str | None:
    out = _run(["sysctl", "-n", name], timeout=5)
    return (out.strip() or None) if out else None


def _profiler(data_type: str) -> list[dict]:
    out = _run(["system_profiler", data_type, "-json"])
    try:
        return json.loads(out)[data_type] if out else []
    except (ValueError, KeyError):
        return []


def power_source() -> str | None:
    """'AC Power' or 'Battery Power' (pmset -g ps)."""
    out = _run(["pmset", "-g", "ps"], timeout=5)
    first = out.splitlines()[0] if out else ""
    return first.split("'")[1] if first.count("'") >= 2 else None


def low_power_mode() -> bool | None:
    out = _run(["pmset", "-g"], timeout=5)
    for line in (out or "").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "lowpowermode":
            return parts[1] == "1"
    return None


def info() -> dict:
    mem = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    out = {
        "chip": _sysctl("machdep.cpu.brand_string"),
        "model": None,
        "performance_cores": _sysctl("hw.perflevel0.physicalcpu"),
        "efficiency_cores": _sysctl("hw.perflevel1.physicalcpu"),
        "gpu_cores": None,
        "logical_cpus": os.cpu_count(),
        "memory_gib": round(mem / 2**30, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "power": power_source(),
        "low_power_mode": low_power_mode(),
    }
    if sys.platform == "darwin":
        hw = (_profiler("SPHardwareDataType") or [{}])[0]
        out["chip"] = out["chip"] or hw.get("chip_type")
        out["model"] = hw.get("machine_name")
        procs = hw.get("number_processors", "").replace("proc", "").strip().split(":")
        if len(procs) > 2:  # "proc 12:8:4" = total : performance : efficiency
            out["performance_cores"] = out["performance_cores"] or procs[1]
            out["efficiency_cores"] = out["efficiency_cores"] or procs[2]
        for gpu in _profiler("SPDisplaysDataType"):
            if gpu.get("sppci_cores"):
                out["gpu_cores"] = int(gpu["sppci_cores"])
                break
    return out


# ----------------------------------------------------------------------------- quiet machine


def vm_counters() -> dict | None:
    """vm_stat's page size and its swap-in / swap-out counts (pages, since boot)."""
    out = _run(["vm_stat"], timeout=10)
    if not out:
        return None
    page = re.search(r"page size of (\d+) bytes", out)
    ins = re.search(r"^Swapins:\s+(\d+)", out, re.M)
    outs = re.search(r"^Swapouts:\s+(\d+)", out, re.M)
    if not (page and ins and outs):
        return None
    return {"page_size": int(page[1]), "swapins": int(ins[1]), "swapouts": int(outs[1])}


def swapped_out_bytes(start: dict | None, end: dict | None) -> int | None:
    """Bytes the machine swapped out between two vm_counters() readings."""
    if not start or not end:
        return None
    return (end["swapouts"] - start["swapouts"]) * end["page_size"]


def memory_free_percent() -> int | None:
    """memory_pressure's "System-wide memory free percentage"."""
    out = _run(["memory_pressure", "-Q"], timeout=10)
    m = re.search(r"free percentage:\s*(\d+)%", out or "")
    return int(m[1]) if m else None


def containers() -> list[str] | None:
    """Names of the running Docker containers; None when Docker does not answer."""
    out = _run(["docker", "ps", "--format", "{{.Names}}"], timeout=30)
    return None if out is None else sorted(out.split())


def state() -> dict:
    return {
        "time": time.strftime("%H:%M:%S"),
        "load1": round(os.getloadavg()[0], 2),
        "containers": containers(),
        "memory_free_percent": memory_free_percent(),
        "vm": vm_counters(),
    }


def is_quiet(s: dict, containers_ok: bool = False) -> bool:
    return s["load1"] < BUSY_LOAD and (containers_ok or not s["containers"])


def wait_quiet(
    max_wait: float = QUIET_WAIT,
    poll: float = 10.0,
    log: Callable[[str], None] = print,
    containers_ok: bool = False,
) -> tuple[dict, float]:
    """Wait until the 1-minute load is below BUSY_LOAD and no container runs (with
    containers_ok: the load only), for at most `max_wait` seconds; return the state when the
    wait ended and the seconds waited."""
    t0 = time.monotonic()
    s = state()
    if not is_quiet(s, containers_ok):
        log(f"  waiting for a quiet machine: load {s['load1']}, containers {s['containers']}")
    while not is_quiet(s, containers_ok) and time.monotonic() - t0 < max_wait:
        time.sleep(poll)
        s = state()
    return s, time.monotonic() - t0


class NotQuiet(RuntimeError):
    """The machine did not get quiet within the wait, so the measurement did not start."""

    def __init__(self, state: dict, waited: float):
        super().__init__(
            f"no quiet machine within {waited / 60:.0f} min (load {state['load1']}, "
            f"containers {state['containers']})"
        )
        self.state, self.waited = state, waited


class ContainerWatch:
    """`docker ps` every `interval` seconds in a thread while a measurement runs, and once more
    at its end; `seen` is every container name seen."""

    def __init__(self, interval: float = WATCH_INTERVAL):
        self.interval = interval
        self.seen: set[str] = set()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while True:
            self.seen.update(containers() or [])
            if self._stop.wait(self.interval):
                return

    def __enter__(self) -> ContainerWatch:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.seen.update(containers() or [])


def measure_quietly(
    fn: Callable[[], object],
    *,
    max_wait: float = QUIET_WAIT,
    log: Callable[[str], None] = print,
    containers_ok: bool = False,
) -> tuple[object, dict]:
    """Run fn() under the cost runs' protocol: start only when the 1-minute load is below
    BUSY_LOAD and no Docker container runs (waiting at most `max_wait`, then raising NotQuiet
    without running fn), record the load and the
    containers (and free memory and vm_stat's swap counters) at the start and the end, and watch
    `docker ps` meanwhile. If a container ran during fn(), run it once more; if that is disturbed
    too, keep it and say so. Returns fn's last result and the record of every attempt.
    containers_ok: containers may run (they are recorded, not waited for or re-run over)."""
    attempts = []
    for attempt in (1, 2):
        start, waited = wait_quiet(max_wait, log=log, containers_ok=containers_ok)
        if not is_quiet(start, containers_ok):
            raise NotQuiet(start, waited)
        with ContainerWatch() as watch:
            result = fn()
        end = state()
        attempts.append(
            {
                "waited_seconds": round(waited, 1),
                "start": start,
                "end": end,
                "containers_during": sorted(watch.seen),
                "swapped_out_bytes": swapped_out_bytes(start["vm"], end["vm"]),
            }
        )
        if not watch.seen or containers_ok:
            break
        log(
            f"  containers ran during the measurement: {', '.join(sorted(watch.seen))}; "
            + ("running it once more" if attempt == 1 else "kept with a note")
        )
    last = attempts[-1]
    return result, {
        "attempts": attempts,
        "containers_ok": containers_ok,
        "quiet_start": is_quiet(last["start"], containers_ok),
        "disturbed": bool(last["containers_during"]) and not containers_ok,
        "swapped_out_bytes": last["swapped_out_bytes"],
    }
