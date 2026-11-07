"""Launcher safety rules: one job per GPU by default, jobs started outside the launcher are seen, no launch without a verified GPU."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import launch_training as L  # noqa: E402

PS = [
    "100 1 /bin/bash -c cd /repo && /env/bin/cdbench train --model egenet --dataset sysu --device cuda:1",     # wrapper shell: not a job itself
    "101 100 /env/bin/python /env/bin/cdbench train --model egenet --dataset sysu --protocol orbit_v1 --device cuda:1",
    "102 101 /env/bin/python /env/bin/cdbench train --model egenet --dataset sysu --protocol orbit_v1 --device cuda:1",   # DataLoader worker
    "103 101 /env/bin/python /env/bin/cdbench train --model egenet --dataset sysu --protocol orbit_v1 --device cuda:1",   # DataLoader worker
    "200 1 /env/bin/python /env/bin/cdbench resume --run /r/run_1 --device cuda:0",
    "300 1 /env/bin/python -m cdbench.cli train --model x --dataset dsifn --device cuda:2",                    # started by another route
    "400 1 /env/bin/python scripts/something_else.py cdbench train",                                           # not a training job
]


def test_parse_jobs_counts_each_job_once_and_recognises_other_launch_routes():
    jobs = dict(L.parse_jobs(PS))
    assert set(jobs) == {101, 200, 300}                         # workers, the wrapper shell and unrelated scripts are not jobs


def test_occupancy_uses_both_command_line_and_gpu_process_ownership():
    jobs = L.parse_jobs(PS)
    procs = {0: [(200, True)], 1: [(101, True)], 2: [], 3: [(999, True)]}       # GPU 2: a job still loading (no GPU memory yet); GPU 3: my process with no cdbench command line
    own = L.own_occupancy(jobs, procs)
    assert own[0] == 1 and own[1] == 1 and own[2] == 1 and own[3] == 1


def test_no_per_gpu_job_limit_by_default_but_memory_margin_still_applies():
    g, _ = L.choose_gpu({0: 40000, 1: 45000}, {0: 1, 1: 1}, {}, need_gb=8)                    # both GPUs carry a job of mine: still allowed
    assert g == 1                                                                              # ties broken by more free memory
    g, _ = L.choose_gpu({0: 40000, 1: 45000}, {0: 0, 1: 2}, {}, need_gb=8)
    assert g == 0                                                                              # load is spread: fewer of my jobs wins over more free memory
    g, why = L.choose_gpu({0: 9000}, {0: 3}, {}, need_gb=8)                                    # 8.8 GB free < 8 + 4 margin
    assert g is None and "free" in why[0]


def test_an_explicit_limit_can_still_be_set():
    g, why = L.choose_gpu({0: 40000, 1: 45000}, {0: 1, 1: 1}, {}, need_gb=8, max_own=1)
    assert g is None and all("already carries" in w for w in why.values())
    g, _ = L.choose_gpu({0: 40000}, {0: 1}, {}, need_gb=8, max_own=2)
    assert g == 0


def test_memory_margin_and_exclusive_and_preference():
    assert L.choose_gpu({0: 12000}, {0: 0}, {}, need_gb=8, margin_gb=4)[0] is None    # 11.7 GB free < 12 needed
    assert L.choose_gpu({0: 13000}, {0: 0}, {}, need_gb=8, margin_gb=4)[0] == 0
    g, why = L.choose_gpu({0: 40000}, {0: 0}, {0: 2}, need_gb=8, require_exclusive=True)
    assert g is None and "external" in why[0]
    g, _ = L.choose_gpu({0: 30000, 1: 20000}, {0: 0, 1: 0}, {0: 3, 1: 0}, need_gb=8)   # fewer external processes wins over more free memory
    assert g == 1
    assert L.choose_gpu({0: 40000, 1: 40000}, {0: 0, 1: 0}, {}, need_gb=8, only=1)[0] == 1


def test_no_gpu_means_no_launch(monkeypatch, capsys):
    monkeypatch.setattr(L, "gpus", lambda: {0: 9000})
    monkeypatch.setattr(L, "my_jobs", lambda: [(1, "/e/bin/python /e/bin/cdbench train --model a --dataset dsifn --device cuda:0")])
    monkeypatch.setattr(L, "gpu_processes", lambda: {0: [(1, True)]})
    monkeypatch.setattr(L, "duplicate", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["launch_training.py", "--model", "egrcnn", "--dataset", "dsifn", "--need-gb", "8"])
    called = []
    monkeypatch.setattr(L.subprocess, "run", lambda *a, **k: called.append(a) or None)
    assert L.main() == 4
    out = capsys.readouterr().out
    assert "NO_SAFE_GPU" in out and "free" in out and not called                # nothing was started (no tmux call)
