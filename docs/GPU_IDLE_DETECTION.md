# GPU idle detection and contamination monitoring

The benchmark shares its server with other researchers. A speed or memory figure measured while someone else used the GPU is not a
measurement of the model, so the benchmark (a) refuses to start on a GPU that is not idle, (b) watches the GPU throughout, and
(c) discards any trial that overlapped with another workload. Code: `src/cdbench/inference_benchmark/{gpu,guard}.py`.

**These are policy checks, not proof of exclusive access** (see section 7). Results are valid *under that policy*.

## 1. Telemetry

`pynvml` (NVML) when importable, otherwise `nvidia-smi -q -x` (documented fallback, no extra dependency; `-i <uuid>` per sample).
Both produce the same snapshot: UUID, index, name, GPU and memory-controller utilisation, memory used/total, temperature, power, SM and
memory clocks, throttle reasons, MIG state, and the lists of compute and graphics processes with their memory. The orchestrator
never initialises CUDA (a CUDA context on a shared GPU is itself a workload). The NVML path is covered by tests with an injected fake
module; the `nvidia-smi` path by tests against a representative XML document and has been exercised against the real tool.

`CUDA_VISIBLE_DEVICES` is respected: indices and UUID prefixes are mapped to NVML UUIDs (`--gpu N` is the CUDA index as torch would
see it); unsupported tokens (MIG ids) raise instead of guessing. Each worker is pinned with `CUDA_VISIBLE_DEVICES=<uuid>` so the
GPU that was checked is the GPU that is used; the UUID is recorded for every trial. Results from different GPU models are never
ranked together.

## 2. Idle qualification (evaluated before any model is initialised)

A GPU is eligible only if **all** hold (defaults in `IdlePolicy`, all configurable):

| check | default |
|---|---|
| no external compute process (any pid outside the benchmark's own process tree) | required |
| no unexplained device memory: `used - listed processes - allowance` | <= 256 MiB |
| display/driver allowance (graphics processes + reservation) | 512 MiB |
| GPU compute utilisation | < 5 % |
| memory-controller utilisation | < 5 % |
| process list available | required (fail closed) |
| MIG disabled | required |
| not locked by another `cdbench` benchmark | required |
| all of the above stable for | >= 60 s (sampled every 1 s) |

A GPU at **0 % utilisation that holds another user's CUDA context is busy**: the process and memory checks do not depend on
utilisation. Memory held by something the driver does not list is also busy. If the driver cannot list processes (containers,
missing permissions) the GPU does not qualify; only an explicit administrator assertion (`CDBENCH_GPU_EXCLUSIVE=1`, e.g. when the
job runs in an exclusive-process or MIG-isolated allocation) relaxes this.

## 3. Selection, waiting, locking

* `--gpu auto` samples every visible GPU each tick and takes the first that stays clean for the whole stability window; `--gpu N`
  considers only that device. A manual `--gpu` does not skip any check.
* **Default when busy**: report `GPU_BUSY` with per-GPU reasons, write `gpu_busy.json`, start nothing, exit 4.
* `--wait-for-idle`: poll every `--poll-interval` (30 s) until `--max-wait-minutes` (120); on timeout exit `GPU_BUSY`. Once eligible
  the full `--idle-stability` window (60 s) must still pass. There is no unbounded wait.
* **Cooperative lock**: atomic `flock` on `<lock dir>/<uuid>.lock` (`CDBENCH_GPU_LOCK_DIR`, default `/tmp/cdbench_gpu_locks`),
  taken when a GPU first looks clean and held for the whole session. It only prevents two `cdbench` benchmarks from choosing the same
  GPU; the kernel releases it if the holder dies, so a stale file never blocks anyone. Lock files are never deleted and other
  users' jobs are never touched, suspended or killed.

## 4. Monitoring during a trial

A monitor thread samples the selected GPU about once per second for the life of each worker and appends every sample to
`gpu_monitoring.csv` (time, phase, utilisation, memory, power, clocks, temperature, throttle reasons, external pids, unexplained
memory, own memory, flags). A trial is **CONTAMINATED** when, during the worker's *measuring* phase,

* a compute process outside the benchmark's process tree appears, or
* unexplained device memory exceeds the threshold on two consecutive samples, or
* the process list becomes unavailable, or the GPU disappears.

Utilisation is recorded but is not a contamination signal (the benchmark itself produces it). Hard throttling
(`hw_slowdown`, thermal, power brake, `sw_thermal_slowdown`) is recorded as a warning with the clock/temperature range; it does not by
itself invalidate a trial, because clocks legitimately vary - the variation is reported per trial.

Phases (`loading` / `measuring` / `done`) come from a one-word local file the worker writes (never inside a timed loop). Loading a
large model can take many minutes on this server; a stranger appearing during that import cannot change a timing that has not
started, so interference then is logged as diagnostics only (`interference_before_measurement`). The same applies after `done`.
An out-of-memory result is treated as contaminated if any external process was seen at any time.

On contamination: the worker is asked to stop at the next loop boundary (`SIGUSR1`; escalated to `SIGTERM` after 60 s), no new timed
trial starts, the trace and the worker's partial output are kept as diagnostics, the trial is excluded from every summary, ranking
and figure, and the record is stored with `status = CONTAMINATED` and the reasons. With `--wait-for-idle` the benchmark returns to
idle monitoring and repeats the trial as a new attempt (up to 2 retries); otherwise the session stops as incomplete (exit 5) and can
be resumed. Before every trial the GPU is re-checked (a 5 s window; the 60 s window is for session start).

## 5. Interruption

`SIGINT`/`SIGTERM` terminate the current worker, release the lock, mark the session `INTERRUPTED`, keep completed trials and write
the partial reports. `--resume` continues without re-running VALID trials.

## 6. Privacy

Stored files contain pids and memory sizes of other users' processes (needed to explain a rejection) but never their names or command
lines; `hardware_environment.json` stores only the number of compute processes seen at session start.

## 7. Limitations (read before citing a number)

1. **Sampling gap.** Another workload that starts and ends between two 1-second samples, or that is too short to be listed, is not seen.
2. **Time-of-check / time-of-use.** The GPU can be taken immediately after the last check; contamination is detected on the next
   sample and the trial discarded, but a strictly exclusive GPU cannot be guaranteed without scheduler support (exclusive-process
   compute mode, MIG, or a batch queue). If you can obtain that, set `CDBENCH_GPU_EXCLUSIVE=1` and record it in the paper.
3. **Hidden processes.** In containers or without permission the driver may not list other users' processes; the benchmark then fails
   closed (no listing -> not idle). Memory held by an unlisted process is caught only through the unexplained-memory rule.
4. **Non-GPU interference** (CPU contention, NFS, PCIe/NVLink sharing, host-side power or thermal limits) is not detected beyond
   the recorded clocks, power and temperature. The timed region keeps data off the host path, which limits but does not remove this.
5. **Cooperative lock** covers only `cdbench` benchmarks.
6. The NVML provider is not installed on the development server (`pynvml` absent in both conda environments); real measurements there
   use the `nvidia-smi` provider.
