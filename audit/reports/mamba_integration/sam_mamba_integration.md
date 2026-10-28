# SAM-Mamba integration into `cdbench`

Status of the model entry: **UNVERIFIED** (adapter exists and passes the strict smoke suite; never set to READY by hand; real-data checks are
2-batch smoke runs only, no accuracy claim). Companion of the investigation `sam_mamba.md` (read first). Upstream: https://github.com/lytwxyyyds/Sam-Mamba
@ `3b23b6b0ba2ea1fec61106f8db68d37c14303a0f` (MIT), clone `third_party/src_mamba/Sam-Mamba` (never modified; `git status` clean at the end).
Logs of every command quoted below: `audit/reports/mamba_integration/sam_mamba_integration_logs/`.

## 1. Files

| file | role |
|---|---|
| `src/cdbench/adapters/sam_mamba.py` | `SAMMambaAdapter` (+ `verify_sam2_checkpoint`, `verify_trunk_identity`, `apply_unified_diff`) |
| `configs/models/foundation/sam_mamba_hiera_base.yaml` | model entry (UNVERIFIED, env `cdbench-mamba`, source/paper/weights/native_protocol, `decoder_pretrained: null`) |
| `configs/training/original_protocols/sam_mamba_hiera_base.yaml` | native recipe (`--protocol native`), transcribed from `train.py` |
| `third_party/patches/sam_mamba_cdnet_paths.diff`, `sam_mamba_cddecoder_device.diff`, `third_party/patches/README.md` | the two reviewed in-memory patches, every hunk explained |
| `third_party/src_mamba/sam2_upstream` | pinned facebookresearch/sam2 clone @ `0c5f8c54321b08c451d7680e12892f8017f819ca` (git-ignored by `.gitignore:26 third_party/src_mamba/`, verified with `git check-ignore`) |
| `tests/unit/test_adapter_sam_mamba.py` | 15 tests (see section 8) |

No shared file (engine, registry, `.gitignore`, `sources.lock.yaml`, other adapters/configs) was edited. The `sources.lock.yaml` text to add is in section 11.

## 2. Architecture fidelity (what is the ORIGINAL model and what is imported)

Imported from the untouched clone, not re-implemented: `models.CDNet.CDMain` (frozen SAM2 Hiera-B+ trunk, 24 `Adapter`-wrapped blocks, `CDDecoder` with
12 `VSSBlock(128)` + SAM2 `PromptEncoder` + `FD_FEM`, `main_clf`), `models/vmamba.py`, `models/csm_triton.py`, `configs/config.py` + `configs/vssm.yaml`
(the adapter calls the upstream `get_config` and passes exactly the kwargs of `train.py:Trainer.__init__`, minus `pretrained`), and
`utils_func/lovasz_loss.py:lovasz_softmax` (loaded by path under a private module name). Output: logits `[B,2,H,W]`, class 1 = changed.

Measured on the built model (`audit/.../sam_mamba_integration_logs/count.log`):

| group | parameters |
|---|---|
| frozen SAM2 trunk (298 tensors) | 68,675,712 |
| 24 adapters (96 tensors) | 648,688 |
| decoder (incl. prompt encoder, 1,804 params) | 19,695,388 |
| `main_clf` | 258 |
| **total** (`model.parameters()`) | **89,020,046** |
| **trainable** (adapters + decoder + head) | **20,344,334** |

Comparison with the investigation's "89.0 M / 20.3 M": identical, only rounded (89.02 M / 20.34 M; encoder 69.32 M, decoder 19.70 M). Buffers are NOT in these
numbers (4,814 elements, of which 64 in the prompt encoder; `state_dict` numel 89,024,860). Of the 20.34 M trainable parameters, 766,976 (the three `st_block_3`
of `Dec_module`, never called upstream) receive no gradient, and a further set of FD_FEM / FAFFM / prompt-encoder point-embedding tensors get none or exactly
zero gradient (about 140 of 622 trainable tensors on random input, see `zero_grad.log`); this is upstream behaviour, reproduced.

Decoder initialisation: **random**. The original never loads VSSM/ChangeMamba weights (`CDMain(pretrained=...)` is silently dropped); the adapter keeps this and
exposes `decoder_pretrained: null` in the YAML, documented as unsupported (`NotImplementedError` for any other value; `load_pretrained` is strict, so a
VSSM/ChangeMamba/SAM2 file is rejected by its keys).

## 3. What changed versus upstream and why

| # | change | numerics / architecture impact |
|---|---|---|
| 1 | `sam2` is imported from the pinned upstream clone instead of the incomplete vendored copy | none for the executed path (see 3.1) |
| 2 | Hydra is initialised explicitly (`hydra.initialize_config_dir(<clone>/sam2_configs, version_base="1.2")` as a context manager) | none; replaces the missing initialisation (upstream `sam2/__init__.py` would init Hydra globally on import and is skipped via a namespace stub) |
| 3 | patch `sam_mamba_cdnet_paths.diff`: two Windows literals -> arguments; `build_sam2(..., device="cpu")` | none (build on CPU, engine does `.to(device)`) |
| 4 | patch `sam_mamba_cddecoder_device.diff`: 4 x `torch.empty(...).cuda()` -> `device=pre_feat.device`; `cuda if available` -> `change_map.device` | none: same dtype (float32), buffers fully overwritten before use |
| 5 | forward under `autocast(enabled=False)` with `.float()` inputs | upstream trains fp32; the selective-scan kernel is not validated for bf16/fp16 |
| 6 | SAM2 checkpoint verified (size + sha256) before load; 298 trunk tensors compared bit-for-bit afterwards | strictness only |
| 7 | targets `[B,1,H,W]` float -> `[B,H,W]` long; engine inputs are ImageNet-normalised `[B,3,H,W]` | none: upstream mean/std 123.675/116.28/103.53 and 58.395/57.12/57.375 on 0..255 are exactly 0.485/0.456/0.406 and 0.229/0.224/0.225 on 0..1 |
| 8 | optimiser built by the engine from `get_optimizer_groups` (trainable parameters only) | identical to upstream: upstream passes all parameters to AdamW but frozen ones never receive a gradient, so AdamW skips them |

### 3.1 The `sam2` package (item 1)

Determination of the vendored copy's origin (`git hash-object` of every vendored `sam2/**/*.py` and `sam2_configs/*.yaml` against all blobs of the
upstream history): 17 of 19 `.py` files and all 5 config files are **byte-identical to facebookresearch/sam2 commit `0c5f8c5`** ("Initial commit", 2024-07-29;
layout `sam2/` + top-level `sam2_configs/`). Two files differ: `sam2/modeling/memory_attention.py` (author reformat + changed `self_attn` call signature) and
`sam2/modeling/sam/transformer.py` (three custom flags `USE_FLASH_ATTN/MATH_KERNEL_ON/OLD_GPU` inserted). Both belong to modules `CDMain` deletes right after
`build_sam2` (`memory_attention`, `sam_mask_decoder`) and are never executed; test `test_vendored_sam2_equals_pinned_upstream_except_unused_files` pins exactly this
set. Missing from the vendored copy (and present at `0c5f8c5`): `sam2/utils/{misc,amg,transforms}.py`, `sam2/__init__.py`. The upstream clone is therefore
used as the `sam2` package: privately (`sys.modules['sam2']` namespace stub pointing at `third_party/src_mamba/sam2_upstream/sam2`; removed again after the build, nothing is
installed into site-packages). The clone is a normal `git clone` + `git checkout --detach 0c5f8c5`, and the executed files are sha256-pinned in the adapter
(`SAM2_FILE_SHA256`; `sam2/utils/misc.py` = `2ca91323...cbd2`, the same file the investigation shimmed from scratch). Why not `pip install`: upstream `sam2` at that
commit would put a second `sam2`/`sam2_configs` into site-packages whose `__init__` initialises Hydra globally; a private import keeps the env clean and the pin explicit.

The config (`sam2_hiera_b+.yaml`) is read from the Sam-Mamba clone's own `sam2_configs/` (sha256 pinned; byte-identical to the upstream one).

### 3.2 In-memory patches

`apply_unified_diff` (strict, no fuzz) is applied to the text of `models/CDNet.py` and `models/CDDecoder.py` by a `sys.meta_path` finder active only while the
model is built (`_sam_mamba_namespace`); `__file__` still points at the clone and the clone on disk is never written (`sys.dont_write_bytecode` is set, because the
clone tracks `__pycache__` files). Pre-image and post-image sha256 of each file are enforced; any mismatch raises. Hunk-by-hunk explanation: `third_party/patches/README.md`.

### 3.3 The decoder's CPU/OpenCV round trip

`CDDecoder.forward` copies the coarse change map to the CPU, runs `cv2.findContours` per sample and builds bounding boxes that go to the `PromptEncoder`.
This is reproduced untouched (it is device-safe already: `.detach().cpu().numpy()`, the box tensors follow the patched `device`). It cannot influence the output:
the loop overwrites both embeddings each iteration, only the dense embedding survives and it is computed from the whole-batch mask alone (test
`test_prompt_encoder_dense_embedding_does_not_depend_on_boxes` proves `dense(boxes=None) == dense(boxes=[...]) == dense(boxes=[])`). Cost: one GPU->CPU sync and
`B` OpenCV calls per forward (visible in the throughput below), and the dummy `torch.randn(1,3,256,256)` that consumes global CPU RNG. Kept for fidelity; removing it
would be a (numerically neutral) optimisation that is not part of this integration.

## 4. SAM2 checkpoint handling

`pretrained/cache/sam2_hiera_base_plus.pt`: 323,493,298 bytes, sha256 `d0bb7f236400a49669ffdd1be617959a8b1d1065081789d7bbff88eded3a8071` (official release
`https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt`). Before `build_sam2` loads it (strictly, all 612 tensors, as upstream) the
adapter checks size and sha256 and refuses on mismatch; a missing file raises `FileNotFoundError` with the official URL and expected hash and nothing is downloaded
(`test_missing_checkpoint_raises_with_official_url_and_hash`, `test_wrong_size_or_hash_is_refused`). After the build, `verify_trunk_identity` re-reads the checkpoint
(`weights_only=True`), maps `image_encoder.trunk.blocks.N.X` -> `encoder_sam.blocks.N.block.X`, and requires **298/298 tensors bit-identical** (dtype, shape, `torch.equal`),
exactly 96 further (adapter) tensors, nothing unaccounted for, trunk `requires_grad=False`, adapters `True`; otherwise `RuntimeError`. The verified hash, size and URL are
written into `model_info.json` (`get_model_metadata()['sam2_checkpoint']`), together with source/sam2 commits and patch hashes (seen in the scratch run's `model_info.json`).

## 5. Dataset handling

Nothing in the adapter touches upstream's `data_cd`/`make_data_loader`; all four datasets go through the shared manifests and `ChangeDetectionDataset`. Upstream's
rejection of the dataset name `'SYSU'` (`make_data_loader` accepts only names containing `SYSU2`, `LEVIR-CD+`, `LEVIR+`) therefore does not matter: that function is never imported,
and the framework's names (`sysu`, `whu`, `dsifn`, `levir_plus_v2`) are only manifest keys. Image size: native 256 (random crops upstream); the engine feeds 256x256 resizes
(512 also runs per the investigation; sizes must be multiples of 32).

## 6. Objective and optimiser; standardized vs native

* Loss (`compute_loss`): `F.cross_entropy(logits, y, ignore_index=255) + 0.75 * lovasz_softmax(softmax(logits,1), y, ignore=255)` with `y` = `target.squeeze(1).long()`;
  the Lovasz function is the upstream file (sha256-pinned) loaded by path; returns `total`, `ce`, `lovasz`. Test `test_loss_equals_upstream_ce_plus_075_lovasz_on_fixed_input`
  compares against an independent import of the upstream file on a fixed input, with and without 255-ignored pixels.
* Optimiser: `get_optimizer_groups` returns one group of the 20.34 M trainable parameters only; the frozen trunk never reaches the optimiser
  (`test_params_shapes_frozen_encoder_gradients_and_optimizer` builds the optimiser through `engine.trainer.build_optimizer` and checks the groups).
* **Standardized protocol** (default, `configs/training/default_200epochs.yaml`): AdamW lr 1e-4, **weight decay 0.01**, cosine, batch 8, 200 epochs, bce_dice is NOT used (the adapter's
  own loss is). The model YAML only sets `training.mixed_precision: off`. Differences to native: wd 0.01 vs 5e-4, cosine vs constant lr.
* **Native protocol** (`--protocol native` -> `configs/training/original_protocols/sam_mamba_hiera_base.yaml`): AdamW lr 1e-4, wd 5e-4, constant lr, batch 8 (`train.sh`; `train.py` default 4), fp32,
  `threshold_source: native` (argmax == 0.5). Upstream has no epoch concept (`--max_iters` counts samples, about 40,000 steps with `train.sh`), uses its own class-balanced crop augmentation and
  validates every 500 steps on the TEST split; the engine uses its shared augmentation, validates per epoch on the validation split and keeps 200 epochs as a length mapping. These residual
  differences are listed in the YAML header.

## 7. No test-set model selection; metrics

Model selection is the engine's (`best.pth` = max validation F1, threshold from validation; test touched once at the end). The adapter imports no upstream `train.py`, `test.py`, `Evaluator`
(`utils_func/metrics.py`), `make_data_loader` or `ChangeDetectionDatset`; `test_adapter_has_no_upstream_train_test_evaluator_imports` parses the adapter's AST and fails if any such import,
dynamic import or name appears (only `models.CDNet`, `configs.config`, `utils_func/lovasz_loss.py` are loaded). All reported numbers come from `cdbench.metrics` through the engine.

## 8. Tests (`tests/unit/test_adapter_sam_mamba.py`)

Skipped when the clones, the `cdbench-mamba` dependencies, CUDA or the verified checkpoint are missing. Coverage: pinned sources + patch pre/post hashes; strict diff applier;
vendored-vs-upstream sam2 identity; prompt-encoder independence from boxes; missing/wrong checkpoint refusal; verified hash in metadata; `decoder_pretrained` unsupported;
no upstream selection/evaluator imports; loss equality; **298 trunk tensors loaded identically and only `sam2_hiera_base_plus.pt` is ever `torch.load`-ed during a build (no VSSM/ChangeMamba weights;
decoder differs between seeds, trunk identical)**; `load_pretrained` rejects a VSSM-like file; the identity check detects a 1e-6 corruption; params 89.0 M / 20.3 M; trunk requires_grad False and
not in the optimiser; **frozen trunk bit-identical after an optimiser step**, all 96 adapter tensors receive non-zero gradients and move, decoder + head receive gradients and move, the 60 `st_block_3` tensors
of `dec2-4` get none; output `[B,2,H,W]` -> `logits2` -> `[B,1,H,W]`; state-dict save/reload equality including the frozen trunk.

Observed (this session):
* `CUDA_VISIBLE_DEVICES=2 /marc-home/dinethp/miniforge3/envs/cdbench-mamba/bin/python -m pytest tests/unit/test_adapter_sam_mamba.py -v` -> **15 passed in 262 s** (`sam_mamba_integration_logs/pytest_mamba_env.log`).
* Same file under the base `cdbench` env (no hydra/CUDA kernels) -> 6 passed, 9 skipped (graceful skip; `pytest_base_env.log`).
* Earlier iterations of the same file failed twice for test-side reasons (a `__main__` demo containing the Windows literal in the patched CDDecoder text; an over-strict count of
  unused decoder tensors: 60, not 54, because `Dec_last` does use `st_block_3`) and once because the test itself rewrote a tracked `.pyc` in the clone (see section 10); all fixed in the test, none in the adapter.

## 9. Verification runs (every command and its observed outcome)

All GPU runs used `CUDA_VISIBLE_DEVICES=2` (RTX 6000 Ada, shared; other jobs were running), env `cdbench-mamba`.

**A. Phase 3 strict smoke** -- `CUDA_VISIBLE_DEVICES=2 /marc-home/dinethp/miniforge3/envs/cdbench/bin/python scripts/smoke_all.py --only sam_mamba_hiera_base --device cuda:0 --timeout 3000`
-> `sam_mamba_hiera_base ALL OK (436s)` (`smoke_all.log`, JSON `audit/reports/smoke/sam_mamba_hiera_base.json`, copy in the logs dir). Steps, all `ok: true`:

| step | observed |
|---|---|
| instantiate | ok (204 s: cold NFS import of torch/timm/torchvision; ~15 s warm) |
| forward_256 | ok (2.4 s) |
| output_shape | `[2,1,256,256]` |
| logits_finite | ok |
| backward | ok, loss 1.2107 |
| nonzero_grads | 476 of 622 trainable tensors non-zero (rest: upstream never-used/zero-gradient tensors, section 2) |
| train_step | ok (loss after 2.4924) |
| checkpoint_roundtrip | max abs diff 0.0 |
| params | 89,020,046 |
| engine_run | ok: 2 epochs, validation threshold selection each epoch, `best.pth` == max val F1 (`best_is_max_val_f1: true`), `latest.pth` removed after success, `best.pth` present, final test F1 0.0266 (synthetic random data, meaningless), **BF1 recomputed from saved predictions == engine BF1 (0.01422)** |

**B. Resource profile** (`scripts/profile_model.py --model sam_mamba_hiera_base --device cuda:0 --size 256 --batch {1,2,8} --warmup 2 --repeats 5`, fp32, synthetic input; JSON in the logs dir):

| batch | inference peak mem | inference FPS | train-step peak mem | train img/s |
|---|---|---|---|---|
| 1 | 522.5 MB | 29.3 | 1709.8 MB | 7.7 |
| 2 | 691.7 MB | 32.2 | **3128.3 MB** | 11.3 |
| 8 | **1707.2 MB** | 46.4 | **10879.8 MB** | 19.8 |

Requested points: inference batch 1 = 522.5 MB, batch 8 = 1707.2 MB; train step batch 2 = 3128.3 MB, batch 8 = 10879.8 MB (peak `max_memory_allocated`; the train number includes AdamW state for the 20.3 M trainable parameters only).
Checkpoint size 340.0 MB (`state_dict` incl. the frozen trunk; `best.pth` additionally has the config/meta). GFLOPs N/A (fvcore `KeyError: Sigmoid()`). Few repeats were used because the GPU was shared, treat FPS as indicative only.

**C. Leaderboard registration** (scratch root `CDBENCH_EXPERIMENTS=/tmp/claude-3886/-marc-projects-hsi/cc242112-1016-4643-bd8c-35537c0a9939/scratchpad/exp_sammamba`,
script `leaderboard_check.py` as in `tests/integration/test_engine_e2e.py::test_leaderboard_groups_and_excludes_smoke`): a tiny **non-smoke** 2-epoch run (`execute_run`, synthetic 8/4/4 samples, 256 px, batch 2) completed
(`status completed`, best epoch 2, test F1 0.0849 on random data); `collect_runs(root)` returned the row (`categories: foundation,mamba`, `model_status: UNVERIFIED`, `params 89020046`, `peak_mem_mb 3128`),
`build_leaderboard` produced one table `synth | synth_v1 | standardized | BF1_EUCLID_TOL2_GLOBAL_V1` with the model; `model_info.json` of the run contains the SAM2 sha256/size/URL, both commits and the patch hashes (`leaderboard_check.log`).

**D. Real-data short checks** -- `cdbench train --model sam_mamba_hiera_base --dataset <d> --epochs 1 --smoke-batches 2 --device cuda:0 --allow-unready --workers 2` (base-env `python -m cdbench`, which dispatched to `cdbench-mamba`;
`CDBENCH_EXPERIMENTS` = scratch `exp_real`; `--allow-unready` because the model is UNVERIFIED). `--smoke-batches 2` limits train, validation AND test to 2 batches and marks the run smoke (never ranked), so the numbers are not results.

| dataset | manifest / audit | outcome |
|---|---|---|
| dsifn (`dsifn_3600_340_48_resize256`) | audit FAIL (documented leakage) -> `--allow-known-leakage` added | **ran**, exit 0, status completed, 3600 train / 340 val samples, run flagged `known_leakage: true`, smoke test F1 0.3457 on 16 test samples |
| levir_plus_v2 (`levir_plus_source_split_v1_val20_dedup`) | audit WARN | **ran**, exit 0, completed, 8176 train / 2016 val, smoke test F1 0.2185 (16 samples) |
| sysu (`sysu_hf_mirror_12000_4000_4000`) | audit WARN (appeared during this session; an earlier look showed no `audit.json`) | **ran**, exit 0, completed, 12000 train / 4000 val, smoke test F1 0.1773 (16 samples) |
| whu (`whu_official_1260_val20_690_512to256`) | no manifest directory in this worktree | **blocked**, exit 1: `FileNotFoundError: ... datasets/manifests/whu/whu_official_1260_val20_690_512to256/split_manifest.json missing; run 'cdbench datasets prepare' first`. Dataset preparation was not attempted by me (dataset owner's step); `audit/logs/prepare_whu_official.log` (another agent) ends with `train: tile grid NOT verified ... refusing to crop change labels`, so the manifest does not exist yet |

**D2. Protocol resolution** (CPU, base env, `resolve_run_config`): standardized -> AdamW lr 1e-4, wd 0.01, cosine, batch 8, 200 epochs, `mixed_precision: off`; `protocol="native"` -> AdamW lr 1e-4, wd 5e-4, constant lr, `threshold_source: native`. The native protocol was resolved only; no native run was executed.

**E. Source integrity at the end**: `git -C third_party/src_mamba/Sam-Mamba status --short` empty, HEAD `3b23b6b0...`; `git -C third_party/src_mamba/sam2_upstream status --short` empty, HEAD `0c5f8c54...`.

**F. Dependency changes**: **none by me.** The `cdbench-mamba` env already had hydra-core 1.3.8, omegaconf 2.3.1 (+ antlr4-python3-runtime 4.9.3) from the investigation, plus yacs 0.1.8, fvcore, timm, einops, opencv. Nothing was pip-installed in this task; `sam2` is NOT installed (private import; justification in 3.1).
Downloads: none (the SAM2 checkpoint was already present). `git clone https://github.com/facebookresearch/sam2` -> `third_party/src_mamba/sam2_upstream` (first attempt dropped the connection, second succeeded), then `git checkout --detach 0c5f8c5`.

## 10. Remaining blockers / caveats

* Status stays UNVERIFIED: no accuracy reproduction (author checkpoints are Baidu-Pan only; no full training run was made, none was allowed here) and real-data checks were 2-batch smoke runs.
* GPU only (selective-scan kernel, `.cuda()`-free but CUDA-only kernel); fp32 forced; input sizes must be multiples of 32.
* Multi-GPU DDP is not supported as wired by the engine: the three `st_block_3` of `dec2-4` (and other tensors) never get gradients, so `DistributedDataParallel` without `find_unused_parameters` would raise.
* Memory: standardized batch 8 trains at about 10.9 GB peak (256 px); use `--batch-size 4` on a crowded GPU. Training throughput is limited by the per-forward CPU/OpenCV sync (3.3).
* BatchNorm in the decoder: batch 1 in train mode is problematic (investigation); the engine uses `drop_last` with batch 8.
* The first process start after a cold NFS cache needs minutes (importing torch/timm/torchvision from NFS: 205-230 s measured for `instantiate`); later builds take about 15 s.
* FLOPs: `scripts/profile_model.py` reports N/A (`fvcore` cannot trace the module: `KeyError: Sigmoid()`; the selective-scan CUDA op would not be counted anyway).
* WHU: no prepared manifest in this worktree (see section 9).
* The clone tracks `__pycache__` files; every import path used here disables bytecode writing. A test of mine once rewrote `utils_func/__pycache__/lovasz_loss.cpython-310.pyc` in the clone by accident (a direct `_load_file` call without the guard); it was restored with `git checkout -- <file>`, the test now sets `sys.dont_write_bytecode`, and the clone is clean (`git status` empty).

## 11. `third_party/sources.lock.yaml` entries (not applied; shared file)

```yaml
  Sam-Mamba:
    url: https://github.com/lytwxyyyds/Sam-Mamba
    commit: 3b23b6b0ba2ea1fec61106f8db68d37c14303a0f
    commit_note: full hash (git ls-remote HEAD == clone HEAD, 2026-10-28); detached HEAD, clean tree
    license: MIT (LICENSE, "Copyright (c) 2025 lytwxyyyds", sha256 33160f02c5f9311e46c3e0a123c603605cc2103b285a5abcd3ecd1a2ea3347b4)
    paper_as_stated_in_upstream_readme: "SAM-Mamba: A Two-Stage Change Detection Network Combining the Adapting Segment Anything and Mamba models"
    paper_verified: false
    local_clone: third_party/src_mamba/Sam-Mamba
    used_by:
    - sam_mamba_hiera_base
    integration_status: UNVERIFIED
    patches:
    - third_party/patches/sam_mamba_cdnet_paths.diff        # applied in memory; pre sha256 e5ab2681...a71
    - third_party/patches/sam_mamba_cddecoder_device.diff   # applied in memory; pre sha256 de18ed9e...a38a
    dependencies: "env cdbench-mamba plus pip-installed hydra-core 1.3.8, omegaconf 2.3.1 (antlr4-python3-runtime 4.9.3); SAM2 weight sam2_hiera_base_plus.pt sha256 d0bb7f236400a49669ffdd1be617959a8b1d1065081789d7bbff88eded3a8071 (official URL https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt); see audit/reports/mamba_integration/sam_mamba_integration.md"
    notes: "Frozen SAM2 Hiera-B+ trunk + adapters + randomly initialised VSSBlock decoder; no VSSM weights are ever loaded by upstream. Vendored sam2/ is incomplete; see sam2_upstream."
  sam2_upstream:
    url: https://github.com/facebookresearch/sam2
    commit: 0c5f8c54321b08c451d7680e12892f8017f819ca
    commit_note: "'Initial commit' (2024-07-29); the sam2/ vendored in Sam-Mamba is byte-identical to it except memory_attention.py and sam/transformer.py (unexecuted)"
    license: Apache-2.0 (LICENSE; LICENSE_cctorch for the unused connected-components op)
    paper_verified: false
    local_clone: third_party/src_mamba/sam2_upstream
    used_by:
    - sam_mamba_hiera_base
    integration_status: UNVERIFIED
    patches: []
    dependencies: hydra-core, omegaconf (see Sam-Mamba); imported privately, not pip-installed
    notes: "Imported through a sys.modules namespace stub; upstream sam2/__init__.py (global Hydra init) is not executed."
```
(`SAM-Mamba` can then be removed from `not_yet_pinned_candidates`.) Also `pretrained/registry.yaml` already lists `sam2_hiera_base_plus` with the same sha256 (`downloaded_verified`).
