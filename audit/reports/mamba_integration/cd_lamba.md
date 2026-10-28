# CD-Lamba integration report

Date of work: 2026-10-28. Status in `configs/models/mamba/cd_lamba.yaml`: `UNVERIFIED` (never set to READY by hand; promotion is
`scripts/apply_smoke_status.py` from `audit/reports/smoke/cd_lamba.json`).

## 1. Source

* Repo `https://github.com/xwmaxwma/rschange`, pinned **a3bc6ffc99d74c7a6a92a69f9471af2293dbff2a** (README HEAD at clone time), clone at
  `third_party/src_mamba/rschange`, `git checkout --detach`, `git status` clean (0 changes; also asserted by a unit test). `third_party/src_mamba/` appended to `.gitignore`.
  First `git clone` timed out mid-checkout on NFS (index empty); repaired with `git checkout --detach <sha>` + `git reset --hard <sha>` inside the fresh clone (no upstream content changed).
* Licence: **no LICENSE file** in the repo at that commit -> recorded as `UNVERIFIED`.
* The repo hosts many methods; only the CD-Lamba files are used: `configs/cdlamba.py`, `rscd/models/backbones/{cdlamba,cdloma,seaformer_vmanba}.py`,
  `rscd/models/backbones/lamba_util/*`, `rscd/models/decoderheads/detector.py`, `rscd/losses/loss_func.py` (+ `build_loss.py` only inside the unit test).
* Paper: title confirmed against the arXiv API for 2501.15455 ("CD-Lamba: Boosting Remote Sensing Change Detection via a Cross-Temporal Locally
  Adaptive State Space Model"). Venue/year JSTARS 2025 only from the upstream README news line; `verified: false` kept.

## 2. Verified architecture (read from source)

`myModel(backbone=cdlamba(channels=[64,128,192,256]), decoderhead=changedetector(in_channel=640))`
* Encoder: **SeaFormer-L** (not VMamba/VSSM), called per stage `backbone(x, i)` for i=0..3 on both images (shared weights). 
* Per stage: concat(fA,fB) -> 5 x `SS2D` (cdloma.py; cross-temporal, 4-scan, stages 0/1 use the locality "quad" scan with a score predictor + Gumbel top-k window choice, shifted windows for depth_num%5!=0) summed -> 1x1 conv + GroupNorm(32) -> split into (cdaA, cdaB); output difference `cdaA-cdaB`; next-stage input `fA+cdaA`, `fB+cdaB`. 20 SS2D blocks total.
* Multi-scale differences upsampled to stride 4 and concatenated (640 ch) -> `changedetector`: 2 x 1x1-MLP (GELU) + depthwise-separable 3x3 conv (BN+ReLU), x4 bilinear upsample -> `[B,2,H,W]` logits.
* 28,743,966 parameters (counted by the smoke run). Input H,W must be divisible by 32.
* Single output tensor: no deep supervision / auxiliary heads / edge heads.

## 3. Loss and training recipe (upstream `configs/cdlamba.py`, `train.py`)

* `myLoss(['FocalLoss','dice_loss'], weights [0.5,0.5])`, `FocalLoss(gamma=0, alpha=None)` (== plain CE on 2-class softmax), `dice_loss(eps=1e-7)` multi-class softmax dice.
  Adapter keeps both upstream classes (imported from `rscd/losses/loss_func.py`) and returns `{total, focal, dice}` with `total = 0.5*focal + 0.5*dice` (same accumulation order as `myLoss`).
  Upstream quirk preserved: `dice_loss` receives a `[B,H,W]` mask, so `dims=(0,)+range(2,3)=(0,2)` -> dice is averaged over (class, W) bins instead of per class. Not "fixed".
* Optimiser: SGD lr 0.01, momentum 0.9, wd 5e-4, no nesterov, single param group; scheduler Poly(power 0.9, max_epoch 200) stepped per epoch; 200 epochs; fp32; seed 1234.
* Batch size / augmentation (from `_base_` configs): LEVIR 8 (RandomSizeAndCrop 256), WHU 8, SYSU 8, DSIFN 4, CLCD 4; H/V flips p=0.5; no photometric aug.
* Selection upstream: top-3 by `val_change_f1` **and** top-3 by `test_change_f1` (test-set monitoring); the benchmark uses validation F1 only.
* Native protocol transcribed to `configs/training/original_protocols/cd_lamba.yaml` (+ `native_protocol` block in the model YAML). Remaining differences even there: engine steps poly per optimizer step (upstream per epoch); batch size 8 default (4 for DSIFN/CLCD via override); input size 256.
* Upstream reported metrics code (torchmetrics) is NOT used.

## 4. Normalisation

Upstream `A.Normalize()` defaults = ImageNet mean/std on 0..255 images, identical to what the engine feeds. No conversion in `forward`.

## 5. Pretrained weights

* Required by upstream (hard-coded `SeaFormer_L(pretrained=True)`, relative path `rscd/models/backbones/review_pretrain/SeaFormer_L_cls_79.9.pth.tar`, **not in the repo**).
* Source: official SeaFormer repo README (`fudan-zvg/SeaFormer`, `seaformer-cls/README.md`, SeaFormer-Large 224px 79.9 Acc@1) Google-Drive file id `1FYyCHV1deCs02ims2Y-NybAMlo_a5o2p`
  (`https://drive.google.com/file/d/1FYyCHV1deCs02ims2Y-NybAMlo_a5o2p/view`).
* Downloaded with curl (226,353,787 bytes) to `pretrained/cache/cd_lamba/SeaFormer_L_cls_79.9.pth.tar` (gitignored),
  **sha256 `dd37cdfab51a52b92f58f14c4dc34c8f39a349691a820a542cf5befb0d6c3c3c`**. Valid zip archive (`zipfile.testzip()` None).
  The Drive file name was not seen; identity with upstream's expected file rests on the official link + successful **strict** `load_state_dict(ck['state_dict'])` into upstream `SeaFormer_L`.
  The checkpoint pickles an `argparse.Namespace`; loaded with `weights_only=True` + `torch.serialization.safe_globals([argparse.Namespace])`.
* Model-YAML flag `encoder_pretrained: <path|null>`; missing file -> `FileNotFoundError` (never silent random init); `null` -> random init (unit tests use it).
* Not added to `pretrained/registry.yaml` (shared file); lead may add the entry above.

## 6. Dependencies (env `cdbench-mamba`)

Present: torch 2.6.0+cu124, mamba_ssm 2.2.4, selective_scan_cuda_oflex, triton 3.2.0, timm 1.0.30 (`timm.models.registry/layers` deprecation shims still import), einops 0.8.2, scipy 1.15.3, fvcore 0.1.5.
**Installed by me (pip, into cdbench-mamba; numpy kept at 1.26.4, opencv-python-headless untouched, `--no-deps` for mmcv-lite/mmengine):**
`mmcv-lite==2.2.0`, `mmengine==0.10.7` (upstream `from mmcv.cnn import ConvModule`), `addict==2.4.0`, `yapf==0.43.0`, `matplotlib==3.10.9`
(+ contourpy 1.3.2, cycler 0.12.1, fonttools 4.65.0, kiwisolver 1.5.1, pyparsing 3.3.3), `gdown==6.4.2` (+ beautifulsoup4 4.15.0, soupsieve 2.10, PySocks 1.7.1, platformdirs 4.12.4).
(`hydra-core`, `omegaconf`, `antlr4-python3-runtime` also appeared in the env during my session; not installed by me.)
Not needed: pytorch-lightning, torchmetrics, catalyst, albumentations (upstream train.py/datasets are not used). Upstream's pinned timm 0.6.7 / torch 2.0 are not required here.
GPU-only (Triton scans, `.cuda()` in upstream, selective-scan kernel). Import of the upstream model on cold NFS takes ~100-160 s.

## 7. Adapter (`src/cdbench/adapters/cdlamba.py`) and deviations

Upstream is imported untouched via stub packages for `rscd`, `rscd.models(.backbones/.decoderheads)`, `rscd.losses` (skipping the upstream `__init__.py`
files that import every other method), then removed from `sys.modules`; no `.pyc` is written into the clone. No patch files were needed (`third_party/patches/` unchanged).
Deviations (none changes architecture or loss values):
1. `SeaFormer_L(pretrained=True)` wrapped so the same strict state-dict load comes from `encoder_pretrained` (see 5).
2. `myModel` re-declared (8 lines, identical attribute names `backbone`, `decoderhead`) because `build_model.py` imports the whole toolbox.
3. Upstream sets `cudnn.benchmark=True`, `deterministic=True` at import; the engine's cudnn flags are restored after import.
4. `.cuda()` calls inside upstream model/loss run inside `torch.cuda.device(<tensor device>)`.
5. Logits cast to fp32 before the loss (upstream trains fp32); standardized protocol's default bf16 autocast still wraps the forward.
6. **Eval-mode forwards run under a fixed RNG seed** (`eval_noise_seed: 0`, `null` = upstream behaviour). Reason: upstream `my_gumbel_softmax` draws fresh Gumbel noise on every forward including inference, so the same checkpoint gave logits differing by 4e-3 between two evaluations (the first smoke run failed `checkpoint_roundtrip` for exactly this reason). Training forwards untouched.
Prediction: `output_kind = logits2` (z_change - z_nochange); `native_threshold = 0.5` (argmax rule).

Findings about upstream (not changed): (a) in a backward pass the `score_predictor` (Predictor) of the quad-scan SS2D blocks and several SeaFormer sub-modules (`smb5`, `trans3`, parts of `trans1/2`, the 1000-class `linear`) receive no gradient (hard Gumbel top-k one-hot is non-differentiable; stages unused by `forward(x, i)`); the smoke "nonzero_grads" check saw 541 of 760 trainable tensors with non-zero grad. (b) Per-sample Python loops over the batch in the quad scan make it slow; memory is modest (about 1.8 GB peak at batch 2, 256x256, fwd+bwd).

## 8. Metrics

`final_test.json` is written by `engine/tester.py` through `cdbench.metrics.MetricAccumulator` (shared evaluator; keys incl. f1, precision, recall, iou, oa, bf1, threshold). `grep -n -i "torchmetrics|f1|jaccard|precision|recall|confusion|iou" src/cdbench/adapters/cdlamba.py` finds no metric code in code lines; the adapter imports only upstream model classes and `loss_func.py` (loss only).
Smoke check `bf1_recomputed_from_saved_predictions` passed (0.042408567214586496 == engine value).

## 9. Commands run and observed outcomes

| # | Command (abridged) | Outcome |
|---|---|---|
| 1 | `git clone ...rschange` (100 s timeout) then `git checkout --detach a3bc6ff...` | clone completed but checkout interrupted (index empty); repaired as in section 1; final `git rev-parse HEAD` = a3bc6ff..., 0 modified files |
| 2 | dry-run `pip install mmcv-lite==2.2.0 mmengine gdown` | would have upgraded numpy to 2.2.6 -> NOT done that way |
| 3 | `pip install --no-deps mmcv-lite==2.2.0 mmengine==0.10.7`; `pip install addict yapf matplotlib gdown numpy==1.26.4` | success (INSTALL_DONE) |
| 4 | curl of the official Drive id | 226,353,787 bytes, zip valid, sha256 above |
| 5 | scratch build + fwd + loss + bwd with the weights (cdbench-mamba, GPU 2) | 1st try: `UnpicklingError` (argparse.Namespace under weights_only); fixed with safe_globals; 2nd: built (28.74 M params), out `[2,2,256,256]`, loss {total .642, focal .727, dice .557}, backward OK, `rscd` absent from `sys.modules` afterwards |
| 6 | `CUDA_VISIBLE_DEVICES=2 python scripts/smoke_all.py --only cd_lamba --device cuda:0 --timeout 3000` (cdbench python) run 1 | **FAILED: checkpoint_roundtrip** (max diff 4.0e-3 = Gumbel noise, section 7.6); all other steps OK |
| 7 | same command after adding `eval_noise_seed` | **`cd_lamba ALL OK (187s)`**; steps: instantiate 100 s, forward_256, output_shape [2,1,256,256], logits_finite, backward (loss 0.650), nonzero_grads (541/760), train_step, checkpoint_roundtrip (max_abs_diff 0.0), params 28,743,966, engine_run (2 epochs: validation each epoch, best == max val F1, latest.pth removed, best.pth kept, retest + BF1 from saved predictions OK). JSON: `audit/reports/smoke/cd_lamba.json` (device NVIDIA RTX 6000 Ada). Engine run used the real pretrained weights. |
| 8 | `pytest tests/unit/test_adapter_cdlamba.py` (cdbench-mamba python, CUDA_VISIBLE_DEVICES=1) | **5 passed in 124 s** (shape/logits, loss == upstream formula and == upstream `myLoss` from `build_loss.py`, FileNotFound on missing weights, clone untouched) |
| 9 | `resolve_run_config('cd_lamba', ds, protocol=...)` for dsifn, levir_plus_v2, sysu, whu | standardized: epochs=200 (bs 8, adamw 1e-4, cosine, amp auto) for all four; native: also resolves (epochs 200, sgd 0.01/0.9/5e-4, poly, amp off) for all four. protocol_ids as required (whu one is only a config id) |
| 10 | scratch script `<scratchpad>/nonsmoke_synth.py` (not in repo): 2-epoch NON-smoke run, synthetic 256x256 data, scratch experiments root (GPU 2) | `status completed, smoke False`; `best.pth` present, this run's `latest.pth` removed (`retention.finalized true, problems []`); `history.csv` (2 rows), `final_test.json`, `summary.json`, `run_manifest.json`, `config.yaml`, `per_image_test.csv` present; `collect_runs(<scratch root>)` returned 1 row (`cd_lamba`, `synth`) |

## 10. Real-data short checks (real CLI path)

Command shape: `python -m cdbench train --model cd_lamba --dataset <ds> --epochs 1 --smoke-batches 2 --device cuda:0 --workers 2 --set dataset.mask_encoding=0_255 [--allow-known-leakage]`,
`CDBENCH_EXPERIMENTS=<scratch>/exp_cdlamba`, `CUDA_VISIBLE_DEVICES=1`, standardized protocol (bf16 autocast "auto").
Two environment notes: (i) `cdbench train` only re-dispatches into the model env when `CONDA_DEFAULT_ENV` is set, so I ran the same CLI module with the `cdbench-mamba` python (`PYTHONPATH=src`, `CDBENCH_NO_DISPATCH=1`); using the base `cdbench` python gave `No module named 'mmcv'`.
(ii) **Framework issue (not mine, not edited):** without `--set dataset.mask_encoding=...` the real CLI path fails for every model with `KeyError: 'mask_encoding'` (`engine/trainer.py:66` and `engine/tester.py:36` read `cfg['dataset']['mask_encoding']`, but `configs/datasets/{dsifn,levir_plus_v2,sysu,whu}.yaml` do not define it; the manifest rows carry per-row encodings that override the default). First attempt hit this.

| dataset | outcome |
|---|---|
| dsifn (`dsifn_3600_340_48_resize256`, audit FAIL = known leakage) | **ran** with `--allow-known-leakage`: completed, smoke-flagged, known_leakage true, val F1 0.4644 (validation also truncated to 2 batches), test on 16 truncated samples F1 0.359 / BF1 0.120 (meaningless: 2 batches), latest.pth removed |
| levir_plus_v2 (`levir_plus_source_split_v1_val20_dedup`, audit WARN) | **ran**: completed, smoke-flagged, val F1 0.2759 (2 val batches), truncated test F1 0.2345 / BF1 0.138, latest.pth removed |
| sysu (`sysu_12000_4000_4000`) | **blocked**: `dataset 'sysu' not cleared for training: no audit on record for this manifest` (no `audit.json`; I did not run an audit, its val dir may be unreadable) |
| whu (`whu_official_1260_val20_690_512to256`) | **blocked**: `split_manifest.json missing; run 'cdbench datasets prepare' first` (not prepared yet) |

These runs are 2-batch plumbing checks (smoke runs are never ranked); no performance claim is made.

## 11. Files created/changed

* new: `src/cdbench/adapters/cdlamba.py`, `configs/training/original_protocols/cd_lamba.yaml`, `tests/unit/test_adapter_cdlamba.py`, this report, `audit/reports/smoke/cd_lamba.json` (written by smoke_all), `pretrained/cache/cd_lamba/SeaFormer_L_cls_79.9.pth.tar` (gitignored), clone `third_party/src_mamba/rschange` (gitignored).
* edited: `configs/models/mamba/cd_lamba.yaml` (placeholder replaced; status UNVERIFIED), `.gitignore` (one appended line), `third_party/sources.lock.yaml` (new `CD-Lamba` entry appended to the end of `sources:`; file re-validated with `yaml.safe_load`). The pre-existing `CD-Lamba` placeholder under `not_yet_pinned_candidates:` was left as is (lead may delete it).

## 12. Remaining blockers / caveats

* Status stays UNVERIFIED until the lead promotes from the smoke JSON.
* sysu needs an audit; whu needs its manifest; shared engine bug `mask_encoding` KeyError on the real CLI path (workaround `--set dataset.mask_encoding=0_255`).
* Licence of upstream unverified (no LICENSE file). SeaFormer weights licence not checked.
* Upstream inference is stochastic (Gumbel noise); the adapter seeds eval forwards by default - set `eval_noise_seed: null` to reproduce upstream behaviour exactly.
* Cold start of the model import is 100-160 s on this NFS; budget smoke timeouts accordingly.
* No 200-epoch run was made; no performance reproduction of the paper's numbers was attempted.
