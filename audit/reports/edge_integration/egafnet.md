# EGAFNet integration report

Status in `configs/models/edge_aware/egafnet.yaml`: **UNVERIFIED** (adapter exists, smoke suite passes on synthetic data; never promoted by hand to READY).

Upstream: https://github.com/wpeng0166/EGAFNet @ `40fdbd5b3ebebf48898450d42b5ad21251f5afe3` (TGRS 2026, DOI 10.1109/TGRS.2026.3690504 as stated by the README; not independently verified). Clone at `third_party/src_edge/EGAFNet`, no tracked file modified (only untracked `__pycache__` dirs from importing; imported from source). License: no LICENSE file; README says "released for academic research" -> recorded as UNVERIFIED.

## Files
- `src/cdbench/adapters/edge/egafnet.py`, `src/cdbench/adapters/edge/__init__.py` (adapter `EGAFNetAdapter`)
- `configs/models/edge_aware/egafnet.yaml`
- `tests/unit/test_adapter_egafnet.py`
- `audit/reports/smoke/egafnet.json` (written by smoke_all)

## Architecture (read from source)
`model/network_edge.py:Detectorv3` (imported unchanged, constructor args = option.py defaults as passed by `create_model_edge.get_model`):
- Backbone: ImageNet-pretrained MobileNetV2 (torchvision weights downloaded by upstream `load_state_dict_from_url`, hard-coded `pretrained=True`), 5 stages, channels [16,24,32,96,320]; shared between T1 and T2.
- Per-level feature adapters to 128 ch: `xijie1/xijie2` (ResidualFSASBlock, frequency-domain self-attention) for c2/c3, `yuyi3/yuyi4` (ResidualMultiBranchModule) for c4/c5.
- Bi-temporal fusion per level `FUSION0` (ConvMod big-kernel conv, DiSpAM spatial attention on |x1-x2|, Orthogonal_Channel_Attention) -> diff_p2..p5.
- `EARM` (model/block/edge.py): edge predictor `Fusion` (Haar DWT/IDWT spatial-frequency block, input diff_p2 and diff_p5) gives a 2-channel edge map `raw_edge_pred`; its 1-channel attention (conv+BN+sigmoid) is max-pooled to p3/p4/p5, each level is guided as `f*att + f`, then DSAM per level. (`EOL_Fusion_Block` is constructed but not called in forward.)
- Decoder: top-down `VerticalFusion` (focal modulation) p5->p4->p3->p2, 2-channel heads on p5/p4/p3/p2, final `GatedResidualUpHead` on fea_p2; all outputs bilinear-upsampled to input size.
- Output: tuple `(pred, pred_p2, pred_p3, pred_p4, pred_p5, edge_pred)`, each `[B,2,H,W]` class logits. 8,728,762 parameters (smoke `params` step).
- Edge features ARE used at inference (EARM is in the main path; upstream `Model.inference` returns `pred` from the same forward, argmax over 2 classes). Nothing is removed at inference; the edge head output is simply not the prediction.

## Loss (upstream `Model.forward` + `trainval_edge.py`)
FocalLoss(alpha=0.25 -> per-class [0.25,0.75], gamma=4; 2-class softmax, mean) and kornia `dice_loss`; both imported from upstream.
- focal = Focal(pred, y); dice = Dice(pred, y)
- p_k = 0.5*Focal(pred_pk, y) + Dice(pred_pk, y), k = 2..5
- edge = Focal(edge_pred, e) + Dice(edge_pred, e)
- **total = 0.5*focal + dice + p3 + p4 + p5 + 1.0*edge**. The p2 term is computed in upstream but NOT added to the total (verified in `trainval_edge.py`); reproduced as-is. Consequently `p2_head` (2 tensors) gets no gradient; also `self.project` is declared but never used in forward.
Adapter returns `total, semantic_focal, semantic_dice, deep_p3, deep_p4, deep_p5, edge` plus `deep_p2_not_in_total` (detached, diagnostic). The loss runs in fp32 with autocast disabled; YAML sets `training.mixed_precision: off` (upstream is fp32).

## Edge target
Upstream `edge_make.py`: `cv2.Sobel(label_0_255, CV_64F, ksize=3)` in x and y, `0.5|gx| + 0.5|gy|`, `convertScaleAbs`, threshold >20 -> 255. For a 0/255 mask every non-zero Sobel response is a multiple of 255, so the magnitude is >=127.5 whenever gx or gy is non-zero; the rule is exactly "gx != 0 or gy != 0". Expressed as `edge_targets: {method: sobel, sobel_ksize: 3, sobel_threshold: 0.0, dilate_edge: 0}` (EdgeSpec). Result: a 2-px band straddling the contour (checked on a square: one px outside + one px inside), no thickening. A unit test checks the upstream numpy/cv2 recipe equals `make_edge_target` bit-for-bit on 20 random masks incl. isolated pixels (passed).
Pipeline difference (flagged, not a model change): upstream builds the edge PNG offline from the original-resolution label, then resizes it nearest-neighbour and applies the geometric augmentation; cdbench builds it on the fly from the already resized/augmented mask. Identical for flips/rot90 and when native resolution == model input size; after resize or RandomResizedCrop the band is recomputed rather than interpolated. Upstream `edge_make.py` default generates train/test only (not val); cdbench never builds test edges.

## Inference path
`final_prediction = outputs[0]`, `output_kind = logits2` (z_changed - z_unchanged == softmax prob; threshold 0.5 equals upstream argmax). `get_edge_logits` returns `edge_pred[:,1]-edge_pred[:,0]` as `[B,1,H,W]` (diagnostic only, never the official prediction; unit test asserts it differs from the prediction logits). `load_pretrained` accepts upstream checkpoints (`['network']`, strict=False as upstream); the authors' released .pth files were NOT downloaded or evaluated.

## Upstream quirks handled in the adapter (no upstream edit)
1. `Orthogonal_Channel_Attention` (model/block/zjtd.py) builds a RANDOM Gram-Schmidt filter bank lazily on the first forward, fixing its spatial size to that input's size (later inputs are adaptively pooled), and stores it in a process-wide class-level cache; the bank is a `state_dict` buffer (`*.F_C_A.constant_filter`). A freshly built model therefore cannot load a checkpoint (strict load: unexpected keys) and a second model in the same process would share banks. The adapter clears the class cache and runs one no-grad eval warm-up forward at `training.input_size` inside `build_model`, so state_dicts round-trip strictly. Consequence: checkpoints are tied to the input size used at build time (e.g. SECOND native 512 needs input_size 512).
2. Fresh-model failures observed: 64x64 input fails (reflect padding 5 on 4x4 maps in DSAM); a first forward at 192x192 fails (`shape '[128, 6, 6]' is invalid`, Gram-Schmidt needs h*w to divide 128 or be >=128). 256 and 512 are the sizes the upstream README uses. A model warmed at 256 also runs 192x192 (pooled filters), which is what the unit test uses.
3. `mobilenet_v2(pretrained=True)` is hard-coded upstream; adapter flag `arch.imagenet_pretrained` (default true) swaps the factory in memory (no file edit) so tests run offline.
4. `scripts/smoke_model.py` calls `compute_loss` without `edge=`; the adapter then derives the edge from the mask with the same EdgeSpec. The engine always passes `edge=`.

## Deviations from upstream
None in the network or loss math. Differences: items above (edge target pipeline order, warm-up forward consuming RNG, loss in fp32 with autocast off, cdbench standardised optimiser/schedule unless a native protocol is transcribed). Native protocol (AdamW lr 5e-4, wd 5e-4, 100 epochs, warmup 20 epochs, batch 16, cosine per iteration with hard-coded 625 iters/epoch, seed 63, input 256/512/256) is recorded in the YAML but no `original_protocols/egafnet.yaml` was created.

## Commands run and outputs
- `pip install kornia==0.7.3 PyWavelets==1.4.1` into the cdbench env (succeeded; kornia-rs 0.2.0 pulled in). `thop` NOT installed (only used by upstream trainval profiling).
- `CUDA_VISIBLE_DEVICES= pytest tests/unit/test_adapter_egafnet.py` (CPU): **3 passed** (forward/backward/loss components/edge head, strict state_dict round-trip, edge recipe equivalence); runtime 412 s under shared-NFS contention.
- `CUDA_VISIBLE_DEVICES=2 python scripts/smoke_all.py --only egafnet --device cuda:0` -> `egafnet ALL OK (339s)` on RTX 6000 Ada. Steps all ok: instantiate, forward_256, output_shape [2,1,256,256], logits_finite, backward (loss 3.28), nonzero_grads (631 of 834 trainable tensors), train_step, checkpoint_roundtrip (max abs diff 0.0), params (8,728,762), engine_run (1 epoch on synthetic data, F1 0.064 = plumbing only, not a benchmark number).
- Ad-hoc check (bs 2, 256x256, CUDA): peak GPU memory ~1.7 GB; zero/None grads at init: p2_head 2, project 3, backbone 3, earm 87/197, each FUSION0 27/85 (causes for earm/FUSION0 not investigated; p2_head and project verified from code above). An earlier smoke run (before the warm-up/edge fallback fixes) failed on checkpoint_roundtrip/engine_run/backward; the numbers above are from the final run.

## Remaining blockers / open items
- Status stays UNVERIFIED: no real-dataset training or evaluation, no comparison with the authors' checkpoints or paper numbers.
- Licence unverified (academic-use statement only).
- Upstream ImageNet MobileNetV2 weights are fetched from download.pytorch.org into the user's torch hub cache at first build (not under pretrained/cache).
- Native-protocol config file for `--protocol native` not written (scheduler step count is dataset-specific upstream).
- Input sizes must satisfy the Gram-Schmidt/padding constraints above (256, 512 verified-compatible by upstream usage; only 256 exercised here).
