# EGRCNN integration report

Status in registry: **UNVERIFIED** (set by hand only to UNVERIFIED; READY can only come from `scripts/apply_smoke_status.py`).

## Source
* Repo: https://github.com/luting-hnu/EGRCNN @ `b5eac99167423e04c12d479c01fc89f6a546f5ce`, cloned at `third_party/src_edge/EGRCNN` (gitignored, unmodified; `git status` clean).
* License: no LICENSE file in the repository -> `UNVERIFIED`.
* Paper (from the README only, not independently checked): "Edge-Guided Recurrent Convolutional Neural Network for Multi-temporal Remote Sensing Image Building Change Detection", Bai, Fu, Lu, Li, IEEE TGRS vol. 60, Art. 5610613, 2022, doi 10.1109/TGRS.2021.3106697.
* Datasets named by the README: LEVIR-CD, WHU (building), pre-cropped to 256x256.
* Pretrained weights: none required (trained from scratch, no backbone). The README links a Google-Drive checkpoint for test.py; not needed, not downloaded.

## Verified architecture (model/UNet_mtask.py, model/mlstm.py)
* Input `[2, B, 3, H, W]` (T1, T2 stacked on dim 0). `U_Net(img_ch=3, output_ch=2, patch_size=256)`.
* Encoder: 5 stages (conv_block 16/32/64/128/256, maxpool between stages). After each stage a ConvLSTM (peephole, hidden = stage channels, 2 steps, one layer, dropout 0.7 in train) is run over the sequence (T1 features, T2 features). Stage output = ConvLSTM hidden at step 2 multiplied by |feat_T1 - feat_T2|. The T1/T2 feature pair `xout` is passed to the next stage.
* ConvLSTM peephole weights `Wci/Wcf/Wco` have fixed spatial size `[1,C,patch/2^k,patch/2^k]`, so the input size is tied to the `patch_size` given at build time (adapter takes it from `training.input_size`; square, multiple of 16).
* Decoder U-Net with skip concat; deep-supervision 1x1 heads d6 (H/16, x16 bilinear), d5 (H/8, x8), d4 (H/4, x4).
* Edge heads: `d3_edge1 = Conv1x1(d3)` (H/2) -> upsampled x2 = `d3_edge`; BN+ReLU(d3_edge1) is concatenated with d3 and a 1x1 conv gives `d3_out` (x2 upsample). Same at full resolution: `d2_edge = Conv1x1(d2)`, BN+ReLU(d2_edge) (the **same** `Conv_1x1_3_edge_` BN module, shared) concat d2 -> `d2_out`.
* Returns 7 maps `(d6_out, d5_out, d4_out, d3_out, d2_out, d3_edge, d2_edge)`, each `[B,2,H,W]` class logits (2 channels: unchanged, changed).
* 15,726,554 parameters at 256x256 (smoke `params` step).

## Losses (UNet_mloss_train.py + train.py), reproduced exactly
```
FocalLoss(gamma=2.0, alpha=0.25)   # losses.py, imported from upstream; alpha -> tensor([0.25, 0.75]) for [bg, change]
loss_seg  = F(d2_out) + F(d3_out) + F(d4_out) + F(d5_out) + F(d6_out)          (equal weights)
loss_edge = 10 * ( MSE(softmax(d2_edge,1), onehot(edge)) + MSE(softmax(d3_edge,1), onehot(edge)) )   # nn.MSELoss over both channels
loss      = loss_seg + loss_edge
```
`onehot(edge) = cat(1 - edge, edge)` (float). Adapter `compute_loss` returns `total, seg, edge, edge_mse_d2, edge_mse_d3, seg_d2..seg_d6`.
Optimiser/schedule (native): Adam lr 1e-4 x num_gpu, batch 12 x num_gpu, ReduceLROnPlateau(max val-F1, patience 15), 100 epochs, seed 20; train augmentation Resize/CenterCrop 256, RandomGrayscale 0.2, ColorJitter(brightness .5, contrast .5); inputs in [0,1] with no mean/std normalisation. Not transcribed into `configs/training/original_protocols/`.

## Edge target construction
`generate edges.py`: for each label png, `cv2.imread(label)` (3-channel) -> `cv2.Canny(img, 50, 150)` -> saved as 0/255 png. Expressed as
`edge_targets: {method: canny, canny_low: 50, canny_high: 150}` (EdgeSpec canny: `cv2.Canny(mask*255, 50, 150)`, 1-px contour, no thickening). Verified on a synthetic mask that EdgeSpec output equals upstream's 3-channel Canny exactly. Fully expressible; deviation only that the framework builds the edge from the already-resized/augmented mask rather than from the original-resolution label (identical for 256x256 inputs without resize). Upstream inconsistency: the script writes to `train/edge/` but README/dataset class read `label_edge/`.
Edge targets are only built for train/val splits (engine rule); test never gets them.

## Inference path
Final prediction = `d2_out` (test.py and the val metric use `argmax(d2_out)`). `output_kind = logits2` -> `z_changed - z_unchanged` ([B,1,H,W]); `argmax == (logit > 0)` verified. The edge head is **part of the inference path** (d2_edge -> BN/ReLU -> concat -> 1x1 conv -> d2_out), so all components are kept at inference. `get_edge_logits` returns `d2_edge[:,1]-d2_edge[:,0]` (full-resolution edge map; test.py exports the same) for diagnostics only; it is never used as the change prediction. d3..d6 outputs and d3_edge are train-time deep-supervision only (d3 features still feed d2). `native_threshold = 0.5` (argmax).

## Deviations from upstream (all flagged)
1. **Device shim**: upstream ConvLSTM hard-codes `.cuda()` (`init_hidden`, `forward`), which breaks CPU use and any non-default device. The adapter re-binds `ConvLSTMCell.init_hidden` and `ConvLSTM.forward` on its privately-imported module copy with identical code except tensors are created on the input device. Clone on disk untouched. Verified equivalence on GPU (scratch script, same weights, 256x256, batch 2): max abs difference of all 7 outputs = 0.0 in eval mode and 0.0 in train mode with seeded dropout.
2. Input normalisation: engine applies ImageNet mean/std; upstream feeds [0,1]. Not changed (shared engine).
3. Output: 2-channel logits converted to one logit by `output_kind=logits2` (equivalent to softmax prob, argmax).
4. The standardized engine protocol uses AdamW / cosine / 200 epochs; the adapter nevertheless always uses the upstream loss (native optimiser/schedule not applied).
5. `smoke_model.py` calls `compute_loss(out, y, cfg)` without `edge=`; the adapter then builds the identical Canny(50,150) target from the mask (`_edge_from_target`). The engine always passes `edge=` (smoke `engine_run` goes through that path). Tested equal (test_fallback_edge_matches_explicit_edge).
6. Upstream quirks preserved: BN shared by both edge branches; the shared BN's running stats are updated by both.
7. `third_party/sources.lock.yaml` (shared file) was not edited; EGRCNN's lock entry there refers to the legacy clone, not `src_edge`.

## Commands and results
* Loss/forward equivalence script (scratchpad, CUDA_VISIBLE_DEVICES=2): literal upstream loss `6.755004405975342` == adapter total `6.755004405975342`; fallback-edge total identical.
* `CUDA_VISIBLE_DEVICES= python -m pytest tests/unit/test_adapter_egrcnn.py` (CPU): 5 passed (first run: 4 passed, 1 failed because the edge-fusion probe was too weak for untrained weights; test fixed and re-run, 5 passed).
* `CUDA_VISIBLE_DEVICES=2 python scripts/smoke_all.py --only egrcnn --device cuda:0` -> `audit/reports/smoke/egrcnn.json`: all steps ok, re-run after the final YAML edit also ALL OK (instantiate, forward_256, output_shape [2,1,256,256], logits_finite, backward, nonzero_grads 187/187, train_step, checkpoint_roundtrip, params, engine_run). The synthetic 1-epoch engine run has test F1 0.068; this verifies plumbing only, not performance.
* No benchmark results exist for this adapter. Status remains UNVERIFIED until `apply_smoke_status.py` promotes it.

## Packages installed
None.

## Blockers
None for the adapter. Open items: LICENSE missing upstream; native-protocol YAML not transcribed; paper metadata unverified beyond README; reproduction of the paper's numbers not attempted.
