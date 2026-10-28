# EGENet integration report

Status in registry: **UNVERIFIED** (set by hand to UNVERIFIED only; never READY).
Source: https://github.com/Jnmz/EGENet-IG24 @ 8164ea4f927260eb6b45bdd0e6fe9f896e7dc2a6, clone at `third_party/src_edge/EGENet-IG24` (not modified).
License: no LICENSE file in the clone, none stated in the README -> UNVERIFIED.
Paper: README title "Edge-Guided Enhancement Network for Building Change Detection of Remote Sensing Images with a Hybrid CNN-Transformer Architecture"; README says "see our paper at IGARSS" with link https://ieeexplore.ieee.org/document/10640690. Year/edition not stated in the README -> UNVERIFIED (not looked up).

Files: `src/cdbench/adapters/edge/egenet.py`, `configs/models/edge_aware/egenet.yaml`, `tests/unit/test_adapter_egenet.py`, this report, `audit/reports/smoke/egenet.json`. Pretrained file (gitignored): `pretrained/cache/resnet18-5c106cde.pth`.

## Architecture (read from source)
`main_cd.py --net_G EGENet` -> `models/networks.py:define_G` -> `BASE_Transformer(input_nc=3, output_nc=2, token_len=4, resnet_stages_num=4, with_pos='learned', enc_depth=1, dec_depth=8, decoder_dim_head=8)` followed by `init_net` -> `init_weights(net, 'normal', 0.02)`.
- Backbone: ResNet18 (dilated layer2/3, 4 stages) from `models/resnet.py`, with HFAB (SCSE + high-frequency enhancement) blocks after conv1, layer1, layer2, layer3.
- Edge branch: `Edge_Encoder` (MLP on the 4 stage features, fused to 32 ch) -> HFAB -> `Edge_Decoder` -> HFAB -> `edge_classifier` Conv(4->2) on the concatenated edge maps of both dates = `edge_map` [B,2,H,W].
- Semantic branch: BIT-style tokenizer + transformer encoder (shared) + transformer decoders for the semantic feature and for the edge feature (`transformer_decoder_edge`).
- Fusion: per date, `cat([upsampled semantic feature, edge feature after HFAB])` (64 ch), `|x1 - x2|`, upsample, `TwoLayerConv2d` classifier -> change logits [B,2,H,W].
- Forward returns `[edge_map, change_logits]`. 20,699,730 parameters (measured). Input must be 256x256: HFAB hard-codes feature sizes (`AvgPool2d(input_size)`).

## Losses (main_cd.py default `--loss eas`, trainer.py `_backward_G`, `multi_scale_train=False`)
`myloss.forward(inputs=G_pred[-1], target=gt, input_edge=G_pred[-2], target_edge=gt_edge)` = `cross_entropy(change_logits, gt)` + `weight_mse_loss()(gt_edge, edge_map)`, weights 1 + 1.
- `cross_entropy`: `F.cross_entropy`, mean, ignore_index=255 (255 occurs only as crop padding in upstream's augmentation).
- `weight_mse_loss.__call__` -> `weight_mse_coeff3`: `sigmoid(edge_map)` (both channels) vs the {0,1} target (broadcast), squared error, weight 0.8 where target > prediction (0.5 factor if equal), 0.3 otherwise, mean.
- The focal/dice terms in `myloss` are commented out upstream.
Adapter `compute_loss` calls the upstream `cross_entropy` and `weight_mse_loss` directly and returns `{total, ce, edge_wmse}`. `test_loss_components_backward_and_match_upstream_myloss` compares `total` against upstream `myloss` on random tensors (atol 1e-6); 4 passed (see below).

## Edge target
Upstream: pre-generated files `label_edge/*.png` made by `data_preparation/edge.py`: `cv2.Canny(label_0_255, 100, 200)`; at load time `label_edge // 255`, then the same geometric augmentation as the label (nearest).
Framework: `edge_targets: {method: canny, canny_low: 100, canny_high: 200}` in the model YAML; the dataset builds it from the augmented mask (`make_edge_target` calls `cv2.Canny(mask*255, 100, 200)`), expressible with EdgeSpec, no `model_specific` needed.
Check: the clone ships only placeholder samples whose labels are all zero (`img_0_3072.png`, unique values [0]), so the comparison against the shipped `label_edge` (Canny(100,200) == shipped file; EdgeSpec == shipped file) is only trivially true (0 edge pixels). It is NOT evidence of equivalence on real masks; equivalence rests on both calling the same cv2.Canny with the same arguments.
Deviation: upstream computes the edge from the un-augmented label and then rescales/crops it with nearest interpolation; the framework computes Canny after augmentation (framework rule). Edge maps may therefore differ slightly in thickness/continuity after the 1.0-1.2 rescale.

## Inference path
Upstream evaluator/trainer: `argmax(forward(x1,x2)[-1])`. Adapter: `final_prediction = outputs[-1]`, `output_kind = logits2` (z_changed - z_unchanged, equal to softmax prob), `native_threshold = 0.5`. The whole edge branch runs at inference and its features are fused into the change features (`edge_features_used_at_inference: true`). The `edge_map` head output is used only for the loss. `get_edge_logits` returns the mean of the two edge_map channels (upstream trains both channels against the same target; there is no unchanged/changed split) and is not used as the official prediction (tested).

## Pretrained weights / initialisation
- Upstream loads ImageNet ResNet18 (`pretrain/resnet18-5c106cde.pth` if present, else `load_state_dict_from_url` of https://download.pytorch.org/models/resnet18-5c106cde.pth). The file was found in the local torch hub cache (`~/.cache/torch/hub/checkpoints/`), copied to `pretrained/cache/resnet18-5c106cde.pth`; sha256 5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8 (matches the hash prefix in the torchvision file name; not re-downloaded). It is a legacy .tar-format file, so the adapter loads it with `weights_only=False` after verifying the sha256.
- Finding (measured): `define_G -> init_net -> init_weights` re-initialises every Conv/Linear/BatchNorm2d after the weights are loaded. With the upstream recipe the ImageNet weights are overwritten: `max|conv1.w - imagenet| = 1.015`, `bn1.weight.mean = 1.0004` with `upstream_init=True`, versus 0.0 and 0.2576 with `upstream_init=False`. The adapter reproduces upstream (`upstream_init: true`) and exposes `pretrained_backbone` and `upstream_init` flags. Upstream's `--pretrain` option (a full-model state dict) is not used by the README commands.
- All smoke/test runs: the smoke run used the YAML defaults (`pretrained_backbone: true`, `upstream_init: true`); the unit test uses `pretrained_backbone: false`.

## Other deviations
- Input normalisation: engine feeds ImageNet-normalised images, upstream uses mean=std=0.5. Adapter `forward` undoes and reapplies (`renormalize_inputs: true`; unit-tested round trip).
- Native protocol (documented in the YAML, not created as `original_protocols/egenet.yaml`, which is outside this task): 200 epochs, batch 8, AdamW lr 1e-4 wd 0.01, linear decay `1 - epoch/(max_epochs+1)` per epoch, 256 px, model selection on val mean-F1 (both classes), flips / scale 1-1.2 + crop / blur / ColorJitter(0.3 x4). The framework "standardized" protocol (cosine, val F1 of the change class) differs; no native run was performed.
- Upstream deps pinned torch 1.13.1 / timm 0.9.16; env has torch 2.6 and timm 1.0.30. Upstream imports `timm.models.layers`, `timm.models.registry` etc. and works with deprecation/registry-overwrite warnings (ChangeFormer/pvtv2 modules are imported as a side effect of `models.networks`). The old-style `is 'learned'` comparisons in BIT.py give SyntaxWarnings only (EGENet's own code path is BASE_Transformer, not BIT).
- `datasets/CD_dataset.py` uses `np.str` (removed in new numpy); upstream dataset code is not used by the adapter.

## Commands run and outputs (all in /marc-projects/hsi/cd-models, env cdbench)
1. Plumbing script (CPU, scratch): build, forward, loss, backward -> shapes `[2,2,256,256]` x2, official logits `[2,1,256,256]`, loss `{total 0.8583, ce 0.7708, edge_wmse 0.0875}` (random inputs); `sys.modules` has no leftover `models*` entries.
2. `CUDA_VISIBLE_DEVICES= python -m pytest tests/unit/test_adapter_egenet.py -q -p no:cacheprovider` -> **4 passed, 8 warnings in 71.5 s**.
3. `CUDA_VISIBLE_DEVICES=2 python scripts/smoke_all.py --only egenet --device cuda:0` -> `egenet ALL OK (118s)`; `audit/reports/smoke/egenet.json` (RTX 6000 Ada): instantiate ok, forward_256 ok, output_shape [2,1,256,256], logits_finite ok, backward ok (loss 0.7526), nonzero_grads 381 of 402 trainable tensors, train_step ok, checkpoint_roundtrip max_abs_diff 0.0, params 20,699,730, engine_run ok (1 epoch on the synthetic dataset through the real engine incl. edge targets; synthetic test f1 0.327, meaningless as a result). 21 trainable tensors received zero/None gradient in the first backward; not investigated.
4. Edge-target and init checks as above.

## Installed packages
None (einops 0.8.2, timm 1.0.30, opencv 4.11.0 were already present).

## Remaining blockers / not done
- Status stays UNVERIFIED: no real-data training, no native-protocol run, no reproduction of published numbers; the smoke test uses synthetic data only.
- LICENSE, paper year/venue unverified.
- Upstream LEVIR/WHU data in the clone are 1-image placeholders; real data come from the links in the README (LEVIR via Baidu, WHU256 via GitHub release) - not fetched.
- The zero-gradient tensors and edge-target equivalence on real masks were not examined.
