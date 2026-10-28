# third_party/patches

Reviewed, minimal patches to upstream source. The upstream clones under `third_party/src_*` are **never edited on disk**; a patch is
applied *in memory* by the adapter while the patched module is imported (see `cdbench.adapters.sam_mamba.apply_unified_diff`). Every patch
records the sha256 of the file it applies to (pre-image) and of the result (post-image); the adapter refuses to run if either differs.

Each section below is owned by the integration it describes; append new sections, do not rewrite others.

## SAM-Mamba (`sam_mamba_*.diff`) -- clone `third_party/src_mamba/Sam-Mamba` @ 3b23b6b0ba2ea1fec61106f8db68d37c14303a0f

Adapter: `src/cdbench/adapters/sam_mamba.py`. Full discussion: `audit/reports/mamba_integration/sam_mamba_integration.md`.

### `sam_mamba_cdnet_paths.diff` -> `models/CDNet.py` (pre sha256 `e5ab2681...a71`, post `72bf0f9d...b00`)

| hunk | change | why |
|---|---|---|
| `CDMain.__init__`, lines 43-48 | the two Windows literals `model_cfg = "F:\lyt\SamCD-main\...\sam2_hiera_b+.yaml"` / `checkpoint_path = "F:\lyt\...\sam2_hiera_base_plus.pt"` become `kwargs.pop("sam2_config_name")` / `kwargs.pop("sam2_checkpoint")` | the strings sat inside `__init__` and could not be overridden; they cannot exist on any other machine. The adapter passes the Hydra config *name* `sam2_hiera_b+` and the sha256-verified checkpoint path |
| same lines | `build_sam2(model_cfg, ckpt)` -> `build_sam2(model_cfg, ckpt, device="cpu")` | `build_sam2` defaults to `device="cuda"` and moves the whole SAM2 model there; the engine places the model itself with `.to(device)` |

Everything after (deleting the SAM2 heads/memory modules, freezing the trunk, wrapping the 24 blocks in `Adapter`, the decoder, `main_clf`)
is the unmodified upstream code. `CDMain(pretrained=...)` is not passed at all (upstream drops it silently).

### `sam_mamba_cddecoder_device.diff` -> `models/CDDecoder.py` (pre sha256 `de18ed9e...a38a`, post `6d25a56e...97d2`)

| hunk | change | why |
|---|---|---|
| `Dec_last.forward`, 2 lines (609, 614) | `torch.empty(B, C, H, 2 * W).cuda()` -> `torch.empty(B, C, H, 2 * W, device=pre_feat.device)` | unconditional `.cuda()` breaks CPU use / any device that is not the current CUDA device. Same dtype (float32), same values: the buffers are fully overwritten by the interleave / side-by-side copies on the next lines |
| `Dec_module.forward`, 2 lines (698, 703) | same | same |
| `CDDecoder.forward`, line 830 | `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` -> `device = change_map.device` | the prompt-box tensors and the sigmoid were placed on "cuda if available" regardless of where the features are. The per-sample CPU round trip (`.detach().cpu().numpy()`, `cv2.findContours` on the logits cast to uint8, `boundingRect`) is deliberately left untouched |

Not patched (kept as published, documented in the integration report): the OpenCV box extraction (its result never reaches the output: only
the whole-batch dense mask embedding of the SAM2 `PromptEncoder` is used) and the dummy `torch.randn(1,3,256,256)` used for its size.

### SAM2 package (not a patch)

The clone vendors an incomplete `sam2/` (no `sam2/utils/`, no `__init__.py`). It is byte-identical to facebookresearch/sam2 commit
`0c5f8c54321b08c451d7680e12892f8017f819ca` ("Initial commit") except `sam2/modeling/memory_attention.py` and `sam2/modeling/sam/transformer.py`
(author edits in modules that `CDMain` deletes / never runs). The pinned upstream clone `third_party/src_mamba/sam2_upstream` is imported
privately (`sys.modules['sam2']` stub, no `pip install`, upstream `sam2/__init__.py` with its global Hydra initialisation is skipped) and
Hydra is initialised explicitly on Sam-Mamba's own `sam2_configs/` with `hydra.initialize_config_dir(...)` as a context manager.
