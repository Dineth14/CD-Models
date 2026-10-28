"""SAM-Mamba adapter: pinned sources, in-memory patches, verified SAM2 loading, frozen encoder, loss, no test-split selection.

Needs the ``cdbench-mamba`` environment (CUDA + selective_scan kernels), the pinned clones and the verified SAM2 checkpoint; skipped otherwise.
Run:  CUDA_VISIBLE_DEVICES=2 /marc-home/dinethp/miniforge3/envs/cdbench-mamba/bin/python -m pytest tests/unit/test_adapter_sam_mamba.py
"""
import ast
import hashlib
import importlib.util
from pathlib import Path

import pytest
import torch

from cdbench.adapters import sam_mamba as sm

_NEED = ("hydra", "omegaconf", "yacs", "fvcore", "einops", "timm", "cv2", "selective_scan_cuda_oflex")
_SRC_OK = (sm.source_dir() / "models" / "CDNet.py").is_file() and (sm.sam2_upstream_dir() / "sam2" / "build_sam.py").is_file()
_CKPT_OK = sm.sam2_checkpoint_path().is_file()
_ENV_OK = all(importlib.util.find_spec(m) is not None for m in _NEED)
_GPU = torch.cuda.is_available()

needs_src = pytest.mark.skipif(not (_SRC_OK and _ENV_OK), reason="pinned clones or cdbench-mamba dependencies missing")
needs_model = pytest.mark.skipif(not (_SRC_OK and _ENV_OK and _CKPT_OK and _GPU),
                                 reason="needs CUDA + selective_scan kernels + clones + verified SAM2 checkpoint")


# ---------------------------------------------------------------------------------------------------- source / patch integrity (no GPU)
@needs_src
def test_pinned_sources_and_patches_apply_to_the_pinned_files():
    heads = sm._check_sources(sm.source_dir(), sm.sam2_upstream_dir())
    assert heads["sam_mamba"] in (None, sm.SAM_MAMBA_COMMIT) and heads["sam2_upstream"] in (None, sm.SAM2_COMMIT)
    for rel in sm.PATCHES:
        out = sm.patched_source(sm.source_dir(), rel)      # enforces pre- and post-image sha256
        assert "F:\\lyt" not in out.split("if __name__")[0]     # the Windows literals of CDMain.__init__ are gone (only the unused __main__ demo keeps them)
    dec = sm.patched_source(sm.source_dir(), "models/CDDecoder.py")
    assert ".cuda()" not in dec.split("if __name__")[0]    # no unconditional .cuda() left on the model path
    assert "torch.cuda.is_available()" not in dec.split("if __name__")[0]
    # the clone on disk is untouched
    assert "F:\\lyt" in (sm.source_dir() / "models" / "CDNet.py").read_text()


def test_apply_unified_diff_is_strict():
    text = "a\nb\nc\nd\n"
    diff = "--- a/x\n+++ b/x\n@@ -2,2 +2,2 @@\n b\n-c\n+C\n"
    assert sm.apply_unified_diff(text, diff) == "a\nb\nC\nd\n"
    with pytest.raises(ValueError):
        sm.apply_unified_diff("a\nb\nX\nd\n", diff)         # context mismatch -> refuse, no fuzz


@needs_src
def test_vendored_sam2_equals_pinned_upstream_except_unused_files():
    """The Sam-Mamba clone vendors sam2/ copied from facebookresearch/sam2 0c5f8c5; only two never-executed files were edited by the author."""
    vend, up = sm.source_dir(), sm.sam2_upstream_dir()
    differing = []
    for p in sorted((vend / "sam2").rglob("*.py")):
        rel = p.relative_to(vend)
        q = up / rel
        assert q.is_file(), f"{rel} missing in upstream"
        if hashlib.sha256(p.read_bytes()).hexdigest() != hashlib.sha256(q.read_bytes()).hexdigest():
            differing.append(str(rel))
    assert sorted(differing) == ["sam2/modeling/memory_attention.py", "sam2/modeling/sam/transformer.py"]
    for p in sorted((vend / "sam2_configs").glob("*.yaml")):
        assert p.read_bytes() == (up / "sam2_configs" / p.name).read_bytes()
    assert not (vend / "sam2" / "utils").exists() and (up / "sam2" / "utils" / "misc.py").is_file()


@needs_src
def test_prompt_encoder_dense_embedding_does_not_depend_on_boxes():
    """The decoder's per-forward OpenCV box extraction (kept as published) cannot influence the output: PromptEncoder's dense embedding is
    computed from the mask only; the sparse (box) embedding is discarded by CDDecoder.forward."""
    with sm._sam_mamba_namespace(sm.source_dir(), sm.sam2_upstream_dir()):
        PE = importlib.import_module("sam2.modeling.sam.prompt_encoder").PromptEncoder
        torch.manual_seed(0)
        pe = PE(embed_dim=64, image_embedding_size=(64, 64), input_image_size=(256, 256), mask_in_chans=16)
        masks = torch.randn(2, 1, 256, 256)
        _, d0 = pe(points=None, boxes=None, masks=masks)
        _, d1 = pe(points=None, boxes=torch.tensor([[1.0, 2.0, 30.0, 40.0]]), masks=masks)
        _, d2 = pe(points=None, boxes=torch.tensor([], dtype=torch.float32), masks=masks)
    assert torch.equal(d0, d1) and torch.equal(d0, d2)


# ---------------------------------------------------------------------------------------------------- checkpoint verification (no GPU)
def test_missing_checkpoint_raises_with_official_url_and_hash(tmp_path):
    with pytest.raises(FileNotFoundError) as e:
        sm.verify_sam2_checkpoint(tmp_path / "nope.pt")
    msg = str(e.value)
    assert sm.SAM2_WEIGHT_URL in msg and sm.SAM2_WEIGHT_SHA256 in msg
    assert not (tmp_path / "nope.pt").exists()             # nothing downloaded


def test_wrong_size_or_hash_is_refused(tmp_path):
    f = tmp_path / "bad.pt"
    f.write_bytes(b"x" * 10)
    with pytest.raises(RuntimeError, match="bytes"):
        sm.verify_sam2_checkpoint(f)


@pytest.mark.skipif(not _CKPT_OK, reason="SAM2 checkpoint not present")
def test_real_checkpoint_is_verified_and_recorded_in_metadata():
    info = sm.verify_sam2_checkpoint()
    assert info["sha256"] == sm.SAM2_WEIGHT_SHA256 and info["size_bytes"] == sm.SAM2_WEIGHT_SIZE and info["verified"]
    meta = sm.SAMMambaAdapter({}).get_model_metadata()
    assert meta["sam2_checkpoint"]["sha256"] == sm.SAM2_WEIGHT_SHA256 and meta["decoder_pretrained"] is None
    assert meta["source"]["commit"] == sm.SAM_MAMBA_COMMIT and meta["sam2_upstream"]["commit"] == sm.SAM2_COMMIT


def test_decoder_pretrained_is_unsupported():
    assert sm.SAMMambaAdapter({"decoder_pretrained": None}) is not None
    with pytest.raises(NotImplementedError, match="never loads VSSM"):
        sm.SAMMambaAdapter({"decoder_pretrained": "vssm.pth"})
    with pytest.raises(ValueError):
        sm.SAMMambaAdapter({"arch": {"variant": "hiera_large"}})
    with pytest.raises(ValueError):
        sm.SAMMambaAdapter({"weights": {"sam2": {"sha256": "0" * 64}}})


# ---------------------------------------------------------------------------------------------------- no upstream selection / evaluator code (no GPU)
def test_adapter_has_no_upstream_train_test_evaluator_imports():
    tree = ast.parse(Path(sm.__file__).read_text())
    imported, dyn = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imported |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            imported.add(("." * n.level) + (n.module or ""))
        elif isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("import_module", "_load_file"):
            dyn |= {a.value for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str)}
    allowed_dyn = {"models.CDNet", "configs.config", "sam2.modeling.sam.prompt_encoder", "cdbench_sam_mamba_lovasz"}
    assert dyn <= allowed_dyn, dyn
    banned = {"Evaluator", "make_data_loader", "data_cd", "utils_func.metrics", "utils_func", "train", "test", "metrics", "cdbench.metrics"}
    assert not (banned & (imported | dyn)), banned & (imported | dyn)
    assert not any(m.split(".")[0] in ("train", "test", "data_cd", "utils_func") for m in imported | dyn)
    # no attribute/name use of upstream evaluation / selection / data-loading code either
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not ({"Evaluator", "make_data_loader", "ChangeDetectionDatset", "Trainer", "Inference", "Kappa_coefficient"} & names)


# ---------------------------------------------------------------------------------------------------- loss (CPU)
@needs_src
def test_loss_equals_upstream_ce_plus_075_lovasz_on_fixed_input():
    import torch.nn.functional as F
    from cdbench.adapters.mamba_models import _load_file
    import sys
    flag, sys.dont_write_bytecode = sys.dont_write_bytecode, True     # the clone tracks __pycache__: never rewrite its .pyc files
    try:
        up = _load_file("cdbench_test_lovasz_ref", sm.source_dir() / "utils_func" / "lovasz_loss.py").lovasz_softmax   # independent import of the upstream file
    finally:
        sys.dont_write_bytecode = flag
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 2, 24, 24, generator=g)
    y = (torch.rand(3, 24, 24, generator=g) > 0.7).long()
    ad = sm.SAMMambaAdapter({})
    got = ad.compute_loss(logits, y[:, None].float(), {})
    expect = F.cross_entropy(logits, y, ignore_index=255) + 0.75 * up(F.softmax(logits, dim=1), y, ignore=255)
    assert torch.allclose(got["total"], expect, atol=1e-6)
    assert torch.allclose(got["total"], got["ce"] + 0.75 * got["lovasz"], atol=1e-6)
    # ignore label 255 (upstream crop padding) is honoured by both terms
    y2 = y.clone(); y2[:, :4] = 255
    got2 = ad.compute_loss(logits, y2[:, None].float(), {})
    expect2 = F.cross_entropy(logits, y2, ignore_index=255) + 0.75 * up(F.softmax(logits, dim=1), y2, ignore=255)
    assert torch.allclose(got2["total"], expect2, atol=1e-6)


# ---------------------------------------------------------------------------------------------------- model (GPU)
@pytest.fixture(scope="module")
def built():
    torch.manual_seed(0)
    ad = sm.SAMMambaAdapter({})
    return ad, ad.build_model({"training": {"input_size": [256, 256]}})


@needs_model
def test_trunk_298_tensors_loaded_identically_and_no_other_weights_loaded(monkeypatch):
    loaded = []
    real = torch.load
    monkeypatch.setattr(torch, "load", lambda f, *a, **k: (loaded.append(str(f)), real(f, *a, **k))[1])
    ad = sm.SAMMambaAdapter({})
    torch.manual_seed(1)
    m = ad.build_model({})
    info = ad._build_info["sam2_checkpoint"]
    assert info["trunk_tensors_loaded"] == info["trunk_tensors_bit_identical"] == sm.EXPECTED_TRUNK_TENSORS == 298
    assert info["adapter_tensors"] == 96 and info["sha256"] == sm.SAM2_WEIGHT_SHA256
    # the ONLY file ever torch.load-ed during a build is the verified SAM2 checkpoint (no VSSM / ChangeMamba weights anywhere)
    assert loaded and set(Path(p).name for p in loaded) == {"sam2_hiera_base_plus.pt"}, loaded
    # decoder weights are random: a second build with another seed gives a different decoder, identical trunk
    torch.manual_seed(2)
    m2 = ad.build_model({})
    sd1, sd2 = m.state_dict(), m2.state_dict()
    dec = [k for k in sd1 if k.startswith("decoder.") and sd1[k].dtype.is_floating_point and sd1[k].numel() > 100]
    assert any(not torch.equal(sd1[k], sd2[k]) for k in dec)
    trunk = [k for k in sd1 if k.startswith("encoder_sam.") and ".prompt_learn." not in k]
    assert len(trunk) == 298 and all(torch.equal(sd1[k], sd2[k]) for k in trunk)
    assert any(not torch.equal(sd1[k], sd2[k]) for k in sd1 if ".prompt_learn." in k)       # adapters: default random init


@needs_model
def test_load_pretrained_rejects_foreign_weight_files(built, tmp_path):
    ad, m = built
    f = tmp_path / "vssm_like.pth"
    torch.save({"model": {"layers.0.blocks.0.norm.weight": torch.zeros(128)}}, f)
    with pytest.raises(RuntimeError):
        ad.load_pretrained(m, str(f))


@needs_model
def test_trunk_identity_check_detects_corruption(built):
    ad, m = built
    key = "encoder_sam.blocks.3.block.mlp.layers.0.weight"
    with torch.no_grad():
        old = m.state_dict()[key].clone()
        m.state_dict()[key].add_(1e-6)
    try:
        with pytest.raises(RuntimeError, match="NOT loaded identically"):
            sm.verify_trunk_identity(m)
    finally:
        with torch.no_grad():
            m.state_dict()[key].copy_(old)
    sm.verify_trunk_identity(m)


@needs_model
def test_params_shapes_frozen_encoder_gradients_and_optimizer(built):
    ad, m = built
    dev = torch.device("cuda:0")
    m = m.to(dev).train()
    tot = sum(p.numel() for p in m.parameters())
    trn = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert abs(tot - 89.0e6) < 0.1e6 and abs(trn - 20.3e6) < 0.1e6, (tot, trn)
    named = dict(m.named_parameters())
    trunk_names = [n for n in named if n.startswith("encoder_sam.") and ".prompt_learn." not in n]
    adapter_names = [n for n in named if ".prompt_learn." in n]
    assert len(adapter_names) == 96 and all(not named[n].requires_grad for n in trunk_names)

    from cdbench.engine.trainer import build_optimizer
    cfg = {"training": {"optimizer": {"name": "adamw", "lr": 1e-4, "weight_decay": 5e-4}}}
    opt = build_optimizer(m, ad, cfg)
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    assert all(id(named[n]) not in in_opt for n in trunk_names)                 # frozen trunk never reaches the optimiser
    assert in_opt == {id(p) for p in m.parameters() if p.requires_grad}
    assert opt.param_groups[0]["lr"] == 1e-4 and opt.param_groups[0]["weight_decay"] == 5e-4

    before = {k: v.detach().clone() for k, v in m.state_dict().items()}
    torch.manual_seed(0)
    x1, x2 = torch.randn(2, 3, 256, 256, device=dev), torch.randn(2, 3, 256, 256, device=dev)
    y = (torch.rand(2, 1, 256, 256, device=dev) > 0.8).float()
    out = ad.forward(m, x1, x2)
    assert tuple(out.shape) == (2, 2, 256, 256)                                  # [B,2,H,W] logits
    lg = ad.get_prediction_logits(out)
    assert tuple(lg.shape) == (2, 1, 256, 256) and torch.isfinite(lg).all()      # logits2 -> [B,1,H,W]
    assert torch.allclose(lg, out[:, 1:2] - out[:, 0:1])
    loss = ad.compute_loss(out, y, cfg)["total"]
    opt.zero_grad(set_to_none=True)
    loss.backward()
    assert all(named[n].grad is None for n in trunk_names)                       # frozen: no grad at all
    ad_nz = [n for n in adapter_names if named[n].grad is not None and named[n].grad.abs().sum() > 0]
    assert len(ad_nz) == len(adapter_names), "every adapter tensor must get a non-zero gradient"
    dec_names = [n for n, p in named.items() if n.startswith("decoder.") or n.startswith("main_clf.")]
    dec_nz = [n for n in dec_names if named[n].grad is not None and named[n].grad.abs().sum() > 0]
    # upstream quirk: Dec_module.forward calls st_block_2 twice and never st_block_3 -> those tensors (3 modules x 20) get no gradient
    unused = [n for n in dec_names if ".st_block_3." in n and not n.startswith("decoder.dec1.")]      # dec2/dec3/dec4 (Dec_module); dec1 (Dec_last) does use it
    assert len(unused) == 60 and all(named[n].grad is None for n in unused)
    # the SS2D/VSSBlock paths that ARE called, the coarse head path and the classifier receive gradient (other decoder tensors -- prompt-encoder
    # point embeddings, parts of FD_FEM/FAFFM -- legitimately get none/zero gradient upstream; ~140 of 622 trainable tensors on random input)
    must = [n for n in dec_names if n.startswith("main_clf.") or n.startswith("decoder.ffm.") or ".st_block_1." in n or ".st_block_2." in n
            or (n.startswith("decoder.dec1.") and ".st_block_3." in n)]
    assert must and all(n in dec_nz for n in must), [n for n in must if n not in dec_nz][:5]
    assert len(dec_nz) > 0.7 * len(dec_names)
    opt.step()
    after = m.state_dict()
    assert all(torch.equal(before[n], after[n]) for n in trunk_names)           # frozen trunk bit-identical after an optimiser step
    assert any(not torch.equal(before[n], after[n]) for n in adapter_names)      # adapters moved
    assert any(not torch.equal(before[n], after[n]) for n in dec_names)          # decoder moved


@needs_model
def test_state_dict_roundtrip_including_frozen_trunk(built, tmp_path):
    ad, m = built
    m = m.cpu().eval()
    p = tmp_path / "c.pth"
    torch.save({"model": m.state_dict()}, p)
    torch.manual_seed(5)
    m2 = ad.build_model({})
    m2.load_state_dict(torch.load(p, map_location="cpu")["model"])
    sd1, sd2 = m.state_dict(), m2.state_dict()
    assert sd1.keys() == sd2.keys() and all(torch.equal(sd1[k], sd2[k]) for k in sd1)
    ad.load_pretrained(m2, str(p))                                                # strict full-checkpoint loader + trunk identity re-check
