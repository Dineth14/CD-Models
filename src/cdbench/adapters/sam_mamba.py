"""SAM-Mamba adapter -- "SAM-Mamba: A Two-Stage Change Detection Network Combining the Adapting Segment Anything and Mamba
models" (https://github.com/lytwxyyyds/Sam-Mamba, pinned 3b23b6b0ba2ea1fec61106f8db68d37c14303a0f).

Architecture (the ORIGINAL one, imported from the untouched clone ``third_party/src_mamba/Sam-Mamba``)
    encoder  frozen pretrained SAM2 Hiera-B+ trunk (24 blocks, 298 tensors) with a trainable bottleneck ``Adapter``
             (Linear(dim,32)-GELU-Linear(32,dim)-GELU, added residually) in front of every block (96 adapter tensors)
    decoder  12 ``VSSBlock(128)`` (Mamba / selective-scan) + SAM2 ``PromptEncoder`` mask embedding + ``FD_FEM``, RANDOMLY initialised
    head     Conv2d(128, 2, 1) + bilinear upsample -> logits [B,2,H,W]
    loss     CE(ignore_index=255) + 0.75 * Lovasz-softmax(softmax(logits), ignore=255)      (train.py:106-109)

Everything that is not pretrained is random: the upstream code NEVER loads VSSM / ChangeMamba weights (``CDMain(pretrained=...)``
silently drops the kwarg).  This adapter keeps that behaviour and refuses ``decoder_pretrained != null`` (documented as unsupported).

What differs from "run upstream as published" (none changes architecture, numerics or objective; see
``audit/reports/mamba_integration/sam_mamba_integration.md`` and ``third_party/patches/README.md``):

 1. ``sam2`` package.  The clone vendors an incomplete copy of SAM2 (no ``sam2/utils``, no ``__init__``).  Its files are byte-identical
    to facebookresearch/sam2 commit 0c5f8c5 ("Initial commit") except two author-edited files that are never executed (the
    memory-attention and mask-decoder transformer modules are deleted by ``CDMain``).  We import ``sam2`` privately from a pinned clone
    of that commit (``third_party/src_mamba/sam2_upstream``; nothing is installed into site-packages).  Upstream's ``sam2/__init__.py``
    (which initialises Hydra globally on import) is skipped by registering the package as a namespace stub; Hydra is initialised
    explicitly (``hydra.initialize_config_dir`` context manager) on the config directory shipped with Sam-Mamba.
 2. Two reviewed patches (``third_party/patches/sam_mamba_*.diff``) are applied IN MEMORY to ``models/CDNet.py`` and
    ``models/CDDecoder.py`` while they are imported (the clone on disk is never modified): Windows path literals -> arguments,
    ``build_sam2(device="cpu")``, and four ``.cuda()`` + one ``cuda-if-available`` -> ``device=<input device>``.
 3. The SAM2 checkpoint is sha256-verified before ``build_sam2`` loads it (strict, as upstream), and afterwards all 298 trunk tensors
    are compared bit-for-bit with the checkpoint (``verify_trunk_identity``).  A missing file is never downloaded.
 4. The forward is always computed in fp32 (``autocast`` disabled inside ``forward``; upstream trains fp32, the selective-scan kernel
    is not validated for bf16/fp16).
 5. Targets: the engine gives [B,1,H,W] float {0,1}; upstream uses [B,H,W] long.  Inputs: ImageNet mean/std (engine: on 0..1; upstream:
    on 0..255 with mean 123.675... = 0.485*255) are the same numbers -- nothing to convert.
 6. No upstream training / evaluation code is imported (``train.py``, ``test.py``, ``Evaluator``, ``make_data_loader``): data comes from
    the shared manifests, metrics from ``cdbench.metrics``, model selection by validation F1 in the engine.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.abc
import importlib.util
import os
import re
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cdbench.utils.paths import repo_root

from .base import BCDModelAdapter
from .mamba_models import _load_file, _upstream_packages

# --------------------------------------------------------------------------------------------------------------------
# pins
# --------------------------------------------------------------------------------------------------------------------
SAM_MAMBA_URL = "https://github.com/lytwxyyyds/Sam-Mamba"
SAM_MAMBA_COMMIT = "3b23b6b0ba2ea1fec61106f8db68d37c14303a0f"
SAM2_URL = "https://github.com/facebookresearch/sam2"
SAM2_COMMIT = "0c5f8c54321b08c451d7680e12892f8017f819ca"          # "Initial commit" of facebookresearch/sam2 (2024-07-29)

SAM2_WEIGHT_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt"
SAM2_WEIGHT_SHA256 = "d0bb7f236400a49669ffdd1be617959a8b1d1065081789d7bbff88eded3a8071"
SAM2_WEIGHT_SIZE = 323_493_298
SAM2_WEIGHT_REL = "pretrained/cache/sam2_hiera_base_plus.pt"
EXPECTED_TRUNK_TENSORS = 298            # image_encoder.trunk.* tensors of the SAM2-B+ checkpoint
EXPECTED_ADAPTER_TENSORS = 96           # 24 blocks x (2 Linear x (weight, bias))
SAM2_CONFIG_NAME = "sam2_hiera_b+"

# sha256 of the Sam-Mamba files the in-memory patches apply to (pre-image) and of the result (post-image)
PATCHES = {
    "models/CDNet.py": {"diff": "sam_mamba_cdnet_paths.diff",
                        "pre": "e5ab2681c6a5f0f4ef30d8836658b45fa090bcc7e2c637fe5d1a2cfa1f181a71",
                        "post": "72bf0f9d0090af838023ed62b7938ca42eb9542db9c23979020bfa2f0ef58b00"},
    "models/CDDecoder.py": {"diff": "sam_mamba_cddecoder_device.diff",
                            "pre": "de18ed9efeb3da9ba3c882fef4204a8ce67d72e9e13db3f4220ffff13d3a538a",
                            "post": "6d25a56e4178c045c529923bda6511ac6b43329bed5a43ea9e04cb38c03697d2"},
}
# other Sam-Mamba files that are used unpatched; their identity is pinned too
SAM_MAMBA_FILE_SHA256 = {
    "configs/vssm.yaml": "63e69d4c7221810193d85bfde1ec43279ac711797892cdefbcf784a61232a52f",
    "configs/config.py": "ef1d59030c70cce1d9c423229ce2e74ef00a120b834e9fd3ad102edca4e9628c",
    "utils_func/lovasz_loss.py": "59a9cf3d80e35349555cd3ca04dfb5820d15c8f2fccbe70d551f86bf7bf5644b",
    "sam2_configs/sam2_hiera_b+.yaml": "bfc8204754ae5686d7618cc4b10e6b62ce04de1b0132d1af6465cfe54d12955b",
    "LICENSE": "33160f02c5f9311e46c3e0a123c603605cc2103b285a5abcd3ecd1a2ea3347b4",
}
# files of the pinned facebookresearch/sam2 clone that the trunk/prompt-encoder path executes
SAM2_FILE_SHA256 = {
    "sam2/build_sam.py": "ab2bb9f2e68d70ed966b188e916160b4794ee95e03e116abd08bfdc7b759bd23",
    "sam2/modeling/backbones/hieradet.py": "4853711ba496b79957b2c73862443fc72246534160061110422bd7dc45669028",
    "sam2/modeling/backbones/utils.py": "84bd48cda1ad468fb8c231d0c2eb83ad53386633d6e63ddaa6ed929c5521bdba",
    "sam2/modeling/sam2_utils.py": "85f5b9474b382b2ee7e87f6f25db0590ba2b2fb7534bc4ace33f6ea9bc65c143",
    "sam2/modeling/sam/prompt_encoder.py": "486596f5ba976cb9ced3836d65f1793dae586be2180567a451098f96c45ae401",
    "sam2/modeling/position_encoding.py": "f19556279ef68170fc64004f5a43d9600a603954b26e50665ee17627d3f9dbe8",
    "sam2/modeling/backbones/image_encoder.py": "5907591a3ea46e705c908dce8339a2fb76cfdacc853f366b11467fe4aa765398",
    "sam2/utils/misc.py": "2ca91323a2964622f54e6e928df1dccb1addc5851a4b7cb1783e0627ca49cbd2",
}

_PRIVATE_PREFIXES = ("models", "configs", "sam2")
_SHA_CACHE: dict[tuple, str] = {}


# --------------------------------------------------------------------------------------------------------------------
# locations
# --------------------------------------------------------------------------------------------------------------------
def source_dir() -> Path:
    env = os.environ.get("CDBENCH_SAMMAMBA_SRC")
    if env:
        return Path(env)
    pinned = repo_root() / "third_party" / "sources" / "Sam-Mamba"     # scripts/setup_models.py location
    return pinned if pinned.exists() else repo_root() / "third_party" / "src_mamba" / "Sam-Mamba"


def sam2_upstream_dir() -> Path:
    env = os.environ.get("CDBENCH_SAM2_SRC")
    if env:
        return Path(env)
    pinned = repo_root() / "third_party" / "sources" / "sam2_upstream"
    return pinned if pinned.exists() else repo_root() / "third_party" / "src_mamba" / "sam2_upstream"


def patches_dir() -> Path:
    return repo_root() / "third_party" / "patches"


def sam2_checkpoint_path(model_cfg: dict | None = None) -> Path:
    rel = ((model_cfg or {}).get("weights", {}) or {}).get("sam2", {}) or {}
    p = Path(rel.get("path", SAM2_WEIGHT_REL))
    return p if p.is_absolute() else repo_root() / p


# --------------------------------------------------------------------------------------------------------------------
# integrity helpers
# --------------------------------------------------------------------------------------------------------------------
def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    """sha256 of a file (cached per (path,size,mtime) within the process)."""
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(8 << 20), b""):
                h.update(chunk)
        _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def verify_sam2_checkpoint(path: Path | None = None) -> dict:
    """Return {path,sha256,size,...} after checking the SAM2-B+ checkpoint.  Never downloads: a missing file raises with the official
    URL and the expected hash; a wrong hash/size raises (the file is not loaded)."""
    path = Path(path) if path is not None else sam2_checkpoint_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"SAM2 Hiera-B+ checkpoint not found at {path}.  It is never downloaded automatically.  Fetch it from the official "
            f"release: {SAM2_WEIGHT_URL}  (expected sha256 {SAM2_WEIGHT_SHA256}, {SAM2_WEIGHT_SIZE} bytes) and place it at that path.")
    size = path.stat().st_size
    if size != SAM2_WEIGHT_SIZE:
        raise RuntimeError(f"SAM2 checkpoint {path} has {size} bytes, expected {SAM2_WEIGHT_SIZE}; refusing to load (re-download {SAM2_WEIGHT_URL})")
    digest = sha256_file(path)
    if digest != SAM2_WEIGHT_SHA256:
        raise RuntimeError(f"SAM2 checkpoint {path} sha256 {digest} != expected {SAM2_WEIGHT_SHA256}; refusing to load "
                           f"(re-download {SAM2_WEIGHT_URL})")
    return {"path": str(path), "sha256": digest, "size_bytes": size, "url": SAM2_WEIGHT_URL, "verified": True}


def _git_head(repo: Path) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _check_sources(repo: Path, sam2_repo: Path) -> dict:
    """The clones must be the pinned revisions (git HEAD when available) and the files we execute must hash to the pinned values."""
    if not (repo / "models" / "CDNet.py").is_file():
        raise RuntimeError(f"Sam-Mamba clone not found at {repo} (expected third_party/src_mamba/Sam-Mamba @ {SAM_MAMBA_COMMIT[:7]}; "
                           f"override with CDBENCH_SAMMAMBA_SRC)")
    if not (sam2_repo / "sam2" / "build_sam.py").is_file():
        raise RuntimeError(f"pinned facebookresearch/sam2 clone not found at {sam2_repo} (expected third_party/src_mamba/sam2_upstream "
                           f"@ {SAM2_COMMIT[:7]}; override with CDBENCH_SAM2_SRC)")
    heads = {"sam_mamba": _git_head(repo), "sam2_upstream": _git_head(sam2_repo)}
    if heads["sam_mamba"] not in (None, SAM_MAMBA_COMMIT):
        raise RuntimeError(f"Sam-Mamba clone is at {heads['sam_mamba']}, not the pinned {SAM_MAMBA_COMMIT}")
    if heads["sam2_upstream"] not in (None, SAM2_COMMIT):
        raise RuntimeError(f"sam2 upstream clone is at {heads['sam2_upstream']}, not the pinned {SAM2_COMMIT}")
    for base, table in ((repo, SAM_MAMBA_FILE_SHA256), (sam2_repo, SAM2_FILE_SHA256)):
        for rel, want in table.items():
            got = _sha256_bytes((base / rel).read_bytes())
            if got != want:
                raise RuntimeError(f"{base / rel}: sha256 {got} != pinned {want} (clone modified or wrong revision)")
    return heads


# --------------------------------------------------------------------------------------------------------------------
# in-memory patching
# --------------------------------------------------------------------------------------------------------------------
_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def apply_unified_diff(text: str, diff: str, *, name: str = "<text>") -> str:
    """Apply a single-file unified diff (exact context, no fuzz) to ``text``.  Raises if any hunk's old lines do not match at the stated line."""
    src = text.splitlines(keepends=True)
    dl = diff.splitlines(keepends=True)
    i = 0
    while i < len(dl) and not dl[i].startswith("@@"):
        i += 1
    out: list[str] = []
    pos = 0
    while i < len(dl):
        m = _HUNK.match(dl[i])
        if not m:
            raise ValueError(f"{name}: malformed hunk header {dl[i]!r}")
        start = int(m.group(1)) - 1
        i += 1
        old, new = [], []
        while i < len(dl) and not dl[i].startswith("@@"):
            tag, body = dl[i][:1], dl[i][1:]
            if tag == " ":
                old.append(body); new.append(body)
            elif tag == "-":
                old.append(body)
            elif tag == "+":
                new.append(body)
            elif tag == "\\" or dl[i].strip() == "":
                pass
            else:
                raise ValueError(f"{name}: unexpected diff line {dl[i]!r}")
            i += 1
        if src[start:start + len(old)] != old:
            raise ValueError(f"{name}: hunk at line {start + 1} does not match the pinned source")
        out.extend(src[pos:start]); out.extend(new)
        pos = start + len(old)
    out.extend(src[pos:])
    return "".join(out)


def patched_source(repo: Path, rel: str) -> str:
    """Source text of ``repo/rel`` after the reviewed patch for it (pre-image and post-image sha256 are both enforced)."""
    spec = PATCHES[rel]
    raw = (repo / rel).read_bytes()
    if _sha256_bytes(raw) != spec["pre"]:
        raise RuntimeError(f"{repo / rel} does not match the pinned pre-image of {spec['diff']}")
    out = apply_unified_diff(raw.decode("utf-8"), (patches_dir() / spec["diff"]).read_text(), name=rel)
    if _sha256_bytes(out.encode("utf-8")) != spec["post"]:
        raise RuntimeError(f"patched {rel} does not match the reviewed post-image of {spec['diff']}")
    return out


class _PatchedLoader(importlib.abc.SourceLoader):
    def __init__(self, fullname: str, path: str, source: str):
        self._fullname, self._path, self._source = fullname, path, source

    def get_filename(self, fullname):
        return self._path

    def get_data(self, path):
        return self._source.encode("utf-8")


class _PatchFinder(importlib.abc.MetaPathFinder):
    """Serve the patched text of selected clone modules; ``__file__`` still points at the (unmodified) clone file."""

    def __init__(self, repo: Path):
        self.sources = {"models." + Path(rel).stem: (str(repo / rel), patched_source(repo, rel)) for rel in PATCHES}

    def find_spec(self, fullname, path=None, target=None):
        hit = self.sources.get(fullname)
        if hit is None:
            return None
        return importlib.util.spec_from_file_location(fullname, hit[0], loader=_PatchedLoader(fullname, *hit))


def _stub_package(name: str, path: Path) -> types.ModuleType:
    m = types.ModuleType(name)
    m.__path__ = [str(path)]          # namespace-like package: its upstream __init__.py (global Hydra initialisation) is NOT executed
    m.__package__ = name
    sys.modules[name] = m
    return m


@contextlib.contextmanager
def _sam_mamba_namespace(repo: Path, sam2_repo: Path):
    """Within the context: ``models.*`` / ``configs.*`` resolve to the Sam-Mamba clone (CDNet/CDDecoder patched in memory) and ``sam2.*`` to the
    pinned facebookresearch/sam2 clone.  sys.modules / sys.path / sys.meta_path are restored afterwards."""
    flag = sys.dont_write_bytecode
    sys.dont_write_bytecode = True          # never write .pyc into the (read-only by policy) clones
    finder = _PatchFinder(repo)
    try:
        with _upstream_packages(repo, prefixes=_PRIVATE_PREFIXES):
            _stub_package("sam2", sam2_repo / "sam2")
            sys.meta_path.insert(0, finder)
            try:
                yield
            finally:
                sys.meta_path.remove(finder)
    finally:
        sys.dont_write_bytecode = flag


# --------------------------------------------------------------------------------------------------------------------
# checkpoint <-> trunk identity
# --------------------------------------------------------------------------------------------------------------------
_TRUNK_PREFIX = "image_encoder.trunk."


def _trunk_key_map(ckpt_keys) -> dict[str, str]:
    """checkpoint key ``image_encoder.trunk.blocks.N.X`` -> model key ``encoder_sam.blocks.N.block.X`` (Adapter wraps each block)."""
    out = {}
    for k in ckpt_keys:
        if not k.startswith(_TRUNK_PREFIX):
            continue
        r = k[len(_TRUNK_PREFIX):]
        m = re.match(r"blocks\.(\d+)\.(.*)$", r)
        out[k] = f"encoder_sam.blocks.{m.group(1)}.block.{m.group(2)}" if m else f"encoder_sam.{r}"
    return out


def verify_trunk_identity(model: nn.Module, ckpt_path: Path | None = None) -> dict:
    """Assert that ALL 298 trunk tensors of the SAM2-B+ checkpoint are present in ``model.encoder_sam`` bit-for-bit (dtype, shape, values),
    that nothing else in the encoder is unaccounted for except the 96 adapter tensors, and that the trunk is frozen / adapters trainable."""
    info = verify_sam2_checkpoint(ckpt_path)
    sd = torch.load(info["path"], map_location="cpu", weights_only=True)["model"]
    kmap = _trunk_key_map(sd.keys())
    if len(kmap) != EXPECTED_TRUNK_TENSORS:
        raise RuntimeError(f"expected {EXPECTED_TRUNK_TENSORS} trunk tensors in the SAM2 checkpoint, found {len(kmap)}")
    msd = model.state_dict()
    bad = []
    for ck, mk in kmap.items():
        if mk not in msd:
            bad.append(f"missing {mk}")
        else:
            a, b = msd[mk].detach().cpu(), sd[ck]
            if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
                bad.append(f"differs {mk}")
    if bad:
        raise RuntimeError(f"SAM2 trunk weights NOT loaded identically ({len(bad)}/{len(kmap)}): {bad[:5]}")
    enc_keys = [k for k in msd if k.startswith("encoder_sam.")]
    adapter_keys = [k for k in enc_keys if ".prompt_learn." in k]
    extra = set(enc_keys) - set(kmap.values()) - set(adapter_keys)
    if extra or len(adapter_keys) != EXPECTED_ADAPTER_TENSORS:
        raise RuntimeError(f"unexpected encoder tensors: extra={sorted(extra)[:5]} adapters={len(adapter_keys)} (expected {EXPECTED_ADAPTER_TENSORS})")
    named = dict(model.named_parameters())
    for k in kmap.values():
        if k in named and named[k].requires_grad:
            raise RuntimeError(f"frozen SAM2 trunk parameter {k} has requires_grad=True")
    if not all(named[k].requires_grad for k in adapter_keys):
        raise RuntimeError("adapter parameters must be trainable")
    return {**{k: v for k, v in info.items() if k != "verified"}, "trunk_tensors_expected": EXPECTED_TRUNK_TENSORS,
            "trunk_tensors_loaded": len(kmap), "trunk_tensors_bit_identical": len(kmap), "adapter_tensors": len(adapter_keys)}


# --------------------------------------------------------------------------------------------------------------------
# upstream loss (imported untouched)
# --------------------------------------------------------------------------------------------------------------------
_LOVASZ: dict[str, Any] = {}


def _lovasz_softmax():
    if "fn" not in _LOVASZ:
        repo = source_dir()
        want = SAM_MAMBA_FILE_SHA256["utils_func/lovasz_loss.py"]
        p = repo / "utils_func" / "lovasz_loss.py"
        if _sha256_bytes(p.read_bytes()) != want:
            raise RuntimeError(f"{p} does not match the pinned sha256")
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)       # upstream uses `classes is 'present'` (works: interned literal)
            flag, sys.dont_write_bytecode = sys.dont_write_bytecode, True
            try:
                _LOVASZ["fn"] = _load_file("cdbench_sam_mamba_lovasz", p).lovasz_softmax
            finally:
                sys.dont_write_bytecode = flag
    return _LOVASZ["fn"]


# --------------------------------------------------------------------------------------------------------------------
# adapter
# --------------------------------------------------------------------------------------------------------------------
class SAMMambaAdapter(BCDModelAdapter):
    """SAM-Mamba (Hiera-B+ only: the decoder hard-codes encoder_dims [112,224,448,896])."""
    output_kind = "logits2"
    native_threshold = 0.5      # argmax over the 2 classes == z_changed - z_unchanged > 0

    def __init__(self, model_cfg: dict | None = None):
        self.model_cfg = model_cfg or {}
        arch = self.model_cfg.get("arch", {}) or {}
        if arch.get("variant", "hiera_b_plus") != "hiera_b_plus":
            raise ValueError("SAM-Mamba is Base+ only (decoder hard-codes encoder_dims=[112,224,448,896]); got arch.variant="
                             f"{arch.get('variant')!r}")
        if self.model_cfg.get("decoder_pretrained") is not None:
            raise NotImplementedError(
                "decoder_pretrained is unsupported: the original SAM-Mamba code never loads VSSM/ChangeMamba weights into the decoder "
                "(CDMain(pretrained=...) is silently dropped), so the decoder is always randomly initialised.  Set decoder_pretrained: null.")
        wcfg = (self.model_cfg.get("weights", {}) or {}).get("sam2", {}) or {}
        for key, const in (("sha256", SAM2_WEIGHT_SHA256), ("url", SAM2_WEIGHT_URL)):
            if wcfg.get(key, const) != const:
                raise ValueError(f"weights.sam2.{key} in the model YAML ({wcfg.get(key)!r}) disagrees with the pinned value in the adapter ({const!r})")
        lc = self.model_cfg.get("loss", {}) or {}
        self.ignore_index = int(lc.get("ce_ignore_index", 255))      # train.py:106
        self.lovasz_weight = float(lc.get("lovasz_weight", 0.75))     # train.py:109
        self._build_info: dict = {}

    # ------------------------------------------------------------------ model
    def build_model(self, config: dict) -> nn.Module:
        """Return the model on the CPU (the engine moves it with .to(device)).  Decoder + adapters + head are randomly initialised
        (the engine seeds torch before calling this); the trunk is the verified SAM2-B+ checkpoint."""
        ckpt = verify_sam2_checkpoint(sam2_checkpoint_path(self.model_cfg))
        repo, sam2_repo = source_dir(), sam2_upstream_dir()
        heads = _check_sources(repo, sam2_repo)
        import hydra
        with _sam_mamba_namespace(repo, sam2_repo):
            cdnet = importlib.import_module("models.CDNet")
            get_config = importlib.import_module("configs.config").get_config
            # exactly the kwargs of train.py:Trainer.__init__ (config from configs/vssm.yaml + configs/config.py defaults); NO `pretrained`
            c = get_config(argparse.Namespace(cfg=str(repo / "configs" / "vssm.yaml"), opts=None))
            V = c.MODEL.VSSM
            kw = dict(
                patch_size=V.PATCH_SIZE, in_chans=V.IN_CHANS, num_classes=c.MODEL.NUM_CLASSES, depths=V.DEPTHS, dims=V.EMBED_DIM,
                ssm_d_state=V.SSM_D_STATE, ssm_ratio=V.SSM_RATIO, ssm_rank_ratio=V.SSM_RANK_RATIO,
                ssm_dt_rank=("auto" if V.SSM_DT_RANK == "auto" else int(V.SSM_DT_RANK)), ssm_act_layer=V.SSM_ACT_LAYER,
                ssm_conv=V.SSM_CONV, ssm_conv_bias=V.SSM_CONV_BIAS, ssm_drop_rate=V.SSM_DROP_RATE, ssm_init=V.SSM_INIT,
                forward_type=V.SSM_FORWARDTYPE, mlp_ratio=V.MLP_RATIO, mlp_act_layer=V.MLP_ACT_LAYER, mlp_drop_rate=V.MLP_DROP_RATE,
                drop_path_rate=c.MODEL.DROP_PATH_RATE, patch_norm=V.PATCH_NORM, norm_layer=V.NORM_LAYER,
                downsample_version=V.DOWNSAMPLE, patchembed_version=V.PATCHEMBED, gmlp=V.GMLP, use_checkpoint=c.TRAIN.USE_CHECKPOINT)
            # Explicit Hydra initialisation (replaces upstream's missing initialisation): the config dir shipped with Sam-Mamba, as a context
            # manager so the global Hydra state is restored afterwards.
            with hydra.initialize_config_dir(config_dir=str((repo / "sam2_configs").resolve()), version_base="1.2"):
                model = cdnet.CDMain(sam2_config_name=SAM2_CONFIG_NAME, sam2_checkpoint=ckpt["path"], **kw)
        trunk = verify_trunk_identity(model, Path(ckpt["path"]))
        n_total = sum(p.numel() for p in model.parameters())
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self._build_info = {"sam2_checkpoint": trunk, "git_heads": heads, "params_total": n_total, "params_trainable": n_train}
        return model

    # ------------------------------------------------------------------ forward
    def forward(self, model: nn.Module, image_t1: torch.Tensor, image_t2: torch.Tensor) -> Any:
        # fp32 regardless of the engine's autocast setting (upstream trains fp32; the selective-scan kernel is not validated for bf16/fp16)
        with torch.autocast(device_type=image_t1.device.type, enabled=False):
            return model(image_t1.float(), image_t2.float())

    def final_prediction(self, outputs: Any) -> torch.Tensor:
        return outputs                      # [B,2,H,W] class logits (class 1 = changed)

    # ------------------------------------------------------------------ loss
    def compute_loss(self, outputs: Any, target: torch.Tensor, config: dict) -> dict[str, torch.Tensor]:
        """train.py:106-109: CE(ignore_index=255) + 0.75 * lovasz_softmax(softmax(logits, 1), labels, ignore=255); labels [B,H,W] long."""
        lovasz = _lovasz_softmax()
        with torch.autocast(device_type=outputs.device.type, enabled=False):
            logits = outputs.float()
            y = target.squeeze(1).round().long().contiguous() if target.ndim == 4 else target.round().long()
            ce = F.cross_entropy(logits, y, ignore_index=self.ignore_index)
            lov = lovasz(F.softmax(logits, dim=1), y, ignore=self.ignore_index)
            total = ce + self.lovasz_weight * lov
        return {"total": total, "ce": ce.detach(), "lovasz": lov.detach()}

    # ------------------------------------------------------------------ optimiser / weights
    def get_optimizer_groups(self, model: nn.Module, config: dict) -> list[dict]:
        """ONLY the trainable parameters (adapters + decoder + head, ~20.3 M).  The frozen SAM2 trunk is never given to the optimiser.
        lr / weight decay come from the protocol (standardized: configs/training/default_200epochs.yaml; native:
        configs/training/original_protocols/sam_mamba_hiera_base.yaml = AdamW lr 1e-4 wd 5e-4)."""
        params = [p for n, p in model.named_parameters() if p.requires_grad]
        frozen_in = [n for n, p in model.named_parameters() if not p.requires_grad and n.startswith("encoder_sam.") and ".prompt_learn." in n]
        if frozen_in:
            raise RuntimeError(f"adapter parameters are frozen: {frozen_in[:3]}")
        return [{"params": params, "name": "adapters+decoder+head"}]

    def load_pretrained(self, model: nn.Module, path: str) -> None:
        """Load a full SAM-Mamba checkpoint (state_dict of CDMain, optionally under 'model').  STRICT (a VSSM/ChangeMamba/SAM2 file is
        rejected by its keys); afterwards the frozen trunk must still equal the verified SAM2 checkpoint."""
        state = torch.load(path, map_location="cpu")
        state = state.get("model", state) if isinstance(state, dict) and "model" in state else state
        model.load_state_dict(state, strict=True)
        verify_trunk_identity(model, sam2_checkpoint_path(self.model_cfg))

    def get_model_metadata(self) -> dict:
        meta = {**super().get_model_metadata(), "name": "sam_mamba_hiera_base",
                "source": {"url": SAM_MAMBA_URL, "commit": SAM_MAMBA_COMMIT},
                "sam2_upstream": {"url": SAM2_URL, "commit": SAM2_COMMIT, "note": "imported privately; vendored sam2/ of Sam-Mamba is incomplete"},
                "patches": {rel: {"diff": s["diff"], "pre_sha256": s["pre"], "post_sha256": s["post"]} for rel, s in PATCHES.items()},
                "decoder_pretrained": None,
                "decoder_init": "random (upstream never loads VSSM/ChangeMamba weights)",
                "encoder": "frozen SAM2 Hiera-B+ trunk (298 tensors, bit-identical to the checkpoint) + 24 trainable adapters",
                "loss": f"upstream train.py: CE(ignore_index={self.ignore_index}) + {self.lovasz_weight} * lovasz_softmax(softmax, ignore={self.ignore_index})",
                "forward_precision": "fp32 (autocast disabled inside forward)",
                "model_selection": "validation F1 in the shared engine (upstream test-split selection is not used)"}
        try:
            meta["sam2_checkpoint"] = verify_sam2_checkpoint(sam2_checkpoint_path(self.model_cfg))
        except Exception as e:                        # metadata must not hide the failure but also must not mask build_model's own error
            meta["sam2_checkpoint"] = {"verified": False, "error": f"{type(e).__name__}: {str(e)[:300]}", "url": SAM2_WEIGHT_URL,
                                       "expected_sha256": SAM2_WEIGHT_SHA256}
        if self._build_info:
            meta["build"] = self._build_info
        return meta
