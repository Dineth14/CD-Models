import sys, os, argparse, collections, re
CLONE='/marc-projects/hsi/cd-models/third_party/src_mamba/Sam-Mamba'
sys.path.insert(0, CLONE); os.chdir('/tmp/claude-3886/work'); sys.dont_write_bytecode=True
import torch, warnings; warnings.filterwarnings('ignore')
from configs.config import get_config
from models.vmamba import VSSM, VSSBlock, LayerNorm2d
config = get_config(argparse.Namespace(cfg=CLONE+'/configs/vssm.yaml', opts=None))
V=config.MODEL.VSSM
import torch.nn as nn
def build():
    norm = dict(ln=nn.LayerNorm, ln2d=LayerNorm2d, bn=nn.BatchNorm2d)[V.NORM_LAYER.lower()]
    return VSSM(patch_size=V.PATCH_SIZE, in_chans=V.IN_CHANS, num_classes=config.MODEL.NUM_CLASSES, depths=V.DEPTHS, dims=V.EMBED_DIM,
        ssm_d_state=V.SSM_D_STATE, ssm_ratio=V.SSM_RATIO, ssm_rank_ratio=V.SSM_RANK_RATIO,
        ssm_dt_rank=("auto" if V.SSM_DT_RANK=="auto" else int(V.SSM_DT_RANK)), ssm_act_layer=V.SSM_ACT_LAYER, ssm_conv=V.SSM_CONV,
        ssm_conv_bias=V.SSM_CONV_BIAS, ssm_drop_rate=V.SSM_DROP_RATE, ssm_init=V.SSM_INIT, forward_type=V.SSM_FORWARDTYPE,
        mlp_ratio=V.MLP_RATIO, mlp_act_layer=V.MLP_ACT_LAYER, mlp_drop_rate=V.MLP_DROP_RATE, drop_path_rate=config.MODEL.DROP_PATH_RATE,
        patch_norm=V.PATCH_NORM, norm_layer=V.NORM_LAYER, downsample_version=V.DOWNSAMPLE, patchembed_version=V.PATCHEMBED, gmlp=V.GMLP, use_checkpoint=False)
tgt = build()
tsd = tgt.state_dict()
print('TARGET repo-config VSSM: tensors', len(tsd), 'params %.2fM'%(sum(p.numel() for p in tgt.parameters())/1e6))
files = sys.argv[1:]
for f in files:
    ck = torch.load(f, map_location='cpu', weights_only=False)
    top = list(ck.keys()) if isinstance(ck, dict) else type(ck)
    sd = ck['model'] if 'model' in ck else ck
    ok = [k for k in sd if k in tsd and tsd[k].shape==sd[k].shape]
    shp = [(k, tuple(sd[k].shape), tuple(tsd[k].shape)) for k in sd if k in tsd and tsd[k].shape!=sd[k].shape]
    unexp = [k for k in sd if k not in tsd]
    miss = [k for k in tsd if k not in sd]
    print('\n==', os.path.basename(f), 'top-level keys', top if isinstance(top,list) else top, 'n_tensors', len(sd))
    print(' exact key+shape matches: %d / target %d (ckpt %d)'%(len(ok), len(tsd), len(sd)))
    print(' shape mismatches:', len(shp)); [print('   ',s) for s in shp[:6]]
    print(' unexpected (in ckpt, not target):', len(unexp), unexp[:6])
    print(' missing (in target, not ckpt):', len(miss), miss[:6])
    # infer ckpt config
    for k in ['patch_embed.0.weight','layers.0.blocks.0.op.A_logs','layers.0.blocks.0.op.x_proj_weight','layers.0.blocks.0.op.in_proj.weight','layers.0.blocks.0.op.conv2d.weight','layers.0.blocks.0.op.conv2d.bias','layers.0.blocks.0.mlp.fc1.weight','layers.0.downsample.1.weight','layers.0.downsample.0.weight','layers.1.downsample.1.weight', 'layers.0.blocks.0.op.out_norm.weight','layers.0.blocks.0.op.dt_projs_weight']:
        if k in sd: print('   ckpt', k, tuple(sd[k].shape), ' target', tuple(tsd[k].shape) if k in tsd else None)
    nblk = collections.Counter(int(m.group(1)) for k in sd for m in [re.match(r'layers\.(\d+)\.blocks\.0\.norm\.weight',k)] if m)
    depth = [len({int(m.group(1)) for k in sd for m in [re.match(r'layers\.%d\.blocks\.(\d+)\.'%L,k)] if m}) for L in range(4)]
    print('   ckpt depths per stage:', depth)
    print('   sample ckpt keys:', [k for k in sd][:4])
