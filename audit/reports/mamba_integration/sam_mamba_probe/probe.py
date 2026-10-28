import sys, os, time, json, argparse, collections
CLONE='/marc-projects/hsi/cd-models/third_party/src_mamba/Sam-Mamba'
sys.path.insert(0, CLONE); sys.path.append('/tmp/claude-3886/shim')
os.chdir('/tmp/claude-3886/work')
import torch, torch.nn as nn
sys.dont_write_bytecode = True
from configs.config import get_config
ns = argparse.Namespace(cfg=CLONE+'/configs/vssm.yaml', opts=None)
config = get_config(ns)
print('cfg VSSM:', config.MODEL.VSSM.DEPTHS, config.MODEL.VSSM.EMBED_DIM, config.MODEL.VSSM.SSM_D_STATE, config.MODEL.VSSM.SSM_FORWARDTYPE, config.MODEL.VSSM.NORM_LAYER, config.MODEL.VSSM.DOWNSAMPLE, config.MODEL.VSSM.PATCHEMBED, config.MODEL.DROP_PATH_RATE, 'NUM_CLASSES', config.MODEL.NUM_CLASSES)

# --- replicate the code's build_sam2 call without the hard-coded Windows paths / uninitialised hydra
import hydra
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
import sam2.build_sam as bs
orig = bs.build_sam2
def patched(cfg_file, ckpt=None, **kw):
    print('[probe] CDMain requested cfg=%r ckpt=%r' % (cfg_file, ckpt))
    if not GlobalHydra.instance().is_initialized():
        initialize_config_dir(config_dir=CLONE+'/sam2_configs', version_base='1.2')
    return orig('sam2_hiera_b+', '/marc-projects/hsi/cd-models/pretrained/cache/sam2_hiera_base_plus.pt', **kw)
import models.CDNet as CDNet
# first show the unpatched behaviour
try:
    CDNet.CDMain(norm_layer='ln', ssm_act_layer='silu', mlp_act_layer='gelu')
except Exception as e:
    print('[probe] UNPATCHED CDMain fails:', type(e).__name__, str(e)[:200])
CDNet.build_sam2 = patched
from models.CDNet import CDMain
def mk(pretrained):
    return CDMain(pretrained=pretrained, patch_size=config.MODEL.VSSM.PATCH_SIZE, in_chans=config.MODEL.VSSM.IN_CHANS,
        num_classes=config.MODEL.NUM_CLASSES, depths=config.MODEL.VSSM.DEPTHS, dims=config.MODEL.VSSM.EMBED_DIM,
        ssm_d_state=config.MODEL.VSSM.SSM_D_STATE, ssm_ratio=config.MODEL.VSSM.SSM_RATIO, ssm_rank_ratio=config.MODEL.VSSM.SSM_RANK_RATIO,
        ssm_dt_rank=("auto" if config.MODEL.VSSM.SSM_DT_RANK=="auto" else int(config.MODEL.VSSM.SSM_DT_RANK)),
        ssm_act_layer=config.MODEL.VSSM.SSM_ACT_LAYER, ssm_conv=config.MODEL.VSSM.SSM_CONV, ssm_conv_bias=config.MODEL.VSSM.SSM_CONV_BIAS,
        ssm_drop_rate=config.MODEL.VSSM.SSM_DROP_RATE, ssm_init=config.MODEL.VSSM.SSM_INIT, forward_type=config.MODEL.VSSM.SSM_FORWARDTYPE,
        mlp_ratio=config.MODEL.VSSM.MLP_RATIO, mlp_act_layer=config.MODEL.VSSM.MLP_ACT_LAYER, mlp_drop_rate=config.MODEL.VSSM.MLP_DROP_RATE,
        drop_path_rate=config.MODEL.DROP_PATH_RATE, patch_norm=config.MODEL.VSSM.PATCH_NORM, norm_layer=config.MODEL.VSSM.NORM_LAYER,
        downsample_version=config.MODEL.VSSM.DOWNSAMPLE, patchembed_version=config.MODEL.VSSM.PATCHEMBED, gmlp=config.MODEL.VSSM.GMLP,
        use_checkpoint=config.TRAIN.USE_CHECKPOINT)
t=time.time()
m = mk(None).cuda()
print('built in %.1fs'%(time.time()-t))
tot=sum(p.numel() for p in m.parameters()); tr=sum(p.numel() for p in m.parameters() if p.requires_grad)
print('params total %.2fM trainable %.2fM'%(tot/1e6,tr/1e6))
print('top-level children:', [(n, sum(p.numel() for p in c.parameters())/1e6) for n,c in m.named_children()])
from models.vmamba import VSSBlock, VSSM
print('VSSM instances:', sum(isinstance(x,VSSM) for x in m.modules()), ' VSSBlock instances:', sum(isinstance(x,VSSBlock) for x in m.modules()))
print('Hiera blocks:', len(m.encoder_sam.blocks))
# pretrained kwarg effect: build with a bogus path -> must not fail if unused
try:
    m2 = mk('/nonexistent/vssm.pth'); print('bogus pretrained path accepted silently => kwarg unused'); del m2
except Exception as e: print('bogus pretrained raised', e)
torch.cuda.reset_peak_memory_stats()
m.eval()
for shape in [(1,3,256,256),(2,3,256,256),(1,3,512,512)]:
    x1=torch.randn(*shape).cuda(); x2=torch.randn(*shape).cuda()
    try:
        with torch.no_grad(): y=m(x1,x2)
        print('fwd', shape, '->', tuple(y.shape), y.dtype, 'peakMB %.0f'%(torch.cuda.max_memory_allocated()/2**20))
    except Exception as e:
        print('fwd', shape, 'FAILED', type(e).__name__, str(e)[:300])
# train step
m.train()
x1=torch.randn(2,3,256,256).cuda(); x2=torch.randn(2,3,256,256).cuda()
y=m(x1,x2); import torch.nn.functional as F
lab=torch.randint(0,2,(2,256,256)).cuda()
loss=F.cross_entropy(y,lab); loss.backward()
print('train step ok loss', float(loss), 'peakMB %.0f'%(torch.cuda.max_memory_allocated()/2**20))
# frozen check
print('encoder trunk params requires_grad:', collections.Counter((('adapter' if 'prompt_learn' in n else 'trunk'), p.requires_grad) for n,p in m.encoder_sam.named_parameters()))
# batch-dependence: BN in train mode, batch of 1 train?
sd = m.state_dict()
torch.save({k:v.shape for k,v in sd.items()}, '/tmp/claude-3886/work/cdmain_shapes.pt')
print('state_dict tensors', len(sd), 'keys sample', list(sd)[:3], list(sd)[-3:])
# --- SAM2 ckpt vs encoder trunk
ck = torch.load('/marc-projects/hsi/cd-models/pretrained/cache/sam2_hiera_base_plus.pt', map_location='cpu')['model']
print('sam2 ckpt total keys', len(ck), 'trunk keys', sum(k.startswith('image_encoder.trunk.') for k in ck))
trunk_sd = {k[len('image_encoder.trunk.'):]:v for k,v in ck.items() if k.startswith('image_encoder.trunk.')}
# map into wrapped model: blocks.N.X -> blocks.N.block.X
def wrap(k):
    if k.startswith('blocks.'):
        p=k.split('.'); return '.'.join(p[:2]+['block']+p[2:])
    return k
match=0; mism=[]; 
msd = m.encoder_sam.state_dict()
for k,v in trunk_sd.items():
    wk=wrap(k)
    if wk in msd and msd[wk].shape==v.shape and torch.equal(msd[wk].cpu(), v): match+=1
    else: mism.append(k)
print('trunk tensors in ckpt', len(trunk_sd), 'identical in built CDMain.encoder_sam:', match, 'mismatch', len(mism), mism[:3])
print('adapter-only keys in model:', sum('prompt_learn' in k for k in msd))
