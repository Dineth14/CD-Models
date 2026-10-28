import torch, re, collections
ck = torch.load('/tmp/claude-3886/vmamba_dl/vssm_base_0229_ckpt_epoch_237.pth', map_location='cpu', weights_only=False)['model']
shp = torch.load('/tmp/claude-3886/work/cdmain_shapes.pt', weights_only=False)
print('CDMain tensors', len(shp), ' ckpt tensors', len(ck))
print('direct exact-key overlap (strict=False as-is):', sum(1 for k in ck if k in shp))
# strip nothing; try any prefix: does any ckpt key appear as a suffix of a CDMain key with same shape?
suf=0; 
for k,v in ck.items():
    for kk,s in shp.items():
        if kk.endswith('.'+k) and tuple(s)==tuple(v.shape): suf+=1; break
print('ckpt keys that are a dotted-suffix of some CDMain key with same shape:', suf)
# block-level: decoder VSSBlocks vs ckpt layers.0.blocks.0
blk = collections.defaultdict(dict)
for kk,s in shp.items():
    m = re.match(r'(decoder\.dec\d\.st_block_\d\.2)\.(.*)', kk)
    if m: blk[m.group(1)][m.group(2)] = tuple(s)
ref = {k[len('layers.0.blocks.0.'):]:tuple(v.shape) for k,v in ck.items() if k.startswith('layers.0.blocks.0.')}
print('ckpt layers.0.blocks.0 has', len(ref), 'tensors; decoder VSSBlocks found:', len(blk))
for name,d in sorted(blk.items()):
    same = sum(1 for k,s in d.items() if ref.get(k)==s)
    print('  %-32s tensors %d, shape-identical to ckpt layers.0.blocks.0: %d'%(name,len(d),same), '' if same==len(d)==len(ref) else ' keys diff: %s'%(sorted(set(d)^set(ref))[:4]))
# all other (non-VSSBlock) decoder params count
vss = sum(len(d) for d in blk.values())
print('decoder tensors inside VSSBlocks', vss, 'of', sum(1 for k in shp if k.startswith('decoder.')), 'decoder tensors; non-VSS decoder params (convs, BN, FDFEM, prompt encoder, ...) have no counterpart in VSSM')
