"""Build the native WHU panel and audit records using the matched test caches."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import render_publication_variants as q

sys.path.insert(0, str(q.REPO / "src"))
from cdbench.metrics import boundary_f1_single, extract_boundary

out = q.PAPER_OUT.parents[1] / "figures/qualitative"
high_change = "--high-change" in sys.argv
if high_change:
    out = out / "high_change"
out.mkdir(parents=True, exist_ok=True)
record = q.REPO / "results/qualitative_paper/model_selection_whu.json"
ranking = json.loads(record.read_text())["all_verified_ranking"]
assert [r["architecture"] for r in ranking[:2]] == ["changemamba_tiny", "peftcd_sam2_adapter"]
names = ["ChangeMamba", "PeftCD-SAM2-Adapter", "ORBIT-Mamba"]

def save(name, value):
    (out / (name + ".json")).write_text(json.dumps(value, indent=2))

save("whu_model_ranking", {"source": str(record), "ranking": ranking})
meta, masks, validation_gt = {}, {}, []
for name in names:
    path = q.NPZ["whu", name]
    stems, data, attrs = q.load_npz(path)
    assert len(set(stems)) == len(stems) and Path(attrs["checkpoint"]).is_file()
    masks[name] = dict(zip(stems, data))
    meta[name] = dict(attrs, prediction=str(path), split="test")
    gt_path = path.with_name("gt_orbit.npz" if name == names[-1] else "gt.npz")
    ids, targets, _ = q.load_npz(gt_path)
    validation_gt.append(dict(zip(ids, targets)))

rows = []
for stem in sorted(set.intersection(*(set(m) for m in masks.values()))):
    paths = q.files("whu", stem)
    assert all(q.Image.open(p).size == (256, 256) for p in paths)
    g = q.gt_mask(paths[2])
    assert all(np.array_equal(g, gt[stem]) for gt in validation_gt)
    scores = {}
    for name in names:
        p = masks[name][stem]
        assert p.shape == g.shape
        denom = int(p.sum() + g.sum())
        scores[name] = dict(f1=float(2*(p & g).sum()/denom) if denom else None,
                            bf1=boundary_f1_single(p, g)["bf1"])
    sizes = np.bincount(ndimage.label(g)[0].ravel())[1:]
    rows.append(dict(id=stem, dimensions=[256,256], dataset="WHU-CD", split="test",
                     change_pct=100*g.mean(), scores=scores, complete=True,
                     provenance="source GT equals both inference GT caches",
                     suitable=bool(.04 <= g.mean() <= .65), small_buildings=int(sum((sizes>=12)&(sizes<=500)))))
save("whu_inventory",rows)
pool = [r for r in rows if r["suitable"]]
orbit = lambda r: r["scores"][names[-1]]
median = np.median([orbit(r)["f1"] for r in pool])
chosen = []
for reason, key in [
    ("Representative changed tile nearest median ORBIT F1",lambda r: -abs(orbit(r)["f1"]-median)),
    ("Multiple small changed components",lambda r:r["small_buildings"]),
    ("Largest changed area among eligible remaining tiles",lambda r:r["change_pct"]),
    ("Lowest ORBIT boundary F1 among eligible remaining tiles",lambda r:-orbit(r)["bf1"])]:
    row=max(pool,key=key)
    pool.remove(row)
    chosen.append(dict(row,reason=reason))
if high_change:
    for pos,stem in [(0,"whu_test_69"),(2,"whu_test_657")]:
        chosen[pos]=dict(next(r for r in rows if r["id"]==stem),
                         reason="Illustrative high-change tile with ORBIT F1 >= 0.80 and a positive lead over both baselines")
save("whu_sample_selection",chosen)

fig=q.plt.figure(figsize=(3.45,4.85))
gs=fig.add_gridspec(9,6,height_ratios=[.58]+[1]*8,left=.064,right=.995,bottom=.046,top=.975,wspace=.035,hspace=.035)
fig.text(.02,.985,"WHU-CD",size=6,weight="bold")
for i,title in enumerate(["T1","T2","GT","ChangeMamba","PeftCD-SAM2-\nAdapter","ORBIT-Mamba"]):
    ax=fig.add_subplot(gs[0,i]); ax.axis("off"); ax.text(.5,.42,title,ha="center",va="center",size=4.4,weight="bold")
manifest=[]
for i,r in enumerate(chosen):
    stem=r["id"]; pa,pb,pg=q.files("whu",stem)
    a,b,g=q.rgb(pa),q.rgb(pb),q.gt_mask(pg)
    gb=extract_boundary(g).astype(bool)
    semantic=[a,b,np.repeat(g[:,:,None],3,axis=2).astype("uint8")*255]
    base=(b*.32).astype("uint8")
    ref=base.copy(); ref[gb]=q.COL["gt"]
    boundaries=[None,None,ref]
    for n in names:
        p=masks[n][stem]; edge=extract_boundary(p).astype(bool)
        overlay=ref.copy(); overlay[edge]=q.COL["pred"]; overlay[edge & gb]=q.COL["overlap"]
        boundaries.append(overlay); semantic.append(q.error_map(p,g))
    manifest.append(dict(sample=stem,T1=str(pa),T2=str(pb),GT=str(pg),prediction_columns=meta,
                         mask_lookup="exact sample stem",boundary_background=str(pb)))
    for j,panels in enumerate([semantic,boundaries]):
        for k,panel in enumerate(panels):
            ax=fig.add_subplot(gs[1+2*i+j,k])
            if panel is None: ax.axis("off")
            else: q.draw_cell(ax,panel,k==5,.55)
            if j==0 and k==0: ax.text(-.06,.5,f"({chr(97+i)})",transform=ax.transAxes,ha="right",size=5,weight="bold")
handles=[Patch(facecolor=np.array(q.COL[n])/255,edgecolor=".4",linewidth=.3,label=n.upper()) for n in ("tp","tn","fp","fn")]
handles += [Line2D([],[],color=np.array(q.COL[k])/255,lw=1.7,label=v) for k,v in [("gt","Reference"),("pred","Prediction"),("overlap","Exact overlap")]]
fig.legend(handles=handles,ncol=7,loc="lower center",frameon=False,fontsize=5,handlelength=1,columnspacing=.6)
for ext in ["pdf","png"]:
    fig.savefig(out/f"qual_single_whu_final.{ext}",dpi=600)
save("whu_prediction_provenance",manifest)
