"""Render the mixed-split final figure from stored inference outputs."""
import json
import sys
from pathlib import Path

import numpy as np
import cv2
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import render_publication_variants as q

sys.path.insert(0, str(q.REPO / "src"))
from cdbench.metrics import extract_boundary, boundary_f1_single

out = q.PAPER_OUT.parents[1] / "figures/qualitative"
high_change = "--high-change" in sys.argv
cached = json.loads((out/"triple_inventory.json").read_text()) if high_change else {}
if high_change:
    out = out / "high_change"
out.mkdir(exist_ok=True, parents=True)
fig = q.plt.figure(figsize=(7.1, 8.8))
grid = fig.add_gridspec(15, 8, height_ratios=([.52,1,1,1,1]*3),
                        left=.029,right=.998,bottom=.033,top=.998,wspace=.025,hspace=.025)
inventory, manifest, ranks = {}, [], {}
for block,ds in enumerate(("dsifn","sysu","levir_plus")):
    split=q.SPLIT[ds]
    names=q.models(ds,5)
    ranked={}
    packed={}
    info={}
    gt_caches={}
    for m in names:
        path=q.NPZ.get((ds,m))
        if path:
            with np.load(path) as data:
                stems=data["stems"].astype(str)
                packed[m]=dict(zip(stems,data["packed"]))
                info[m]={k:str(data[k].item()) for k in data.files if data[k].ndim==0}
                assert len(packed[m])==len(stems)
            info[m]["prediction"]=str(path)
            ref=path.with_name("gt_orbit.npz" if m=="ORBIT-Mamba" else "gt.npz")
            if ref not in gt_caches:
                with np.load(ref) as data:
                    gt_caches[ref]=dict(zip(data["stems"].astype(str),data["packed"]))
            if m!="ORBIT-Mamba":
                evidence=path.with_suffix(".verify.json")
                ranked[m]=dict(f1=json.loads(evidence.read_text())["f1"],record=str(evidence))
        else:
            folder=q.PNG_DIR[ds,m]
            evidence=folder.parents[1]/"metrics_test.json"
            record=json.loads(evidence.read_text())
            info[m]={k:record[k] for k in ("threshold","checkpoint","model")}
            info[m]["prediction"]=str(folder)
            ranked[m]=dict(f1=record["f1"],record=str(evidence))
    names=sorted(ranked,key=lambda m:-ranked[m]["f1"])+["ORBIT-Mamba"]
    assert len(names)==5
    display=lambda m:"EGAFNet" if m=="AEGFNet" else m
    ranks[ds]={"split":split,"available_baselines":[dict(model=display(m),**ranked[m]) for m in names[:-1]]}
    def load(stem,m):
        if m in packed:
            return np.unpackbits(packed[m][stem]).reshape(256,256).astype(bool),info[m]["prediction"]
        filename=f"test_{int(stem):06d}_pred.png" if ds=="sysu" else stem+"_pred.png"
        path=Path(info[m]["prediction"])/filename
        with q.Image.open(path) as im:
            raw=np.asarray(im.convert("L"))
        assert raw.shape==(256,256) and np.isin(raw,[0,1,255]).all()
        return raw>0,str(path)
    rows=cached.get(ds,[])
    indices=q.index_files(ds)
    for stem in ([] if high_change else sorted(set.intersection(*(set(index) for index in indices),*(set(index) for index in packed.values())))):
        g=q.gt_mask(q.files(ds,stem)[2])
        bits=np.packbits(g)
        raw=np.asarray(q.Image.open(q.files(ds,stem)[2]).convert("L"))
        cv_gt=cv2.resize(raw,(256,256),interpolation=cv2.INTER_NEAREST)>(0 if raw.max()<=1 else 127)
        if not all(np.array_equal(bits,cache[stem]) or np.array_equal(np.packbits(cv_gt),cache[stem]) for cache in gt_caches.values()):
            rows.append(dict(id=stem,split=split,gt_verified=False,suitable=False,
                             reason="Source resize differs from inference ground truth"))
            continue
        scores={}
        # A radius-2 digital disk gives the same <=2 Euclidean match set
        # as the evaluator distance transform for this fixed tolerance.
        disk=np.array([[0,0,1,0,0],[0,1,1,1,0],[1,1,1,1,1],[0,1,1,1,0],[0,0,1,0,0]],np.uint8)
        gb=extract_boundary(g).astype("uint8")
        near_gt=cv2.dilate(gb,disk)
        for m in names:
            p,_=load(stem,m)
            den=int(g.sum()+p.sum())
            pb=extract_boundary(p).astype("uint8")
            precision=(pb & near_gt).sum()/max(1,pb.sum())
            recall=(gb & cv2.dilate(pb,disk)).sum()/max(1,gb.sum())
            bf=float(2*precision*recall/(precision+recall)) if precision+recall else 0.
            if not rows: assert np.isclose(bf,boundary_f1_single(p,g)["bf1"])
            scores[display(m)]=dict(f1=float(2*(p&g).sum()/den) if den else None,bf1=bf)
        rows.append(dict(id=stem,split=split,dimensions=[256,256],change_pct=100*g.mean(),
                         complete=True,gt_verified=True,suitable=bool(.08<=g.mean()<=.65),scores=scores))
    inventory[ds]=rows
    pool=[r for r in rows if r["suitable"]]
    orbit=lambda r:r["scores"]["ORBIT-Mamba"]
    typical=np.median([orbit(r)["f1"] for r in pool])
    first=min(pool,key=lambda r:abs(orbit(r)["f1"]-typical))
    pool.remove(first)
    second=min(pool,key=lambda r:orbit(r)["bf1"])
    reason="nearest median F1"
    if high_change:
        target={"dsifn":"12","sysu":"00524","levir_plus":"train_711_y0768_x0768"}[ds]
        first=next(r for r in rows if r["id"]==target)
        reason="Illustrative high-change tile with ORBIT F1 >= 0.80 and a positive lead over every displayed baseline"
    label=q.LABEL[ds]+(" (validation)" if ds=="levir_plus" else " (test)")
    for k,title in enumerate(["T1","T2","GT"]+[display(m) for m in names]):
        ax=fig.add_subplot(grid[block*5,k]); ax.axis("off")
        if k==0: ax.text(0,.94,label,weight="bold",fontsize=7,va="top")
        ax.text(.5,.10,title.replace("SAM2-LoRA","SAM2-\nLoRA"),ha="center",va="bottom",weight="bold",fontsize=5.8)
    for j,r in enumerate([first,second]):
        stem=r["id"]; pa,pb,pg=q.files(ds,stem)
        assert len({q.Image.open(path).size for path in (pa,pb,pg)})==1
        a,b,g=q.rgb(pa),q.rgb(pb),q.gt_mask(pg)
        gb=extract_boundary(g).astype(bool)
        ref=(b*.32).astype("uint8"); ref[gb]=q.COL["gt"]
        top=[a,b,np.repeat(g[:,:,None],3,axis=2).astype("uint8")*255]; bottom=[None,None,ref]
        sources={}
        for m in names:
            p,path=load(stem,m); edge=extract_boundary(p).astype(bool)
            overlay=ref.copy(); overlay[edge]=q.COL["pred"]; overlay[edge&gb]=q.COL["overlap"]
            top.append(q.error_map(p,g)); bottom.append(overlay)
            sources[display(m)]=dict(info[m],prediction=path,lookup=stem)
        letter=chr(97+block*2+j)
        manifest.append(dict(dataset=ds,letter=letter,reason=[reason,"lowest boundary F1"][j],
                             T1=str(pa),T2=str(pb),GT=str(pg),models=sources,**r))
        for h,panels in enumerate([top,bottom]):
            for k,panel in enumerate(panels):
                if panel is None: continue
                ax=fig.add_subplot(grid[block*5+1+j*2+h,k])
                q.draw_cell(ax,panel,k==7,.65)
                if h==k==0: ax.text(-.04,.5,f"({letter})",ha="right",transform=ax.transAxes,fontsize=6,weight="bold")
    print(ds,len(rows),first["id"],second["id"],flush=True)
handles=[Patch(facecolor=np.array(q.COL[n])/255,edgecolor=".4",linewidth=.3,label=n.upper()) for n in ("tp","tn","fp","fn")]
handles += [Line2D([],[],color=np.array(q.COL[k])/255,lw=2,label=v) for k,v in [("gt","Reference"),("pred","Prediction"),("overlap","Exact overlap")]]
fig.legend(handles=handles,ncol=7,loc="lower center",frameon=False,fontsize=7)
for name,obj in [("triple_inventory",inventory),("triple_selection_provenance",manifest),("triple_model_ranking",ranks)]:
    (out/(name+".json")).write_text(json.dumps(obj))
for ext in ("png","pdf"):
    fig.savefig(out/("qual_triple_dsifn_sysu_levir."+ext),dpi=600)
