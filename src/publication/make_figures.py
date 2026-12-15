"""Reproduce the five numerical figures and copy the fixed structural-audit illustration."""
import argparse
import csv
import json
import shutil
from pathlib import Path
from statistics import mean
from decimal import Decimal
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "final"
H, A = "historical_grouped", "alternative_grouped"
GEO, ENR, RAC = "geometry_only", "enriched_interpretable", "geo_plus_rac"
FAMILIES = (GEO, ENR, "geometry_plus_topology", "rac_only", RAC)
NAMES = ("Geo", "Enriched", "Geo+Topo", "RAC", "Geo+RAC")
PROCESSES = ("methane_storage", "postcomb", "precomb", "ngp", "landfill")
PROCESS_LABELS = (r"CH$_4$ storage", r"Post-comb. CO$_2$/N$_2$",
                  r"Pre-comb. CO$_2$/H$_2$", r"NGP CO$_2$/CH$_4$", r"Landfill CO$_2$/CH$_4$")
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})

def read(name):
    path = ROOT / "benchmark/design/PARTITION_AUDIT.csv" if name == "PARTITION_AUDIT" else DATA / (name + ".csv")
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def save(fig, output, name):
    fig.savefig(output / (name + ".pdf"), bbox_inches="tight", pad_inches=.18)
    plt.close(fig)

def panel(ax, letter, x=-.12):
    ax.text(x, 1.03, letter, transform=ax.transAxes, fontsize=21, weight="bold")

def proc(target):
    return PROCESSES[0] if target.startswith("CH4") else next(p for p in PROCESSES if target.startswith(p))

def layer(target):
    return 1 if target.endswith("working_capacity") else 2 if target.endswith("log_selectivity") else 0

def short_target(t):
    s = (t or "")
    s = s.replace("methane_storage_working_capacity", r"CH$_4$ wc")
    s = s.replace("postcomb_working_capacity",        "post wc")
    s = s.replace("precomb_working_capacity",         "pre wc")
    s = s.replace("ngp_working_capacity",             "NGP wc")
    s = s.replace("landfill_working_capacity",        "lf wc")
    s = s.replace("postcomb_log_selectivity",         "post lnS")
    s = s.replace("precomb_log_selectivity",          "pre lnS")
    s = s.replace("ngp_log_selectivity",              "NGP lnS")
    s = s.replace("landfill_log_selectivity",         "lf lnS")
    s = s.replace("postcomb_CO2_", r"post CO$_2$ ")
    s = s.replace("postcomb_N2_",  r"post N$_2$ ")
    s = s.replace("precomb_CO2_",  r"pre CO$_2$ ")
    s = s.replace("precomb_H2_",   r"pre H$_2$ ")
    s = s.replace("ngp_CO2_",      r"NGP CO$_2$ ")
    s = s.replace("ngp_CH4_",      r"NGP CH$_4$ ")
    s = s.replace("landfill_CO2_", r"lf CO$_2$ ")
    s = s.replace("landfill_CH4_", r"lf CH$_4$ ")
    s = s.replace("CH4_", r"CH$_4$ ")
    s = s.replace("bar", " bar")
    return s


def target_order(target):
    pressure = float(target.rsplit("_", 1)[-1][:-3]) if target.endswith("bar") else 0
    return PROCESSES.index(proc(target)), layer(target), pressure, target

def transfer(output, targets):
    selected = {(r["target"], r["partition"]): float(r["mean_fold_r2"])
                for r in read("transfer_fold_summaries")
                if r["model"] == "lgbm" and r["family"] == RAC and r["weighting"] == "structure"}
    means = {(p, l, s): mean(selected[t, s] for t in targets if proc(t) == p and layer(t) == l)
             for p, l in {(proc(t), layer(t)) for t in targets} for s in ("random", H, A)}
    endpoints = {p: {s: mean(v for (q, l, part), v in means.items() if q == p and part == s)
                     for s in ("random", H, A)} for p in PROCESSES}
    fig = plt.figure(figsize=(9.2, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[1, .035], hspace=.46, wspace=.04)
    ax, heat, cax = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for i,p in enumerate(PROCESSES):
        v = endpoints[p]
        ax.barh(i, v["random"]-v[H], left=v[H], height=.42, color="#9ecae1", edgecolor="black", lw=.7)
        ax.text(v[H]-.012, i, f'{v[H]:.2f}', ha="right", va="center", fontsize=10, weight="bold")
        ax.text(v["random"]+.012, i, f'{v["random"]:.2f}', ha="left", va="center", fontsize=10, weight="bold")
    ax.set(yticks=range(5), yticklabels=PROCESS_LABELS, xlim=(0,1.10), ylim=(4.6,-.6),
           xlabel=r"$R^2$ (left: four-fold topology holdout; right: random reference)")
    ax.grid(axis="x", ls=":", alpha=.35)
    h = np.full((5,3),np.nan)
    a = h.copy()
    for i,p in enumerate(PROCESSES):
        for l in range(3):
            if (p,l,H) in means:
                h[i,l] = means[p,l,"random"] - means[p,l,H]
                a[i,l] = means[p,l,"random"] - means[p,l,A]
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#eeeeee")
    im = heat.imshow(h, cmap=cmap, norm=Normalize(0,max(.5,np.nanmax(h))), aspect="auto")
    for i,j in zip(*np.where(np.isfinite(h))):
        color = "white" if h[i,j]>.3 else "black"
        heat.text(j,i-.12,f"{h[i,j]:+.2f}",ha="center",va="center",fontsize=12.5,weight="bold",color=color)
        heat.text(j,i+.22,f"A: {a[i,j]:+.2f}",ha="center",va="center",fontsize=8.5,weight="bold",color=color)
    heat.set(xticks=range(3), xticklabels=("uptake (A)", "working cap. (B)", r"log $S$ (C)"),
             yticks=range(5), yticklabels=PROCESS_LABELS)
    fig.colorbar(im,cax=cax,label=r"Random minus four-fold $R^2$")
    panel(ax,"A",-.22)
    panel(heat,"B",-.22)
    fig.subplots_adjust(left=.22,right=.94,top=.95,bottom=.07)
    save(fig,output,"fig1_topology_transfer_gap")
    return {"process_endpoints":endpoints,"heat_H":h.tolist(),"heat_A":a.tolist()}

def atlas(output, targets, by_score):
    vals = np.array([[by_score[t,f] for f in FAMILIES] for t in targets])
    rec = {r["target"]:r["regression_family"] for r in read("tolerance_decisions") if r["primary"]=="True"}
    fig = plt.figure(figsize=(10.4, .4*len(targets)+2))
    gs = fig.add_gridspec(1,2,width_ratios=[1,.05],wspace=.04)
    ax,cax = fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1])
    im = ax.imshow(vals,cmap="RdBu",norm=Normalize(-.5,1.),aspect="auto")
    for i,t in enumerate(targets):
        for j, v in enumerate(vals[i]):
            label = f"{v:.2f}"
            ax.text(j,i,label,ha="center",va="center",fontsize=11,weight="bold",
                    color="white" if v>.65 or v<-.1 else "black")
        if rec[t] in FAMILIES:
            j = FAMILIES.index(rec[t])
            ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,ec="black",lw=2.6))
        if i and proc(t)!=proc(targets[i-1]):
            ax.axhline(i-.5,color="black",lw=1.2)
    ax.set(xticks=range(len(NAMES)), xticklabels=NAMES, yticks=range(len(targets)),
           yticklabels=[short_target(t) for t in targets])
    ax.tick_params(length=0,labelsize=12)
    plt.setp(ax.get_xticklabels()+ax.get_yticklabels(),weight="bold")
    fig.colorbar(im,cax=cax,extend="min").set_label(r"Pooled $R^2$ (four-fold holdout)",fontsize=20,weight="bold")
    save(fig,output,"fig2_descriptor_adequacy_atlas")

def gains(output, targets):
    selected={(r["target"],r["baseline"],r["challenger"]): r for r in read("descriptor_contrasts")
              if r["model"]=="lgbm" and r["weighting"]=="structure" and r["partition"]==H}
    pairs = [(GEO,ENR),(ENR,RAC)]
    targets=sorted(targets,key=lambda t:float(selected[t,*pairs[1]]["delta_r2"]),reverse=True)
    fig,axes=plt.subplots(1,2,figsize=(10.5,.3*len(targets)+2),sharey=True,
                          gridspec_kw={"wspace":.08,"width_ratios":[.65,1.]})
    values={}
    for ax,(base,plus),label,title in zip(axes,pairs,"AB",("Enriched minus Geo","Geo+RAC minus Enriched")):
        rows=[selected[t,base,plus] for t in targets]
        d=np.array([float(r["delta_r2"]) for r in rows])
        low=np.array([float(r["ci_low"]) if r["ci_low"] else np.nan for r in rows])
        high=np.array([float(r["ci_high"]) if r["ci_high"] else np.nan for r in rows])
        y=np.arange(len(d))[::-1]
        # Draw the interval at its own endpoints even if the percentile interval does not bracket the point.
        ax.barh(y,d,color=np.where(d>=0,"#9ecae1","#fcae91"),edgecolor="black",lw=.4,height=.7)
        for yi,lo,hi in zip(y,low,high):
            if np.isfinite(lo) and np.isfinite(hi):
                ax.hlines(yi,lo,hi,color="#555555",lw=.7)
                ax.vlines((lo,hi),yi-.12,yi+.12,color="#555555",lw=.7)
        ax.axvline(0,color="black",lw=.8)
        ax.axvline(.10,color="black",lw=.7,ls="--",alpha=.5)
        ax.grid(axis="x",ls=":",alpha=.4)
        ax.set_xlabel(r"$\Delta R^2$ ("+title+")",weight="bold")
        panel(ax,label,-.22 if label=="A" else -.03)
        values[label]={"median":float(np.median(d)),"max":float(d.max()),"max_target":targets[int(d.argmax())],
                       "n_at_least_0.10":int(sum(d>=.10)),"n_at_least_0.20":int(sum(d>=.20)),
                       "negative":[t for t,v in zip(targets,d) if v<0],"min_ci":float(np.nanmin(low)),
                       "max_ci":float(np.nanmax(high))}
    axes[0].set_yticks(np.arange(len(targets))[::-1],[short_target(t) for t in targets],fontsize=9,weight="bold")
    axes[0].tick_params(axis="y",length=0)
    fig.subplots_adjust(left=.27)
    save(fig,output,"fig3_descriptor_gain_map")
    return values

def structural_figure(output):
    # The four fixed illustrations and final annotations are supplied as a PDF.
    # Ranks and predictions can be checked in existing_figure4_cases.csv.
    source = ROOT / "figures/main/fig4_structural_audit.pdf"
    target = output / source.name
    if source.resolve() != target.resolve():
        shutil.copyfile(source, target)

def construction(output):
    data=defaultdict(list)
    for r in read("process_reconstruction"):
        if r["family"]==RAC and r["model"]=="lgbm" and r["partition"]==H and r["weighting"]=="structure":
            data[r["target"]].append(r)
    panels=[
        ("working_capacity",PROCESSES,PROCESS_LABELS,
         ("numerator_or_high_r2","denominator_or_low_r2","direct_r2"),
         (r"$q_{\mathrm{ads}}$",r"$q_{\mathrm{des}}$","Working capacity"),
         ("#9ecae1","#fdae6b","#2ca25f")),
        ("log_selectivity",PROCESSES[1:],PROCESS_LABELS[1:],
         ("direct_r2","reconstructed_r2"),("Direct log-selectivity","Uptake-derived proxy"),
         ("#54278f","#bcbddc"))
    ]
    summary={}
    fig,axes=plt.subplots(2,1,figsize=(9.2,8.3),gridspec_kw={"hspace":.57})
    for ax,(suffix,ps,display,keys,labels,colors),letter in zip(axes,panels,"AB"):
        rows=[data[f"{p}_{suffix}"] for p in ps]
        width=.215 if letter=="A" else .30
        positions=np.arange(len(ps))
        tops=[]
        for j,(field,name,color) in enumerate(zip(keys,labels,colors)):
            scores=[[float(r[field]) for r in vals] for vals in rows]
            avg=np.array([mean(x) for x in scores])
            low=np.array([min(x) for x in scores])
            high=np.array([max(x) for x in scores])
            x=positions+(j-(len(keys)-1)/2)*width
            ax.bar(x,avg,width,label=name,color=color,edgecolor="#444444",lw=.45,
                   yerr=[avg-low,high-avg],error_kw={"elinewidth":.7,"capsize":2})
            tops.append(high)
            for p,v in zip(ps,avg):
                summary.setdefault(f"{p}_{suffix}",{})[field]=v
        for i,p in enumerate(ps):
            scores=summary[f"{p}_{suffix}"]
            if letter=="A":
                delta=scores["direct_r2"]-min(scores[keys[0]],scores[keys[1]])
            else:
                delta=scores["direct_r2"]-scores["reconstructed_r2"]
            scores["annotation"]=delta
            ax.text(i,max(x[i] for x in tops)+.035,f"{delta:+.2f}",ha="center",va="bottom",
                    fontsize=9,weight="bold",color=colors[-1] if letter=="A" else colors[0])
        ax.legend(loc="lower center",bbox_to_anchor=(.5,1.02),ncol=len(keys),frameon=False)
        ax.set(xticks=positions,xticklabels=display,ylabel=r"$R^2$ (four-fold holdout)")
        ax.set_ylim(top=max(1.12,ax.get_ylim()[1]+.07))
        ax.grid(axis="y",ls=":",alpha=.35)
        ax.axhline(0,color="#666666",lw=.6)
        panel(ax,letter,-.085)
    save(fig,output,"fig5_target_construction")
    return summary

def screening(output):
    data={(r["target"],int(r["K"])):r for r in read("screening_contrasts")
          if r["model"]=="lgbm" and r["partition"]==H}
    fig,(ax,b)=plt.subplots(1,2,figsize=(10.6,5.9),gridspec_kw={"width_ratios":[1.7,1.]})
    ks=(100,500,1000)
    for t,label,ls in (("CH4_65bar",r"CH$_4$ 65 bar","-"),
                       ("postcomb_CO2_0.015bar",r"post CO$_2$ 0.015 bar","--")):
        for label_family, color, key in (("Geo","#525252","geo_recall"),("Geo+RAC","#1f4e79","geo_rac_recall")):
            vals=[float(data[t,k][key]) for k in ks]
            ax.plot(ks,vals,marker="o",ls=ls,color=color,lw=2.4,ms=7,
                    markeredgecolor="white",label=f"{label_family} | {label}")
    fold_sizes=[int(r["test"]) for r in read("PARTITION_AUDIT") if r["name"].startswith("balanced_group_fold_")]
    assert len(fold_sizes)==4
    ax.plot(ks,[mean(k/n for n in fold_sizes) for k in ks],color="#888888",alpha=.65,lw=1,label="Random reference")
    ax.set_xscale("log")
    ax.set(xticks=ks,xticklabels=ks,xlim=(85,1200),ylim=(0,1.05),
           xlabel=r"$K$ (top-$K$ cutoff)",ylabel="Recall (four-fold topology holdout)")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.19),frameon=False,ncol=2,fontsize=9)
    ax.grid(True,which="both",ls=":",alpha=.35)
    row=data["postcomb_log_selectivity",100]
    values=[Decimal(1)-Decimal(row[k]) for k in ("geo_recall","geo_rac_recall")]
    b.bar([0,1],[float(v) for v in values],color=["#3aa39a","#e07b39"],edgecolor="black",lw=.6)
    for i,v in enumerate(values):
        b.text(i,float(v)+.02,f"{v:.3f}",ha="center",va="bottom",fontsize=12,weight="bold")
    b.set(xticks=(0,1),xticklabels=("Geo","Geo+RAC"),ylim=(0,1.05),
          ylabel="Champion misidentification at $K=100$\n(post-combustion log-selectivity)")
    b.grid(axis="y",ls=":",alpha=.35)
    panel(ax,"A")
    panel(b,"B")
    fig.subplots_adjust(wspace=.43,bottom=.29)
    save(fig,output,"fig6_screening_yield")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "figures")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    by_score={(r["target"],r["family"]):float(r["structure_r2"]) for r in read("grouped_atlas")
              if r["model"]=="lgbm" and r["fold"]==H}
    targets=sorted({t for t,f in by_score},key=target_order)
    assert len(targets)==27
    report={"transfer":transfer(args.output,targets)}
    atlas(args.output,targets,by_score)
    report["contrasts"]=gains(args.output,targets)
    structural_figure(args.output)
    report["construction"]=construction(args.output)
    screening(args.output)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
