import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":11,"font.family":"DejaVu Sans","axes.grid":True,
 "grid.alpha":0.3,"figure.dpi":150,"axes.spsave":0} if False else {"font.size":11,"axes.grid":True,"grid.alpha":0.3,"figure.dpi":150})
R=json.load(open("results.json"))
NAVY="#1F3864"; BLUE="#2E75B6"; ORA="#C55A11"; GRN="#548235"; PUR="#7030A0"

# E1: acc vs nominal bit-width by granularity
e1=R["exp"]["E1_granularity_bitwidth"]["rows"]
sch=["per-tensor","per-channel","group-32","group-16"]; cols={ "per-tensor":NAVY,"per-channel":BLUE,"group-32":GRN,"group-16":ORA}
plt.figure(figsize=(6.2,4))
for s in sch:
    rows=[r for r in e1 if r["scheme"]==s]; rows.sort(key=lambda r:r["bits"])
    plt.plot([r["bits"] for r in rows],[r["acc"]*100 for r in rows],"o-",color=cols[s],label=s,lw=2,ms=6)
plt.axhline(R["exp"]["E1_granularity_bitwidth"]["baseline_acc"]*100,ls="--",color="gray",label="FP32 baseline")
plt.xlabel("Weight bit-width b"); plt.ylabel("Test accuracy (%)"); plt.title("(a) Quantization granularity vs bit-width — UCI-Digits")
plt.legend(fontsize=9); plt.xticks([2,3,4,6,8]); plt.tight_layout(); plt.savefig("figs/fig_e1_bits.png"); plt.close()

# E1 pareto: acc vs effective bits
plt.figure(figsize=(6.2,4))
for s in sch:
    rows=[r for r in e1 if r["scheme"]==s]; rows.sort(key=lambda r:r["eff_bits"])
    plt.plot([r["eff_bits"] for r in rows],[r["acc"]*100 for r in rows],"o-",color=cols[s],label=s,lw=2,ms=6)
plt.xlabel("Effective bits / weight (incl. scale overhead)"); plt.ylabel("Test accuracy (%)")
plt.title("(b) Accuracy vs memory — granularity trade-off"); plt.legend(fontsize=9); plt.tight_layout(); plt.savefig("figs/fig_e1_pareto.png"); plt.close()

# E3 sparsity-accuracy
e3=R["exp"]["E3_pruning"]["rows"]; mag=[r for r in e3 if r["kind"]=="magnitude"]; mag.sort(key=lambda r:r["actual_sparsity"])
s24=[r for r in e3 if r["kind"]=="2:4-structured"][0]
plt.figure(figsize=(6.2,4))
plt.plot([r["actual_sparsity"]*100 for r in mag],[r["acc"]*100 for r in mag],"o-",color=BLUE,lw=2,ms=6,label="Magnitude pruning")
plt.scatter([s24["actual_sparsity"]*100],[s24["acc"]*100],color=ORA,s=90,zorder=5,marker="D",label="2:4 structured")
plt.axhline(R["exp"]["E3_pruning"]["baseline_acc"]*100,ls="--",color="gray",label="FP32 dense")
plt.xlabel("Weight sparsity (%)"); plt.ylabel("Test accuracy (%)"); plt.title("(a) One-shot pruning — UCI-Digits"); plt.legend(fontsize=9); plt.tight_layout(); plt.savefig("figs/fig_e3_sparsity.png"); plt.close()

# E4 mixed precision pareto
mp=R["exp"]["E4_mixed_precision"]; uni=mp["uniform"]; par=mp["pareto"]
plt.figure(figsize=(6.2,4))
plt.plot([p["avg_bits"] for p in par],[p["acc"]*100 for p in par],"-",color=GRN,lw=2,label="Mixed-precision search (Pareto)")
plt.scatter([u["avg_bits"] for u in uni],[u["acc"]*100 for u in uni],color=NAVY,s=70,zorder=5,marker="s",label="Uniform precision")
for m in mp["matched"]:
    if m["gain_pts"]>0:
        plt.annotate(f"+{m['gain_pts']:.1f} pts",(m["search_best_avg_bits"],m["search_best_acc"]*100),
                     textcoords="offset points",xytext=(6,6),fontsize=8,color=GRN)
plt.xlabel("Average bits / weight (param-weighted)"); plt.ylabel("Test accuracy (%)")
plt.title("(b) Automated mixed-precision vs uniform — UCI-Digits"); plt.legend(fontsize=9); plt.tight_layout(); plt.savefig("figs/fig_e4_pareto.png"); plt.close()

# E5 sparse speedup for n=1024
e5=R["exp"]["E5_latency_memory"]["matmul"]; r=[x for x in e5 if x["size"]==1024][0]
sp=[90,95,99]; spd=[r[f"speedup_{s}"] for s in sp]
plt.figure(figsize=(6.2,4))
plt.bar([str(s)+"%" for s in sp],spd,color=BLUE,width=0.6)
plt.axhline(1.0,ls="--",color="gray",label="dense parity")
for i,v in enumerate(spd): plt.text(i,v+0.03,f"{v:.2f}x",ha="center",fontsize=10)
plt.xlabel("Weight sparsity"); plt.ylabel("CSR sparse speedup vs dense (×)"); plt.title("(c) Measured sparse-matmul speedup, 1024×1024 (2-core CPU)"); plt.legend(fontsize=9); plt.tight_layout(); plt.savefig("figs/fig_e5_speedup.png"); plt.close()

# E6 attention roofline traffic reduction
e6=R["exp"]["E6_attention_roofline"]["rows"]
plt.figure(figsize=(6.2,4))
plt.plot([r["N"] for r in e6],[r["traffic_reduction"] for r in e6],"o-",color=PUR,lw=2,ms=7)
plt.xscale("log",base=2); plt.xlabel("Sequence length N (tokens)"); plt.ylabel("HBM traffic reduction (×)")
plt.title("(d) IO-aware (FlashAttention-style) memory-traffic reduction"); plt.tight_layout(); plt.savefig("figs/fig_e6_roofline.png"); plt.close()
print("figures:",[f for f in __import__("os").listdir("figs") if f.endswith(".png")])
