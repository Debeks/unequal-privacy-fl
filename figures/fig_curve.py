import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd, matplotlib.ticker
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":7.5})
o=pd.read_csv("results/real_fed_privacy_overall_combined.csv")
nodp=o[o.strategy=="none"].accuracy.mean()*100
fig,ax=plt.subplots(figsize=(3.4,2.1),dpi=300)
sty={"uniform":("Same noise for all","#d94801","o","-"),"equal_noise":("Equal \u03b5 (per-institution noise)","#6baed6","s","--"),"equal_rate":("Equal \u03b5 (equal sampling rate)","#08519c","^","-")}
for s,(lab,c,m,ls) in sty.items():
    g=o[o.strategy==s].groupby("target_eps").accuracy.agg(["mean","std"])*100
    ax.errorbar(g.index,g["mean"],yerr=g["std"],label=lab,color=c,marker=m,ms=3,lw=1,ls=ls,capsize=2)
ax.axhline(nodp,color="gray",lw=0.8,ls=":"); ax.text(8,nodp+0.25,"No DP",ha="right",fontsize=6.5,color="gray")
ax.set_xscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_xticks([0.5,1,2,3,5,8]); ax.set_xticklabels(["0.5","1","2","3","5","8"])
ax.set_xlabel("Worst-case privacy budget $\\varepsilon$ (log scale)"); ax.set_ylabel("Accuracy (%)")
ax.set_ylim(84,96.5); ax.legend(fontsize=6,frameon=False,loc="lower right")
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout(); fig.savefig("figures/fig_curve.png")
