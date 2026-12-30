import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":7})
fig,ax=plt.subplots(figsize=(3.4,2.3),dpi=300); ax.set_xlim(0,10); ax.set_ylim(0,7); ax.axis("off")
# server
ax.add_patch(FancyBboxPatch((3.3,5.3),3.4,1.25,boxstyle="round,pad=0.05",fc="#deebf7",ec="#08519c",lw=0.8))
ax.text(5,6.12,"Aggregation server",ha="center",va="center",fontsize=7.5,weight="bold")
ax.text(5,5.65,"FedAvg (size-weighted)",ha="center",va="center",fontsize=6.5)
names=["Large A","Large B","Mid C","Mid D","Small E","Small F"]; n=[3109,2012,1463,1188,823,552]
xs=[0.85,2.5,4.15,5.85,7.5,9.15]
for x,name,ni in zip(xs,names,n):
    h=0.6+1.6*ni/3109
    ax.add_patch(FancyBboxPatch((x-0.72,0.35),1.44,h,boxstyle="round,pad=0.03",fc="#f0f0f0",ec="#555",lw=0.6))
    ax.text(x,0.35+h+0.22,name,ha="center",fontsize=6.5,weight="bold")
    ax.text(x,0.35+h/2+0.12,f"n={ni}",ha="center",va="center",fontsize=6)
    ax.text(x,0.35+h/2-0.22,"DP-SGD",ha="center",va="center",fontsize=5.5,color="#08519c")
    top=0.35+h+0.45
    ax.add_patch(FancyArrowPatch((x,top),(5+(x-5)*0.25,5.25),arrowstyle="-|>",mutation_scale=5,lw=0.5,color="#444"))
ax.text(5,4.45,"clipped, noisy updates up; global model back down",ha="center",fontsize=6,style="italic",
        bbox=dict(fc="white",ec="none",pad=0.5))
ax.text(5,0.02,"Raw data never leaves each institution; each reports its own \u03b5$_i$",ha="center",fontsize=6)
fig.tight_layout(pad=0.1); fig.savefig("figures/fig_arch.png")
