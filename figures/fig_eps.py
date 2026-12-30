import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":8})
inst=["Large A\n(3109)","Large B\n(2012)","Mid C\n(1463)","Mid D\n(1188)","Small E\n(823)","Small F\n(552)"]
eps={1:[.39,.49,.58,.65,.80,.97],3:[1.13,1.44,1.73,1.92,2.38,2.93],8:[2.89,3.70,4.48,5.01,6.27,7.80]}
x=np.arange(6); w=0.26
fig,ax=plt.subplots(figsize=(3.4,2.1),dpi=300)
cols={1:"#9ecae1",3:"#4292c6",8:"#08519c"}
for k,(T,v) in enumerate(eps.items()):
    ax.bar(x+(k-1)*w,v,w,label=f"worst case $\\varepsilon$ = {T}",color=cols[T])
ax.set_xticks(x); ax.set_xticklabels(inst,fontsize=6.5)
ax.set_ylabel("Achieved $\\varepsilon$ per institution")
ax.set_xlabel("Institution (training records)",fontsize=7)
ax.legend(fontsize=6.5,frameon=False,loc="upper left")
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout(); fig.savefig("figures/fig_eps.png")
