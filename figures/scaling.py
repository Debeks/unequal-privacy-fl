import numpy as np, warnings; warnings.filterwarnings("ignore")
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":7.5})
B,E,D=64,45,1e-5; nL=3109
def eps(n,sigma):
    q=B/n; steps=int(round(E/q)); a=RDPAccountant(); a.history=[(sigma,q,steps)]; return a.get_epsilon(D)
ratios=[1,1.5,2,3,4,5.63,8,12,16,20]
fig,ax=plt.subplots(figsize=(3.4,2.1),dpi=300)
rows=[]
for T,c in [(1,"#9ecae1"),(3,"#4292c6"),(8,"#08519c")]:
    vals=[]
    for r in ratios:
        nS=nL/r
        s=get_noise_multiplier(target_epsilon=T,target_delta=D,sample_rate=B/nS,epochs=E,accountant="rdp")
        vals.append(eps(nS,s)/eps(nL,s))
    rows.append((T,vals)); ax.plot(ratios,vals,marker="o",ms=2.5,color=c,lw=1,label=f"RDP accountant, $\\varepsilon$ = {T}")
ax.plot(ratios,np.sqrt(ratios),"k--",lw=0.9,label="Eq. (5): $\\sqrt{n_{large}/n_{small}}$")
ax.scatter([5.63],[2.6],marker="*",s=40,color="#d94801",zorder=5,label="Observed in our federation")
ax.set_xticks([1,2,4,6,8,10,12,14,16,18,20]); ax.set_xlabel("Size ratio of largest to smallest institution"); ax.set_ylabel("$\\varepsilon_{small}$ / $\\varepsilon_{large}$")
ax.legend(fontsize=5.8,frameon=False,loc="upper left"); ax.spines[["top","right"]].set_visible(False)
fig.tight_layout(); fig.savefig("figures/fig_scaling.png")
for T,v in rows: print(T,[round(x,2) for x in v])
print("sqrt",[round(np.sqrt(r),2) for r in ratios])
