import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ---------------- parameters (per month) ----------------
Nh=474801; muh=0.00116; Lh=muh*Nh
sh=6.0; gh=4.29; muv=1.5; sv=4.5; m=2.0
Nv0=m*Nh; Lv=muv*Nv0
r=0.9353
K=(r+sh+muh)*(r+gh+muh)*(r+sv+muv)*(r+muv)/(sh*sv)
beta=np.sqrt(K/m)
R0=np.sqrt(K*sh*sv/((sh+muh)*(gh+muh)*(sv+muv)*muv))

def Rc(uL,uA):
    dv=muv+uA
    return R0*np.sqrt((1-uL)*(sv+muv)*muv**2/((sv+dv)*dv**2))

def rhs(t,y,uL,uA):
    Sh,Eh,Ih,Rh,Sv,Ev,Iv,C=y
    dv=muv+uA
    lh=beta*Iv/Nh; lv=beta*Ih/Nh
    return [Lh-lh*Sh-muh*Sh, lh*Sh-(sh+muh)*Eh, sh*Eh-(gh+muh)*Ih, gh*Ih-muh*Rh,
            (1-uL)*Lv-lv*Sv-dv*Sv, lv*Sv-(sv+dv)*Ev, sv*Ev-dv*Iv, sh*Eh]

T=60; t=np.linspace(0,T,6001)
def run(uL,uA):
    y0=[Nh-2,0,2,0,Nv0,0,0,0]
    s=solve_ivp(rhs,(0,T),y0,args=(uL,uA),t_eval=t,rtol=1e-9,atol=1e-8,method='LSODA')
    return s.y

plt.rcParams.update({'font.size':11})
cols=['#000000','#1b9e77','#d95f02','#7570b3']
styles=['-','--','-.',':']
rows=[]

def summarize(name,uL,uA,y):
    Ih=y[2]; C=y[7]
    pk=Ih.max(); tp=t[Ih.argmax()]
    rows.append((name,uL,uA,Rc(uL,uA),pk,tp,C[-1]))

# ---------------- Figure 1: baseline ----------------
y=run(0,0); summarize('Baseline',0,0,y)
fig,ax=plt.subplots(figsize=(6.4,4))
ax.plot(t,y[2],'k-',lw=2)
ax.set_xlabel('Time (months)'); ax.set_ylabel(r'Infectious humans $I_h(t)$')
ax.set_xlim(0,30); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig('fig_baseline.pdf'); fig.savefig('fig_baseline.png',dpi=200)

# ---------------- Figures 3 and 4: single controls ----------------
def single(vals,which,fname,label):
    fig,ax=plt.subplots(figsize=(6.4,4))
    for i,v in enumerate(vals):
        uL,uA=(v,0) if which=='L' else (0,v)
        y=run(uL,uA); summarize(label,uL,uA,y)
        ax.plot(t,y[2],styles[i],color=cols[i],lw=2 if i==0 else 1.7,
                label=fr'${"u_L" if which=="L" else "u_A"}={v}$ ($\mathcal{{R}}_c={Rc(uL,uA):.2f}$)')
    ax.set_xlabel('Time (months)'); ax.set_ylabel(r'Infectious humans $I_h(t)$')
    ax.set_xlim(0,T); ax.grid(alpha=0.3); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(fname+'.pdf'); fig.savefig(fname+'.png',dpi=200)

single([0,0.2,0.4,0.7],'L','fig_larval_control','Larval')
single([0,0.2,0.4,1.0],'A','fig_adult_control','Adult')

# ---------------- Figure 5: Rc map ----------------
uL=np.linspace(0,0.95,400); uA=np.linspace(0,2.0,400)
UL,UA=np.meshgrid(uL,uA); Z=Rc(UL,UA)
fig,ax=plt.subplots(figsize=(6.4,4.6))
pc=ax.contourf(UL,UA,Z,levels=np.linspace(0,1.7,18),cmap='viridis')
cb=fig.colorbar(pc,ax=ax); cb.set_label(r'$\mathcal{R}_c$')
cs=ax.contour(UL,UA,Z,levels=[1.0],colors='white',linewidths=2.5)
ax.clabel(cs,fmt={1.0:r'$\mathcal{R}_c=1$'},fontsize=11)
ax.set_xlabel(r'Larval control $u_L$')
ax.set_ylabel(r'Adult control $u_A$ (month$^{-1}$)')
ax.text(0.05,0.12,'Outbreak possible\n'+r'($\mathcal{R}_c>1$)',color='white',transform=ax.transAxes)
ax.text(0.62,0.80,'Outbreak dies out\n'+r'($\mathcal{R}_c<1$)',color='white',transform=ax.transAxes)
fig.tight_layout(); fig.savefig('fig_Rc_map.pdf'); fig.savefig('fig_Rc_map.png',dpi=200)

# ---------------- summary table ----------------
from scipy.optimize import brentq
uLs=1-1/R0**2
uAs=brentq(lambda u:Rc(0,u)-1,0,5)
print(f"beta={beta:.4f} R0={R0:.4f} uL*={uLs:.4f} uA*={uAs:.4f}")
lines=[r"\begin{table}[h]",r"\centering",
 r"\caption{Effect of constant controls on the outbreak over 60 months.}",
 r"\label{tab:control_results}",
 r"\begin{tabular}{@{}lccrrrr@{}}",r"\toprule",
 r"Scenario & $u_L$ & $u_A$ & $\mathcal{R}_c$ & Peak $I_h$ & Peak time (months) & Total infected \\",
 r"\midrule"]
seen=set()
for name,a,b,R,pk,tp,C in rows:
    key=(a,b)
    if key in seen: continue
    seen.add(key)
    print(f"{name:9s} uL={a:4} uA={b:4} Rc={R:.3f} peak={pk:10.1f} t={tp:6.2f} total={C:10.0f}")
    pkstr=f"{pk:,.0f}" if pk>2.5 else "--"
    tpstr=f"{tp:.1f}" if pk>2.5 else "--"
    lines.append(f"{name} & ${a}$ & ${b}$ & ${R:.2f}$ & {pkstr} & {tpstr} & {C:,.0f} \\\\")
lines+= [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
open('control_results_table.tex','w').write("\n".join(lines)+"\n")
