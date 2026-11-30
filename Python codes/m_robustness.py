import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

Nh=474801; muh=0.00116; Lh=muh*Nh
sh=6; gh=4.29; muv=1.5; sv=4.5; r=0.9353
K=(r+sh+muh)*(r+gh+muh)*(r+sv+muv)*(r+muv)/(sh*sv)   # = beta^2 m
R0=np.sqrt(K*sh*sv/((sh+muh)*(gh+muh)*(sv+muv)*muv))
print("beta^2 m =",K," beta(m=2)=",np.sqrt(K/2)," R0=",R0)

def rhs(t,y,beta,Lv):
    Sh,Eh,Ih,Rh,Sv,Ev,Iv=y
    lh=beta*Iv/Nh; lv=beta*Ih/Nh
    return [Lh-lh*Sh-muh*Sh, lh*Sh-(sh+muh)*Eh, sh*Eh-(gh+muh)*Ih, gh*Ih-muh*Rh,
            Lv-lv*Sv-muv*Sv, lv*Sv-(sv+muv)*Ev, sv*Ev-muv*Iv]

T=30; t=np.linspace(0,T,3001)
res={}
for m in [0.5,1,2,5]:
    beta=np.sqrt(K/m); Nv=m*Nh; Lv=muv*Nv
    y0=[Nh-2,0,2,0,Nv,0,0]
    s=solve_ivp(rhs,(0,T),y0,args=(beta,Lv),t_eval=t,rtol=1e-9,atol=1e-6,method='LSODA')
    res[m]=(beta,s.y)
    Ih=s.y[2]; Rh=s.y[3]
    print(f"m={m}: beta={beta:.4f}, peak Ih={Ih.max():.1f} at t={t[Ih.argmax()]:.2f} mo, max Iv/Nv={ (s.y[6]/Nv).max():.4f}, min Sv/Nv={(s.y[4]/Nv).min():.4f}")
ref=res[2][1][2]
for m in [0.5,1,5]:
    d=np.abs(res[m][1][2]-ref).max()/ref.max()
    print(m,"max rel diff vs m=2:",d)

fig,ax=plt.subplots(1,2,figsize=(11,4.2))
styles={0.5:'-',1:'--',2:'-',5:':'}
cols={0.5:'#1b9e77',1:'#d95f02',2:'#000000',5:'#7570b3'}
for m,(beta,y) in res.items():
    ax[0].plot(t,y[2],styles[m],color=cols[m],lw=2 if m==2 else 1.6,
               label=fr'$m={m}$, $\beta={beta:.2f}$')
    ax[1].plot(t,y[6],styles[m],color=cols[m],lw=2 if m==2 else 1.6,label=fr'$m={m}$')
ax[0].set_xlabel('Time (months)'); ax[0].set_ylabel(r'Infectious humans $I_h(t)$')
ax[0].set_title(r'(a) Infectious humans'); ax[0].legend(frameon=False)
ax[1].set_xlabel('Time (months)'); ax[1].set_ylabel(r'Infectious mosquitoes $I_v(t)$')
ax[1].set_title(r'(b) Infectious mosquitoes'); ax[1].legend(frameon=False)
for a in ax: a.grid(alpha=0.3); a.set_xlim(0,T)
fig.suptitle(r'Uncontrolled model ($u_L=u_A=0$) with $\beta$ recalibrated so that $\beta^2 m$ is fixed',fontsize=11)
fig.tight_layout()
fig.savefig('/mnt/user-data/outputs/m_robustness.png',dpi=200)
fig.savefig('/mnt/user-data/outputs/m_robustness.pdf')
