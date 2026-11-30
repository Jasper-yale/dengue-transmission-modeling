#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproduce/verify the 25 Nov 2026 (17:08) Kupang dengue thesis.

Thesis: Mathematical Modeling of Dengue Fever Transmission: A Vector-Borne
Disease Modeling Approach with Data-Informed Parameter Estimation.

Units: months, humans and adult mosquitoes.  This script uses the published
Kupang early growth-rate estimate (r=0.9353/month) to estimate beta.  It does
NOT perform least-squares fitting to raw reported cases, PRCC, bootstrapping,
or any 180-day/older-draft analysis.  C(t) is MODEL cumulative incidence,
not a surveillance observation equation.

Runs:  python verify_thesis_kupang_20261125.py
       python verify_thesis_kupang_20261125.py --out-dir thesis_verification
Needs: numpy scipy pandas matplotlib (sympy optional for --symbolic).
Outputs: PASS/FAIL audit, Table_1_parameters.csv, Table_2_controls.csv,
         ratio and perturbation CSVs, and recreated Figures 2--7.
Exit code is nonzero if a required check fails.

NOTE ON PRECISION: The thesis rounds some integer peaks down or uses peak
sampling, while this script optimizes peaks over continuous time.  A difference
of 1 human at a peak is numerical/rounding-level, so we use explicit tolerance.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar

MONTHS = 60.0
CATEGORIES = ("Sh", "Eh", "Ih", "Rh", "Sv", "Ev", "Iv", "C")


@dataclass(frozen=True)
class Parameters:
    Nh: float = 474801.0
    mh: float = 0.00116     # human natural death rate / month
    sh: float = 6.0         # human exposed progression / month
    gh: float = 4.29        # human recovery / month
    m: float = 2.0          # mosquito/human population assumption
    mv: float = 1.5         # mosquito natural death / month
    sv: float = 4.5         # mosquito exposed progression / month
    r: float = 0.9353      # published early epidemic growth / month
    uL: float = 0.0        # constant fraction of reduced mosquito recruitment
    uA: float = 0.0        # added adult mosquito mortality / month

    @property
    def Nv0(self):
        return self.m * self.Nh

    @property
    def Lh(self):
        return self.mh * self.Nh

    @property
    def Lv(self):
        # IMPORTANT: if mu_v or m changes, recompute recruitment so that
        # the uncontrolled equilibrium mosquito/human ratio stays at m.
        return self.mv * self.Nv0

    @property
    def dv(self):
        return self.mv + self.uA

    @property
    def Nvc(self):
        return (1.0 - self.uL) * self.Lv / self.dv

    @property
    def beta(self):
        # Thesis Eq. 122--123: ab=ac=beta (re-estimated for each varied p).
        numerator = ((self.r + self.sh + self.mh) *
                     (self.r + self.gh + self.mh) *
                     (self.r + self.sv + self.mv) *
                     (self.r + self.mv))
        return float(np.sqrt(numerator / (self.m * self.sh * self.sv)))


def reproduce_number(p: Parameters, beta: float | None = None) -> float:
    """Thesis Eq. 60 and 124: controlled R_c, using published-beta rule."""
    b = p.beta if beta is None else beta
    d = p.dv
    return float(np.sqrt(b**2 * p.sh * p.sv * (1-p.uL) * p.Lv /
        (p.Nh*(p.sh+p.mh)*(p.gh+p.mh)*(p.sv+d)*d**2)))


def uncontrolled(p: Parameters) -> Parameters:
    return replace(p, uL=0.0, uA=0.0)


def initial_state(p: Parameters) -> np.ndarray:
    """Thesis Section 4, ALL runs (including controlled): N_v(0)=N_v^0."""
    return np.array([p.Nh-2, 0., 2., 0., p.Nv0, 0., 0., 0.], dtype=float)


def rhs(_t: float, y: np.ndarray, p: Parameters) -> np.ndarray:
    Sh, Eh, Ih, Rh, Sv, Ev, Iv, C = y
    lh = p.beta * Iv / p.Nh
    lv = p.beta * Ih / p.Nh
    return np.array([
        p.Lh - lh*Sh - p.mh*Sh,
        lh*Sh - (p.sh+p.mh)*Eh,
        p.sh*Eh - (p.gh+p.mh)*Ih,
        p.gh*Ih - p.mh*Rh,
        (1-p.uL)*p.Lv - lv*Sv - p.dv*Sv,
        lv*Sv - (p.sv+p.dv)*Ev,
        p.sv*Ev - p.dv*Iv,
        p.sh*Eh,
    ], dtype=float)


def solve(p: Parameters, months: float = MONTHS, initial=None):
    y0 = initial_state(p) if initial is None else np.asarray(initial, float)
    sol = solve_ivp(lambda t, y: rhs(t, y, p), (0, months), y0,
                    method="LSODA", dense_output=True, rtol=2e-11,
                    atol=2e-10, max_step=0.2)
    if not sol.success:
        raise RuntimeError(f"LSODA integration failed: {sol.message}")
    return sol


def peak_summary(sol, months: float = MONTHS):
    """Optimize continuous peak rather than assuming it lands on the plot grid."""
    grid = np.linspace(0, months, 1201)
    vals = sol.sol(grid)[2]
    j = int(np.argmax(vals))
    lo, hi = grid[max(0,j-1)], grid[min(len(grid)-1,j+1)]
    opt = minimize_scalar(lambda t: -float(sol.sol(t)[2]), bounds=(lo,hi),
                          method="bounded", options={"xatol": 1e-9})
    candidates = [(0., float(sol.sol(0)[2])),
                  (months, float(sol.sol(months)[2])),
                  (float(opt.x), -float(opt.fun))]
    return max(candidates, key=lambda v:v[1])


class Audit:
    def __init__(self): self.rows=[]
    def check(self, label, passed, computed=None, expected=None, notes=""):
        status = "PASS" if bool(passed) else "FAIL"
        row={"check":label,"status":status,"computed":computed,
             "expected":expected,"notes":notes}
        self.rows.append(row)
        print(f"[{status}] {label}" + (f": {computed}" if computed is not None else ""))
    def close(self, folder):
        pd.DataFrame(self.rows).to_csv(folder/"audit_checks.csv", index=False)
        failures=[q for q in self.rows if q["status"]=="FAIL"]
        report={"source_thesis":"Kupang revised PDF 2026-11-25 17:08",
                "pass":len(self.rows)-len(failures), "fail":len(failures),
                "all_passed":not failures,
                "failed_checks":[q["check"] for q in failures]}
        (folder/"verification_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        return report


def infected_matrix(p: Parameters, Nv_bound=None):
    Nv=p.Nvc if Nv_bound is None else Nv_bound
    return np.array([
        [-p.sh-p.mh, 0, 0, p.beta],
        [p.sh, -p.gh-p.mh, 0, 0],
        [0, p.beta*Nv/p.Nh, -p.sv-p.dv, 0],
        [0,0,p.sv,-p.dv]],float)


def jacobian_6(y, p):
    Sh,Eh,Ih,Rh,Sv,Ev,Iv=y[:7]
    q=p.beta/p.Nh
    return np.array([
        [-p.mh-q*Iv, 0,0,0,0,-q*Sh],
        [q*Iv,-p.sh-p.mh,0,0,0,q*Sh],
        [0,p.sh,-p.gh-p.mh,0,0,0],
        [0,0,-q*Sv,-p.dv-q*Ih,0,0],
        [0,0,q*Sv,q*Ih,-p.sv-p.dv,0],
        [0,0,0,0,p.sv,-p.dv]
    ],float)


def explicit_endemic(p):
    """Current Section 3.2.4 explicit A0/B0/Q0 solution, ab=ac=beta."""
    if reproduce_number(p) <= 1: return None
    b=p.beta; N=p.Nh; mh=p.mh; sh=p.sh;sv=p.sv;gh=p.gh
    D=p.dv; H=sh+mh; G=gh+mh; V=sv+D; L=(1-p.uL)*p.Lv
    A0=D*H*G+b*sh*mh
    B0=mh*N*V*D+b*sv*L
    Q0=b*b*sh*sv*L-N*H*G*V*D*D
    y=np.array([
        N*N*V*D*A0/(b*sh*B0),
        N*mh*Q0/(b*sh*H*B0),
        N*mh*Q0/(b*H*G*B0),
        N*gh*Q0/(b*H*G*B0),
        H*G*B0/(b*sv*A0),
        mh*Q0/(b*sv*V*A0),
        mh*Q0/(b*V*D*A0)
    ],float)
    return y


def control_thresholds(p):
    """Thesis Section 4.3, Eq. 127--128; beta fixed within each control sweep."""
    base=uncontrolled(p); r0=reproduce_number(base)
    ul=1-1/(r0*r0) if r0>1 else 0.0
    if r0<=1: return ul,0.0
    f=lambda a: reproduce_number(replace(base,uA=a))-1
    high=1.0
    while f(high)>0: high*=2
    return ul, float(brentq(f,0.,high,xtol=1e-13))


def symbolic_audit(audit):
    """Optional transparent symbolic checks; no raw epidemiological CSV is used."""
    try: import sympy as sp
    except ImportError:
        audit.check("SymPy installed (--symbolic)", False, notes="pip install sympy")
        return
    sh,gh,sv,mh,mv,b,m,L,ul,ua,Nh=sp.symbols('sh gh sv mh mv b m L ul ua Nh',positive=True)
    d=mv+ua; nv=(1-ul)*L/d
    F=sp.Matrix([[0,0,0,b],[0,0,0,0],[0,b*nv/Nh,0,0],[0,0,0,0]])
    V=sp.Matrix([[sh+mh,0,0,0],[-sh,gh+mh,0,0],[0,0,sv+d,0],[0,0,-sv,d]])
    Vinv=sp.Matrix([[1/(sh+mh),0,0,0],[sh/((sh+mh)*(gh+mh)),1/(gh+mh),0,0],
                     [0,0,1/(sv+d),0],[0,0,sv/(d*(sv+d)),1/d]])
    audit.check("Sec 3.2.2 symbolic V inverse", V*Vinv==sp.eye(4))
    R2=b*b*sh*sv*(1-ul)*L/(Nh*(sh+mh)*(gh+mh)*(sv+d)*d*d)
    poly=sp.factor((F*Vinv).charpoly().as_expr())
    lam=(F*Vinv).charpoly().gen
    audit.check("Sec 3.2.2 symbolic K polynomial",
                sp.simplify(poly-lam*lam*(lam*lam-R2))==0)


def draw_line_figure(fig_id, scenarios, folder, caption):
    time=np.linspace(0,60,1201)
    fig,ax=plt.subplots(figsize=(8.5,5.2))
    for label,p in scenarios:
        s=solve(p)
        ax.plot(time,s.sol(time)[2],label=label,linewidth=1.8)
    ax.set(xlabel="Time (months)", ylabel="Infectious humans $I_h(t)$",title=caption)
    ax.legend(frameon=False,fontsize=9);ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(folder/f"Figure_{fig_id}.png",dpi=160);plt.close(fig)


def audit_and_outputs(folder: Path, plots=True, symbolic=False):
    folder.mkdir(parents=True,exist_ok=True)
    audit=Audit();p=Parameters();r0=reproduce_number(p);uLstar,uAstar=control_thresholds(p)
    print(f"Parameters: {asdict(p)}\n" +
          f"beta={p.beta:.10f}; R0={r0:.9f}; " +
          f"u_L*={uLstar:.9f}; u_A*={uAstar:.9f}\n")

    # Table 1 parameter validation (controlled recruitment derives from N_v^0).
    t1=[("Nh",p.Nh,"humans","population data"),
        ("mu_h",p.mh,"month^-1","literature"),
        ("Lambda_h",p.Lh,"humans/month","calculated"),
        ("sigma_h",p.sh,"month^-1","literature"),
        ("gamma_h",p.gh,"month^-1","assumed"),
        ("m",p.m,"ratio","assumed"),
        ("Nv0",p.Nv0,"mosquitoes","calculated"),
        ("mu_v",p.mv,"month^-1","literature"),
        ("Lambda_v",p.Lv,"mosquitoes/month","calculated"),
        ("sigma_v",p.sv,"month^-1","literature"),
        ("beta",p.beta,"month^-1","estimated from r"),
        ("u_L",p.uL,"fraction","baseline"),
        ("u_A",p.uA,"month^-1","baseline")]
    pd.DataFrame(t1,columns=["parameter","computed_value","unit","basis"]).to_csv(
        folder/"Table_1_parameters.csv",index=False)
    audit.check("Table 1 human recruitment", abs(p.Lh-550.77)<.01,round(p.Lh,4),550.77)
    audit.check("Table 1 mosquito recruitment", abs(p.Lv-1424403)<1e-7,p.Lv,1424403)
    audit.check("Sec 3.3.3 beta", abs(p.beta-3.367323)<1e-5,round(p.beta,7),3.367323)
    audit.check("Sec 3.3.3 reproduction number R0", abs(r0-1.63)<.005,round(r0,8),1.63,
                "Paper displays 2 decimals; computed R0 is 1.62538186")
    # Thesis Section 3.3.1: gamma_h=6, contrasting fixed and re-estimated beta.
    faster_recovery=replace(p,gh=6.0)
    r0_reestimated=reproduce_number(faster_recovery)
    r0_beta_fixed=reproduce_number(faster_recovery,beta=p.beta)
    audit.check("Sec 3.3.1 gamma_h=6 with beta re-estimated: R0~1.58",
                abs(r0_reestimated-1.58)<.005,round(r0_reestimated,8),1.58)
    audit.check("Sec 3.3.1 gamma_h=6 with beta fixed: R0~1.37",
                abs(r0_beta_fixed-1.37)<.005,round(r0_beta_fixed,8),1.37)
    audit.check("Sec 4 initial state includes exactly 2 infectious humans",
                np.allclose(initial_state(p),[474799,0,2,0,949602,0,0,0]))
    audit.check("Sec 4.3 u_L threshold",abs(uLstar-.62)<.005,round(uLstar,8),.62)
    audit.check("Sec 4.3 u_A threshold",abs(uAstar-.79)<.005,round(uAstar,8),.79)
    audit.check("Threshold R_c=1 at u_L*",abs(reproduce_number(replace(p,uL=uLstar))-1)<1e-9)
    audit.check("Threshold R_c=1 at u_A*",abs(reproduce_number(replace(p,uA=uAstar))-1)<1e-9)
    if symbolic: symbolic_audit(audit)

    # Sec 3.2 DFE and explicit endemic equilibrium.
    DFE=np.array([p.Nh,0,0,0,p.Nvc,0,0,0],float)
    audit.check("Sec 3.2.1 disease-free equilibrium residual",
                np.max(abs(rhs(0,DFE,p)[:7]))<1e-7)
    Kf=np.array([[0,0,0,p.beta],[0,0,0,0],
                 [0,p.beta*p.Nvc/p.Nh,0,0],[0,0,0,0]])
    av=p.sv+p.dv;ah=p.sh+p.mh;bh=p.gh+p.mh
    Kv=np.array([[ah,0,0,0],[-p.sh,bh,0,0],
                 [0,0,av,0],[0,0,-p.sv,p.dv]])
    Kn=Kf @ np.linalg.inv(Kv)
    audit.check("Sec 3.2.2 next-generation matrix spectral radius",
                abs(np.max(np.abs(np.linalg.eigvals(Kn)))-r0)<1e-10)
    audit.check("Sec 3.2.3 DFE unstable for R0 > 1",
                np.max(np.real(np.linalg.eigvals(infected_matrix(p))))>0)

    endemic=explicit_endemic(p)
    target=np.array([179789.57,57.02,79.73,294874.67,949244.15,89.46,268.39])
    pd.DataFrame({"compartment":CATEGORIES[:7],"computed":endemic,
                  "thesis_approx":target}).to_csv(folder/"endemic_equilibrium.csv",index=False)
    audit.check("Sec 3.2.4 seven endemic equilibrium values",
                np.max(abs(endemic-target))<.12,
                np.round(endemic,3).tolist(),target.tolist(),
                "Full-precision values compared against thesis two-decimal approximations")
    audit.check("Sec 3.2.4 endemic ODE residual",
                np.max(abs(rhs(0,np.r_[endemic,0.],p)[:7]))<2e-7)
    audit.check("Sec 3.2.4 human population identity",
                abs(sum(endemic[:4])-p.Nh)<1e-7)
    audit.check("Sec 3.2.4 mosquito population identity",
                abs(sum(endemic[4:])-p.Nvc)<1e-7)
    eig=np.linalg.eigvals(jacobian_6(endemic,p))
    pd.DataFrame({"real":np.real(eig),"imaginary":np.imag(eig)}).to_csv(
        folder/"endemic_eigenvalues.csv",index=False)
    audit.check("Sec 3.2.7 leading eigenvalue real part",
                abs(max(np.real(eig))-(-.00138205))<3e-6,
                round(float(max(np.real(eig))),9),-.00138205)
    audit.check("Sec 3.2.7 local endemic stability",
                np.max(np.real(eig))<0 and -p.mh<0)

    # Table 2: all runs start with N_v(0) = N_v^0, not N_v^c.
    paper_rows=[
        ("Baseline",0,0,1.63,22783,13.1,423994),
        ("Larval",.2,0,1.45,15045,16.8,382913),
        ("Larval",.4,0,1.26,6712,25.9,294289),
        ("Larval",.7,0,.89,None,None,31),
        ("Adult",0,.2,1.41,14093,17.3,368680),
        ("Adult",0,.4,1.24,6931,25.1,283953),
        ("Adult",0,1.0,.90,None,None,13)]
    table2=[]
    for name,ul,ua,expected_R,expected_peak,expected_t,expected_C in paper_rows:
        q=replace(p,uL=ul,uA=ua);s=solve(q)
        tpk,ipk=peak_summary(s); c60=float(s.sol(MONTHS)[7]);rq=reproduce_number(q)
        # A dash in paper means no subsequent wave beyond 2 initial infectious humans.
        meaningful_peak = ipk>2.01
        table2.append({"scenario":name,"u_L":ul,"u_A":ua,"R_c":rq,
            "peak_Ih":ipk if meaningful_peak else np.nan,
            "peak_month":tpk if meaningful_peak else np.nan,
            "C_60_new_infectious":c60,"thesis_R_c":expected_R,
            "thesis_peak":expected_peak,"thesis_peak_month":expected_t,
            "thesis_C_60":expected_C})
        tag=f"Table 2 {name} (uL={ul},uA={ua})"
        audit.check(tag+" R_c",abs(rq-expected_R)<.005,
                    round(rq,5),expected_R)
        audit.check(tag+" C(60)",abs(c60-expected_C)<1.0,
                    round(c60,3),expected_C)
        if expected_peak is None:
            audit.check(tag+" no subsequent epidemic peak",not meaningful_peak,
                        round(ipk,6),"dash; initial Ih=2")
        else:
            audit.check(tag+" peak Ih",abs(ipk-expected_peak)<2.0,
                        round(ipk,3),expected_peak,
                        "Continuous peak may differ by 1 due to peak sampling/rounding")
            audit.check(tag+" peak month",abs(tpk-expected_t)<.055,
                        round(tpk,4),expected_t)
    pd.DataFrame(table2).to_csv(folder/"Table_2_controls.csv",index=False)

    # Section 4.2 sensitivity to assumed mosquito-to-human ratio; re-fit beta.
    ratio=[]
    for m in (.5,1.,2.,5.):
        q=replace(p,m=m);s=solve(q);tpk,ipk=peak_summary(s)
        ratio.append({"m":m,"beta_reestimated":q.beta,"R_0":reproduce_number(q),
            "peak_Ih":ipk,"peak_month":tpk,"C60":s.sol(60)[7]})
    ratio_df=pd.DataFrame(ratio);ratio_df.to_csv(folder/"Figure_3_ratio_robustness.csv",index=False)
    audit.check("Sec 4.2 R0 invariant under beta re-estimation over m",
                max(abs(ratio_df.R_0-r0))<1e-12)
    audit.check("Sec 4.2 peak range approximately 21,204--23,423",
                abs(min(ratio_df.peak_Ih)-21204)<2.0 and
                abs(max(ratio_df.peak_Ih)-23423)<2.0,
                [round(min(ratio_df.peak_Ih),2),round(max(ratio_df.peak_Ih),2)],
                [21204,23423])
    audit.check("Sec 4.2 peak deviation within 7% of m=2",
                max(abs(ratio_df.peak_Ih/ratio_df.loc[ratio_df.m==2.,"peak_Ih"].iloc[0]-1))<.07)

    # Section 4.3: independent +/-10% perturbations of r, mu_v, gamma_h,
    # sigma_h, sigma_v, each time recalculating beta to keep published growth rate.
    pmap={"r":"r","mu_v":"mv","gamma_h":"gh","sigma_h":"sh","sigma_v":"sv"}
    rows=[]
    for name,field in pmap.items():
        for factor in (.9,1.1):
            q=replace(p,**{field:getattr(p,field)*factor})
            ul,ua=control_thresholds(q)
            rows.append({"parameter":name,"factor":factor,"beta_reestimated":q.beta,
                         "R0":reproduce_number(q),"uL_threshold":ul,
                         "uA_threshold_per_month":ua})
    rob=pd.DataFrame(rows)
    rob.to_csv(folder/"Figure_4_threshold_robustness.csv",index=False)
    rr=rob[rob.parameter=="r"]
    audit.check("Sec 4.3 +/-10% growth rate uL* = 0.59..0.65",
                np.allclose(rr.uL_threshold.to_numpy(),[.59,.65],atol=.005),
                np.round(rr.uL_threshold.to_numpy(),4).tolist(),[.59,.65])
    audit.check("Sec 4.3 +/-10% growth rate uA* = 0.71..0.87",
                np.allclose(rr.uA_threshold_per_month.to_numpy(),[.71,.87],atol=.005),
                np.round(rr.uA_threshold_per_month.to_numpy(),4).tolist(),[.71,.87])
    rest=rob[rob.parameter!="r"]
    audit.check("Sec 4.3 other biological changes: |delta uL*| < 0.02",
                np.max(abs(rest.uL_threshold-uLstar))<.02)
    audit.check("Sec 4.3 other biological changes: |delta uA*| < 0.04",
                np.max(abs(rest.uA_threshold_per_month-uAstar))<.04)

    # Theorem 3.2: N_v(0)>N_v^c; check explicit N_v(t), after-T_eps
    # Metzler comparison, and subcritical infected compartments numerically.
    sub=replace(p,uL=.7,uA=0.0)
    sol=solve(sub);Nv0=sub.Nv0;Nvc=sub.Nvc;d=sub.dv
    times=np.linspace(0,60,181)
    Nv_from_sol=np.sum(sol.sol(times)[4:7],axis=0)
    Nv_exp=Nvc+(Nv0-Nvc)*np.exp(-d*times)
    audit.check("Theorem 3.2 exact mosquito population N_v(t)",
                np.max(np.abs(Nv_from_sol-Nv_exp))<.02,
                round(float(np.max(np.abs(Nv_from_sol-Nv_exp))),7),"max error < 0.02")
    audit.check("Theorem 3.2 controlled run starts OUTSIDE original Omega",
                Nv0>Nvc and np.allclose(initial_state(sub)[4],Nv0))
    eps=.02*Nvc
    Teps=max(0.,np.log(max(Nv0-Nvc,1e-20)/eps)/d)
    Ae=infected_matrix(sub,Nv_bound=Nvc+eps)
    Rc_eps=float(np.sqrt(reproduce_number(sub)**2*(Nvc+eps)/Nvc))
    z0=sol.sol(Teps)[[1,2,5,6]]
    bounds=np.column_stack([expm(Ae*(t-Teps))@z0 for t in np.linspace(Teps,60,91)])
    infected=sol.sol(np.linspace(Teps,60,91))[[1,2,5,6]]
    err=np.max(infected-bounds)
    audit.check("Theorem 3.2 epsilon comparison R_c,eps < 1",Rc_eps<1,round(Rc_eps,8))
    audit.check("Theorem 3.2 Metzler comparison after T_eps",err<1e-4,
                round(float(err),9),"max(z - exp(Aeps*(t-T))z(T)) <= 0")
    audit.check("Theorem 3.2 infected compartments decay under uL=0.7",
                float(max(sol.sol(60)[[1,2,5,6]]))<1e-3)

    if plots:
        tt=np.linspace(0,60,1201)
        fig,ax=plt.subplots(figsize=(8,4.8))
        ax.plot(tt,solve(p).sol(tt)[2],color="black")
        ax.set(xlabel="Time (months)",ylabel="Infectious humans $I_h(t)$",
               title="Figure 2: Baseline without additional control")
        ax.grid(alpha=.2);fig.tight_layout();fig.savefig(folder/"Figure_2.png",dpi=160);plt.close(fig)

        fig,axes=plt.subplots(1,2,figsize=(12,4.6))
        for m in (.5,1.,2.,5.):
            y=solve(replace(p,m=m)).sol(tt)
            axes[0].plot(tt,y[2],label=f"m={m:g}")
            axes[1].plot(tt,y[6],label=f"m={m:g}")
        axes[0].set(xlabel="Time (months)",ylabel="Infectious humans $I_h(t)$")
        axes[1].set(xlabel="Time (months)",ylabel="Infectious mosquitoes $I_v(t)$")
        for ax in axes: ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle("Figure 3: Robustness to mosquito-to-human ratio")
        fig.tight_layout();fig.savefig(folder/"Figure_3.png",dpi=160);plt.close(fig)

        labs=list(pmap.keys());ii=np.arange(len(labs));width=.34
        fig,axes=plt.subplots(1,2,figsize=(13,5.2))
        for j,col in enumerate(["uL_threshold","uA_threshold_per_month"]):
            lo=[float(rob[(rob.parameter==k)&(rob.factor==.9)][col].iloc[0]) for k in labs]
            hi=[float(rob[(rob.parameter==k)&(rob.factor==1.1)][col].iloc[0]) for k in labs]
            axes[j].barh(ii-width/2,lo,height=width,color="tab:green",label="10% lower")
            axes[j].barh(ii+width/2,hi,height=width,color="tab:orange",label="10% higher")
            axes[j].set_yticks(ii,labs);axes[j].invert_yaxis()
            axes[j].axvline(uLstar if j==0 else uAstar,color="black",linestyle="--",lw=1)
            axes[j].set_xlabel("Larval threshold $u_L^*$" if j==0 else
                                "Adult threshold $u_A^*$ (month$^{-1}$)")
            axes[j].legend(loc="lower right",fontsize=8)
        fig.suptitle("Figure 4: +/-10% parameters; beta re-estimated each time")
        fig.tight_layout();fig.savefig(folder/"Figure_4.png",dpi=160);plt.close(fig)

        draw_line_figure(5,[(f"uL={v:g} (Rc={reproduce_number(replace(p,uL=v)):.2f})",replace(p,uL=v))
                            for v in (0.,.2,.4,.7)],folder,"Figure 5: Larval control")
        draw_line_figure(6,[(f"uA={v:g} (Rc={reproduce_number(replace(p,uA=v)):.2f})",replace(p,uA=v))
                            for v in (0.,.2,.4,1.)],folder,"Figure 6: Adult mosquito control")

        xx=np.linspace(0,.99,160); yy=np.linspace(0,2,160)
        UL,UA=np.meshgrid(xx,yy)
        RR=np.sqrt(p.beta**2*p.sh*p.sv*(1-UL)*p.Lv/
                  (p.Nh*(p.sh+p.mh)*(p.gh+p.mh)*(p.sv+p.mv+UA)*(p.mv+UA)**2))
        fig,ax=plt.subplots(figsize=(8.5,5.8))
        cf=ax.contourf(UL,UA,RR,levels=22,cmap="viridis")
        ax.contour(UL,UA,RR,levels=[1],colors="white",linewidths=2.3)
        ax.set(xlabel="Larval control $u_L$",ylabel="Adult control $u_A$ (month$^{-1}$)",
               title="Figure 7: Controlled reproduction number $R_c$")
        fig.colorbar(cf,ax=ax,label="$R_c$")
        fig.tight_layout();fig.savefig(folder/"Figure_7.png",dpi=160);plt.close(fig)

    report=audit.close(folder)
    report.update({"beta":p.beta,"R0":r0,"larval_threshold":uLstar,
                   "adult_threshold":uAstar,"figures_generated":plots})
    (folder/"verification_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("\nSUMMARY:",report["pass"],"PASS,",report["fail"],"FAIL")
    print("All results saved in:",folder.resolve())
    return 0 if report["all_passed"] else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",default="kupang_verification_results")
    parser.add_argument("--no-plots",action="store_true")
    parser.add_argument("--symbolic",action="store_true",
                        help="also check the symbolic next-generation matrix using SymPy")
    args=parser.parse_args()
    return audit_and_outputs(Path(args.out_dir),plots=not args.no_plots,symbolic=args.symbolic)


if __name__ == "__main__":
    raise SystemExit(main())
