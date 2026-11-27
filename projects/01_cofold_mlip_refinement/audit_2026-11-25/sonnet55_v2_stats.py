"""sonnet55 v2: independent component-level inference for the frozen gate. Reads CSV/JSON only (read-only)."""
import sys, json, itertools
sys.path.insert(0, "E:/JCIM/projects/01_cofold_mlip_refinement/audit_2026-11-25")
from sonnet55_common import *
from scipy.stats import binomtest, fisher_exact
out=[]
def P(*a):
    s=" ".join(str(x) for x in a); print(s); out.append(s)

def gated(w, arm="pocket_aimnet2_tethered"):
    base=(w.untouched__correct & w.untouched__pb).values
    trig=(~w.untouched__pb).values
    rj=(w[f"{arm}__correct"] & w[f"{arm}__pb"]).values
    ok=w[f"{arm}__ok"].values
    fin=np.where(trig, np.where(ok, rj, base), base)
    return base, fin, trig, ok

def boot(delta, comp, n=100000, seed=7):
    rng=np.random.default_rng(seed)
    cs=pd.unique(comp); s=np.array([delta[comp==c].sum() for c in cs],float); m=np.array([(comp==c).sum() for c in cs],float)
    K=len(cs)
    pick=rng.integers(0,K,(n,K))
    pw=s[pick].sum(1)/m[pick].sum(1); eq=(s/m)[pick].mean(1)
    return (s.sum()/m.sum(), np.percentile(pw,[2.5,97.5]), (s/m).mean(), np.percentile(eq,[2.5,97.5]), (pw<=0).mean(), (eq<=0).mean(), (pw==0).mean())

def signflip_exact(delta, comp):
    cs=pd.unique(comp); s=np.array([delta[comp==c].sum() for c in cs],float); nz=s[s!=0]; obs=s.sum()
    if len(nz)==0: return 1.0,1.0,0
    sums=np.array([(np.array(g)*nz).sum() for g in itertools.product([-1,1],repeat=len(nz))])
    return (np.abs(sums)>=abs(obs)-1e-9).mean(), (sums>=obs-1e-9).mean(), len(nz)

def block(phase):
    w=wide(load(phase))
    P(f"\n################ {phase}: N={len(w)} poses, {w.target.nunique()} targets, {w.component.nunique()} components")
    cs=w.groupby('component').size().sort_values(ascending=False)
    P("largest components (poses):", dict(cs.head(6)), "| median comp size", cs.median(), "| top1 share %.1f%%"%(100*cs.iloc[0]/len(w)))
    ct=w.groupby('component').target.nunique().sort_values(ascending=False)
    P("largest components (targets):", dict(ct.head(6)))
    for cn,m in {"all":np.ones(len(w),bool),"clean":w.pocket_class.isin(CLEAN).values,"special":w.pocket_class.isin(SPECIAL).values}.items():
        ww=w[m].reset_index(drop=True)
        for arm in ["pocket_aimnet2_tethered","classical_mm_pocket_tethered"]:
            base,fin,trig,ok=gated(ww,arm)
            d=fin.astype(int)-base.astype(int); comp=ww.component.values
            resc=int((d==1).sum()); regr=int((d==-1).sum())
            # target-level collapse (a target has 2 co-folding models)
            tg=ww.target.values
            dt=pd.Series(d).groupby(tg).sum(); t_resc=int((dt>0).sum())
            pe=binomtest(resc,resc+regr,.5).pvalue if resc+regr else 1
            pt=binomtest(t_resc,t_resc,.5).pvalue if t_resc else 1
            p2,p1,nz=signflip_exact(d.astype(float),comp)
            pw,pwci,eq,eqci,ppw,peq,pzero=boot(d.astype(float),comp)
            rc=pd.Series(d).groupby(comp).sum(); rc=rc[rc>0].sort_values(ascending=False)
            # eligible = correct & PB-fail untouched
            elig=int((ww.untouched__correct & ~ww.untouched__pb).sum())
            P(f"[{cn:7s}] {arm:28s} n={len(ww)} base={100*base.mean():.2f}% gated={100*fin.mean():.2f}% resc={resc} regr={regr} eligible(correct&PBfail)={elig} trig={int(trig.sum())} | pose-McNemar p={pe:.4f} target-McNemar p={pt:.4f} | comp sign-flip exact p2={p2:.4f} p1={p1:.4f} nz-comps={nz} | pw {100*pw:.2f} [{100*pwci[0]:.2f},{100*pwci[1]:.2f}] P(<=0)={ppw:.4f} P(==0)={pzero:.4f}| eq {100*eq:.2f} [{100*eqci[0]:.2f},{100*eqci[1]:.2f}] P(<=0)={peq:.4f}")
            P("     rescues per component:", dict(rc), "| share of top comp %.0f%%"%(100*rc.iloc[0]/rc.sum() if len(rc) else 0))
            if arm=="pocket_aimnet2_tethered" and len(rc)>1:
                # leave-one-component-out sensitivity: remove top component entirely
                top=rc.index[0]; mm=comp!=top
                b2=base[mm]; f2=fin[mm]
                p2b,p1b,nzb=signflip_exact(d[mm].astype(float),comp[mm])
                pw2,pwci2,eq2,eqci2,_,peq2,_=boot(d[mm].astype(float),comp[mm])
                P(f"     drop top comp {top}: n={mm.sum()} base={100*b2.mean():.2f}% gated={100*f2.mean():.2f}% resc={int(((~b2)&f2).sum())} | exact comp p2={p2b:.4f} | eq {100*eq2:.2f} [{100*eqci2[0]:.2f},{100*eqci2[1]:.2f}] pw {100*pw2:.2f} [{100*pwci2[0]:.2f},{100*pwci2[1]:.2f}]")
    return w

wt=block("test_86_locked")
wd=block("dev_310")

# nested LOCO folds in frozen config
cfg=json.load(open("E:/JCIM/projects/01_cofold_mlip_refinement/work/dev_310/frozen_gate_config.json"))
f=pd.DataFrame(cfg["nested_loco_folds"])
P("\n######## nested_loco_folds in frozen_gate_config.json:", len(f), "folds")
P("selected arms:", dict(f.selected_arm.value_counts()), "| selected_pb:", dict(f.selected_pb.value_counts()), "| thresh:", dict(f.selected_thresh.value_counts()))
P("total rescues", f.held_out_rescues.sum(), "regr", f.held_out_regressions.sum(), "failed", f.held_out_n_triggered_failed.sum())
fs=f.sort_values("held_out_rescues",ascending=False)
P(fs[["held_out_component","held_out_rescues","held_out_eq_comp_net_gain"]].head(8).to_string(index=False))
P("components with >=1 rescue:", int((f.held_out_rescues>0).sum()), "of", len(f), "| top1 share %.0f%%"%(100*fs.held_out_rescues.iloc[0]/f.held_out_rescues.sum()))
g=f.held_out_eq_comp_net_gain.values
P("mean fold eq gain %.5f  (config says %.5f); excluding 7fw3 fold: %.5f ; excluding top 2: %.5f"%(g.mean(), cfg["best_gate"]["nested_loco_eq_comp_net_gain"], f[~f.held_out_component.str.startswith("7fw3")].held_out_eq_comp_net_gain.mean(), np.sort(g)[:-2].mean()))
# bootstrap over folds
rng=np.random.default_rng(3); bs=np.array([g[rng.integers(0,len(g),len(g))].mean() for _ in range(100000)])
P("nested LOCO eq-comp gain over 27 held-out comps: mean %.2f pp, bootstrap 95%% CI [%.2f, %.2f]"%(100*g.mean(),*(100*np.percentile(bs,[2.5,97.5]))))
open("E:/JCIM/projects/01_cofold_mlip_refinement/audit_2026-11-25/sonnet55_v2_stats_output.txt","w").write("\n".join(out))
