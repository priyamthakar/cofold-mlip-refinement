import sys
sys.path.insert(0, "E:/JCIM/projects/01_cofold_mlip_refinement/audit_2026-11-25")
from sonnet55_common import *
from scipy.stats import binomtest
import itertools

out = []
def P(*a):
    s = " ".join(str(x) for x in a)
    print(s); out.append(s)

REFINED = [a for a in ARMS if a != "untouched"]

def gated_final(w, arm):
    base = (w["untouched__correct"] & w["untouched__pb"]).values
    trig = (~w["untouched__pb"]).values
    ref_j = (w[f"{arm}__correct"] & w[f"{arm}__pb"]).values
    ref_ok = w[f"{arm}__ok"].values
    final = np.where(trig, np.where(ref_ok, ref_j, base), base)  # ITT fallback
    return base, final, trig

def comp_boot(delta, comp, n=20000, seed=1):
    """cluster bootstrap over components, pose-weighted and equal-component; delta is per-pose 0/+-1"""
    rng = np.random.default_rng(seed)
    comps = pd.unique(comp)
    idx = {c: np.where(comp == c)[0] for c in comps}
    s = np.array([delta[idx[c]].sum() for c in comps], float)
    m = np.array([len(idx[c]) for c in comps], float)
    mean_c = s / m
    pw, eq = [], []
    K = len(comps)
    for _ in range(n):
        pick = rng.integers(0, K, K)
        pw.append(s[pick].sum() / m[pick].sum())
        eq.append(mean_c[pick].mean())
    pw = np.array(pw); eq = np.array(eq)
    return (delta.mean(), np.percentile(pw, [2.5, 97.5]), mean_c.mean(), np.percentile(eq, [2.5, 97.5]),
            (pw <= 0).mean(), (eq <= 0).mean())

def comp_signflip(delta, comp, n=200000, seed=2):
    """One-sided/two-sided sign-flip permutation at component level: flip sign of each component's summed delta."""
    rng = np.random.default_rng(seed)
    comps = pd.unique(comp)
    s = np.array([delta[comp == c].sum() for c in comps], float)
    nz = s[s != 0]
    obs = s.sum()
    if len(nz) == 0:
        return 1.0, 1.0, 0
    if len(nz) <= 20:
        sums = []
        for signs in itertools.product([-1, 1], repeat=len(nz)):
            sums.append((np.array(signs) * nz).sum())
        sums = np.array(sums)
        p2 = (np.abs(sums) >= abs(obs) - 1e-9).mean()
        p1 = (sums >= obs - 1e-9).mean()
    else:
        flips = rng.choice([-1, 1], size=(n, len(nz)))
        sums = (flips * nz).sum(1)
        p2 = (np.abs(sums) >= abs(obs) - 1e-9).mean()
        p1 = (sums >= obs - 1e-9).mean()
    return p2, p1, len(nz)

def report(phase, w):
    P(f"\n===== {phase}: component-level inference for the frozen gate (pocket_aimnet2_tethered, PB-fail trigger, ITT fallback) =====")
    comp = w["component"].values
    for cn, m in {"all": np.ones(len(w), bool), "clean(primary)": w.pocket_class.isin(CLEAN).values,
                  "special(secondary)": w.pocket_class.isin(SPECIAL).values}.items():
        ww = w[m]
        for arm in ["pocket_aimnet2_tethered", "classical_mm_pocket_tethered"]:
            base, final, trig = gated_final(ww, arm)
            d = final.astype(int) - base.astype(int)
            c = ww["component"].values
            resc = int((d == 1).sum()); regr = int((d == -1).sum())
            pe = binomtest(resc, resc + regr, .5).pvalue if resc + regr else 1.0
            pw, pwci, eq, eqci, ppw, peq = comp_boot(d.astype(float), c)
            p2, p1, nzc = comp_signflip(d.astype(float), c)
            rc = pd.Series(d).groupby(c).sum()
            n_comp_resc = int((rc > 0).sum()); n_comp = len(rc)
            tg = pd.Series(ww["target"].values)
            n_targ_resc = int(pd.Series(d > 0).groupby(tg.values).any().sum())
            P(f"[{cn:20s}] GATED {arm:30s} n={len(ww)} comps={n_comp} base={100*base.mean():.2f}% gated={100*final.mean():.2f}% resc={resc} regr={regr} "
              f"rescue-comps={n_comp_resc} rescue-targets={n_targ_resc} | exact pose-McNemar p2={pe:.4f} | comp sign-flip perm p2={p2:.4f} p1={p1:.4f} (nonzero comps {nzc}) | "
              f"pose-wtd net={100*pw:.2f}pp CI[{100*pwci[0]:.2f},{100*pwci[1]:.2f}] P(boot<=0)={ppw:.4f} | eq-comp net={100*eq:.2f}pp CI[{100*eqci[0]:.2f},{100*eqci[1]:.2f}] P(boot<=0)={peq:.4f}")
    # per-model split
    for mdl in ["boltz2", "protenix"]:
        ww = w[w.model == mdl]
        base, final, trig = gated_final(ww, "pocket_aimnet2_tethered")
        d = final.astype(int) - base.astype(int)
        P(f"   model={mdl}: n={len(ww)} base={100*base.mean():.2f}% gated={100*final.mean():.2f}% resc={(d==1).sum()} regr={(d==-1).sum()}")

def unconditional(phase, w):
    P(f"\n===== {phase}: unconditional arm vs untouched, component-clustered =====")
    comp = w["component"].values
    for cn, m in {"all": np.ones(len(w), bool), "clean": w.pocket_class.isin(CLEAN).values,
                  "special": w.pocket_class.isin(SPECIAL).values}.items():
        ww = w[m]
        for arm in REFINED:
            base = (ww["untouched__correct"] & ww["untouched__pb"]).values
            j = joint(ww, arm, True).values.astype(bool)
            d = j.astype(int) - base.astype(int)
            c = ww["component"].values
            resc = int((d == 1).sum()); regr = int((d == -1).sum())
            pe = binomtest(resc, resc + regr, .5).pvalue if resc + regr else 1.0
            pw, pwci, eq, eqci, ppw, peq = comp_boot(d.astype(float), c, n=5000)
            p2, p1, nzc = comp_signflip(d.astype(float), c, n=50000)
            P(f"[{cn:7s}] {arm:30s} base={100*base.mean():.2f}% arm={100*j.mean():.2f}% resc={resc} regr={regr} exactP={pe:.4f} compPermP2={p2:.4f} "
              f"pwNet={100*pw:.2f}[{100*pwci[0]:.2f},{100*pwci[1]:.2f}] eqNet={100*eq:.2f}[{100*eqci[0]:.2f},{100*eqci[1]:.2f}]")

if __name__ == "__main__":
    wt = wide(load("test_86_locked"))
    wd = wide(load("dev_310"))
    report("test_86_locked", wt)
    unconditional("test_86_locked", wt)
    report("dev_310", wd)
    unconditional("dev_310", wd)
    open("E:/JCIM/projects/01_cofold_mlip_refinement/audit_2026-11-25/sonnet55_F_stats_output.txt", "w").write("\n".join(out))
