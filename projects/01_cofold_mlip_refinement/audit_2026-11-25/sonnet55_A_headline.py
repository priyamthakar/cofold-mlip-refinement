import sys
sys.path.insert(0, "E:/JCIM/projects/01_cofold_mlip_refinement/audit_2026-11-25")
from sonnet55_common import *
from scipy.stats import binomtest

out = []
def P(*a):
    s = " ".join(str(x) for x in a)
    print(s); out.append(s)

def gate(w, arm="pocket_aimnet2_tethered", itt=True, mask=None):
    """Frozen rule: if untouched fails PB -> use refined arm else untouched. (strain thresh 999 inactive)"""
    if mask is None:
        mask = np.ones(len(w), bool)
    ww = w[mask]
    base_j = ww["untouched__correct"] & ww["untouched__pb"]
    trig = ~ww["untouched__pb"]
    ref_j = ww[f"{arm}__correct"] & ww[f"{arm}__pb"]
    ref_ok = ww[f"{arm}__ok"]
    if itt:
        final = np.where(trig, np.where(ref_ok, ref_j, base_j), base_j)
        ev = np.ones(len(ww), bool)
    else:
        ev = ~(trig & ~ref_ok)
        final = np.where(trig, ref_j, base_j)
        final = final[ev.values]
        base_j = base_j[ev]
        return base_j.values, final, ww[ev], int(trig.sum()), int((trig & ~ref_ok).sum())
    return base_j.values, final, ww, int(trig.sum()), int((trig & ~ref_ok).sum())

def summarize(phase):
    d = load(phase)
    w = wide(d)
    P(f"\n######## {phase}  N poses={len(w)} targets={w.target.nunique()} components={w.component.nunique()}")
    cohorts = {"all": np.ones(len(w), bool),
               "clean": w.pocket_class.isin(CLEAN).values,
               "special": w.pocket_class.isin(SPECIAL).values}
    for cn, m in cohorts.items():
        ww = w[m]
        P(f"--- cohort {cn}: N={len(ww)}, scoreable-untouched={int(ww['untouched__ok'].sum())}")
        for arm in ARMS:
            for itt in (True, False):
                j = joint(ww, arm, itt)
                ju = (ww["untouched__correct"] & ww["untouched__pb"])
                if itt:
                    e = ww["untouched__ok"]
                else:
                    e = ww[f"{arm}__ok"] & ww["untouched__ok"]
                jj = j[e].astype(float); uu = ju[e].astype(float)
                resc = int(((uu == 0) & (jj == 1)).sum()); regr = int(((uu == 1) & (jj == 0)).sum())
                acc = ww[f"{arm}__correct"].where(ww[f"{arm}__ok"], ww["untouched__correct"] if itt else np.nan)[e].astype(float).mean()
                pbm = ww[f"{arm}__pb"].where(ww[f"{arm}__ok"], ww["untouched__pb"] if itt else np.nan)[e].astype(float).mean()
                p = binomtest(resc, resc + regr, 0.5).pvalue if resc + regr else 1.0
                P(f"  {arm:30s} {'ITT' if itt else 'PP '} n={int(e.sum()):4d} joint={100*jj.mean():6.2f}% (untouched {100*uu.mean():6.2f}%) acc={100*acc:6.2f}% pb={100*pbm:6.2f}% resc={resc:3d} regr={regr:3d} p={p:.4f}")
    # gate
    for cn, m in cohorts.items():
        for itt in (True, False):
            base, fin, ww, ntrig, nfail = gate(w, mask=m, itt=itt)
            resc = int(((~base) & fin).sum()); regr = int((base & ~fin).sum())
            P(f"GATE {cn:8s} {'ITT' if itt else 'PP '} n_eval={len(base)} base={100*base.mean():.2f}% gated={100*fin.mean():.2f}% resc={resc} regr={regr} trig={ntrig} trig_failed={nfail}")
    return w

if __name__ == "__main__":
    wt = summarize("test_86_locked")
    wd = summarize("dev_310")
    open("E:/JCIM/projects/01_cofold_mlip_refinement/audit_2026-11-25/sonnet55_A_headline_output.txt", "w").write("\n".join(out))
