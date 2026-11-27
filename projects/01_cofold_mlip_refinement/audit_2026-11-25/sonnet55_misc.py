import sys
sys.path.insert(0, "E:/JCIM/projects/01_cofold_mlip_refinement/audit_2026-11-25")
from sonnet55_common import *
from scipy.stats import binomtest
out=[]
def P(*a):
    s=" ".join(str(x) for x in a); print(s); out.append(s)
for ph in ['test_86_locked','dev_310']:
    d=load(ph); w=wide(d)
    P(f"\n===== {ph}")
    P("pb_total_checks by arm:", {a: g.pb_total_checks.value_counts(dropna=False).to_dict() for a,g in d.groupby('arm')})
    # regressions of gate by construction, all arms
    base=(w.untouched__correct&w.untouched__pb).values; trig=(~w.untouched__pb).values
    for arm in ARMS[1:]:
        rj=(w[f'{arm}__correct']&w[f'{arm}__pb']).values; ok=w[f'{arm}__ok'].values
        fin=np.where(trig,np.where(ok,rj,base),base)
        P(f"  PB-trigger gate with {arm:30s}: joint {100*base.mean():.2f}->{100*fin.mean():.2f}  resc={int((~base&fin).sum())} regr={int((base&~fin).sum())}")
    # chirality persistent
    u=d[d.arm=='untouched'].set_index(KEY).reindex(w.set_index(KEY).index)
    chir_fail=(u.pb_chirality==False).values
    P(f"  untouched chirality-fail poses: {chir_fail.sum()} / {len(w)} ({100*chir_fail.mean():.1f}%); of which raw-correct: {int((chir_fail&w.untouched__correct.values).sum())}")
    anyfix=np.zeros(len(w),bool)
    for arm in ARMS[1:]:
        a=d[d.arm==arm].set_index(KEY).reindex(w.set_index(KEY).index)
        anyfix|= chir_fail & (a.pb_chirality==True).values
    P(f"  of chirality-fail untouched poses, number whose chirality passes in ANY refined arm: {int(anyfix.sum())}")
    # PB pass-rate ceiling
    P(f"  untouched raw-correct poses: {int(w.untouched__correct.sum())}; of them PB-fail: {int((w.untouched__correct&~w.untouched__pb).sum())}; of those chirality-fail: {int((w.untouched__correct&~w.untouched__pb&chir_fail).sum())}")
    # gated AIMNet2 vs always-classical-tethered paired
    arm='pocket_aimnet2_tethered'
    rj=(w[f'{arm}__correct']&w[f'{arm}__pb']).values; ok=w[f'{arm}__ok'].values
    gA=np.where(trig,np.where(ok,rj,base),base)
    cj=joint(w,'classical_mm_pocket_tethered',True).values.astype(bool)
    P(f"  gatedAIMNet2 {100*gA.mean():.2f}% vs always-classical-tethered {100*cj.mean():.2f}%: gate-only wins {int((gA&~cj).sum())}, classical-only wins {int((~gA&cj).sum())}")
    uj=joint(w,'pocket_aimnet2_tethered',True).values.astype(bool)
    P(f"  gatedAIMNet2 vs always-AIMNet2-tethered: gate-only wins {int((gA&~uj).sum())}, always-only wins {int((~gA&uj).sum())}")
    # all-arms gated table
    arm='classical_mm_pocket_tethered'
    rj=(w[f'{arm}__correct']&w[f'{arm}__pb']).values; ok=w[f'{arm}__ok'].values
    gC=np.where(trig,np.where(ok,rj,base),base)
    P(f"  gatedClassicalTethered {100*gC.mean():.2f}% vs gatedAIMNet2 {100*gA.mean():.2f}%: classical-only {int((gC&~gA).sum())}, aimnet-only {int((~gC&gA).sum())}")
    # raw accuracy by arm: unconditional (project co-primary)
    for arm in ARMS[1:]:
        c=w[f'{arm}__correct'].where(w[f'{arm}__ok'], w.untouched__correct).values
        P(f"  RAW ACC {arm:30s} {100*c.mean():.2f}% vs untouched {100*w.untouched__correct.mean():.2f}%  resc={int((~w.untouched__correct.values&c).sum())} regr={int((w.untouched__correct.values&~c).sum())}")
open("E:/JCIM/projects/01_cofold_mlip_refinement/audit_2026-11-25/sonnet55_misc_output.txt","w").write("\n".join(out))
