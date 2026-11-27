import sys
sys.path.insert(0, "E:/JCIM/projects/01_cofold_mlip_refinement/audit_2026-11-25")
from sonnet55_common import *
pd.set_option('display.width',300); pd.set_option('display.max_columns',60); pd.set_option('display.max_colwidth',45)
for phase in ['test_86_locked','dev_310']:
    d = load(phase)
    w = wide(d)
    arm='pocket_aimnet2_tethered'
    base = (w.untouched__correct & w.untouched__pb)
    trig = ~w.untouched__pb
    ref_j = (w[f'{arm}__correct'] & w[f'{arm}__pb']) & w[f'{arm}__ok']
    resc = trig & ref_j & ~base
    print('=====',phase,'rescue pool: untouched correct & PB-fail =', int((trig & w.untouched__correct).sum()), ' of poses ', len(w), ' PB-fail untouched', int(trig.sum()), ' untouched joint', int(base.sum()))
    print(' of the PB-fail+correct pool, rescued:', int(resc.sum()))
    print(' rescues that were ALREADY raw-correct untouched:', int((resc & w.untouched__correct).sum()), ' | not raw-correct untouched (true accuracy improvements):', int((resc & ~w.untouched__correct).sum()))
    # raw-acc changes under gate
    final_correct = np.where(trig, np.where(w[f'{arm}__ok'], w[f'{arm}__correct'], w.untouched__correct), w.untouched__correct)
    rr = int(((~w.untouched__correct)&final_correct).sum()); rg=int((w.untouched__correct&~final_correct).sum())
    print(' gated RAW accuracy: rescues',rr,'regressions',rg,' base acc',round(100*w.untouched__correct.mean(),2),'-> gated',round(100*final_correct.mean(),2))
    # sub-check breakdown of untouched failures
    u = d[d.arm=='untouched'].set_index(KEY).reindex(w.set_index(KEY).index)
    r = d[d.arm==arm].set_index(KEY).reindex(w.set_index(KEY).index)
    sub=['pb_no_clashes','pb_bond_lengths','pb_bond_angles','pb_internal_energy','pb_chirality','pb_double_bond_stereo']
    tr = trig.values
    print(' untouched PB-fail poses n=',tr.sum(),' sub-check failure counts (False):')
    for s in sub: print('   ',s,int((u[s][tr]==False).sum()))
    allrec = tr & (~(u[sub].astype('boolean').fillna(True).astype(bool)).all(axis=1)).values
    other = tr & (u[sub].astype('boolean').fillna(True).astype(bool)).all(axis=1).values
    print('   PB-fail poses where none of the 6 recorded sub-checks failed (i.e. failure in an unrecorded check):', int(other.sum()))
    print(' pb_total_checks distribution untouched:', u.pb_total_checks.value_counts().to_dict())
    print(' pb_no_clashes (min dist to protein) fail among rescued:', int((u['pb_no_clashes'][resc.values]==False).sum()),'/',int(resc.sum()))
    if phase=='test_86_locked':
        x = w[resc][['model','target','component','pocket_class','untouched__rmsd','untouched__lddt',f'{arm}__rmsd',f'{arm}__lddt']].copy()
        x['clash_fail_untouched']=u['pb_no_clashes'][resc.values].values
        x['bondlen_fail']=u['pb_bond_lengths'][resc.values].values
        x['angle_fail']=u['pb_bond_angles'][resc.values].values
        x['inte_fail']=u['pb_internal_energy'][resc.values].values
        x['chir_fail']=u['pb_chirality'][resc.values].values
        print(x.to_string())
        print(x.component.value_counts())
        print('release dates of rescued:'); print(w[resc][['target','release_date','ligand_smiles']].to_string())
