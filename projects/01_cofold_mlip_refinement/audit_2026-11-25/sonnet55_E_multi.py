import sys, json, glob
sys.path.insert(0, "E:/JCIM/projects/01_cofold_mlip_refinement/audit_2026-11-25")
from sonnet55_common import *
R=ROOT+"/work/test_86_locked/"
files=['go_nogo_summary.csv','per_protocol_summary.csv','primary_clean_pockets_itt.csv','primary_clean_pockets_pp.csv','secondary_special_pockets_itt.csv','secondary_special_pockets_pp.csv']
tot=0; sig=0; sig_joint=0; nj=0
for f in files:
    d=pd.read_csv(R+f); tot+=len(d)
    nj+=d.Joint_McNemar_p.notna().sum(); sig_joint+=(d.Joint_McNemar_p<0.05).sum()
    # exclude untouched-vs-untouched
print("holdout summary rows",tot,"joint p-values",nj,"joint p<0.05 (uncorrected)",sig_joint)
d=pd.concat([pd.read_csv(R+f).assign(f=f) for f in files]); d=d[(d.Comparator=='untouched')&(d.Arm!='untouched')&(d.Model=='pooled_both')]
print("pooled vs-untouched joint tests:",len(d)," with p<0.05:", int((d.Joint_McNemar_p<0.05).sum()))
print(d[d.Joint_McNemar_p<0.05][['f','Arm','Joint_Rescues','Joint_Regressions','Joint_McNemar_p']].to_string())
# dev
D=ROOT+"/work/dev_310/"
tot=0
for f in files:
    x=pd.read_csv(D+f); tot+=len(x)
print("dev summary rows",tot)
# folds
cfg=json.load(open(D+"frozen_gate_config.json"))
fo=pd.DataFrame(cfg['nested_loco_folds'])
print("folds",len(fo)," folds with >=1 rescue:",int((fo.held_out_rescues>0).sum())," rescues total",fo.held_out_rescues.sum()," max single fold",fo.held_out_rescues.max())
# grid size
arms=6; n=1+arms*(4*2+1); print("grid candidates",n)
# similarity of rescues
try:
    ann=pd.read_csv("E:/JCIM/data/runs_n_poses_v6/annotations.csv")
    print(ann.columns.tolist()[:30])
except Exception as e: print("no annotations",e)
