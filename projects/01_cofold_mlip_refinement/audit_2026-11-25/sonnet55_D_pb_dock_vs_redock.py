"""Holdout untouched poses: PoseBusters 'redock' (project, uses crystal ligand as mol_true) vs 'dock' (no crystal). Local CPU, read-only."""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, sys
from posebusters import PoseBusters
ROOT="E:/JCIM/projects/01_cofold_mlip_refinement"
d=pd.read_csv(f"{ROOT}/work/test_86_locked/scored_results.csv")
def loc(p): return p.replace("/content/jcim_repo/projects/01_cofold_mlip_refinement", ROOT)
u=d[d.arm=="untouched"].reset_index(drop=True)
b_dock=PoseBusters(config="dock"); b_red=PoseBusters(config="redock")
res=[]
for i,r in u.iterrows():
    gt=f"{ROOT}/work/test_86_locked/ground_truth/{r.target}/ligand_files/{r.ligand_instance_chain}.sdf"
    try:
        dd=b_dock.bust([loc(r.ligand_sdf)], None, loc(r.receptor_pdb)).iloc[0]
        bc={k:bool(v) for k,v in dd.items() if isinstance(v,(bool,np.bool_)) and "rmsd" not in k.lower()}
        dock_pass=all(bc.values()); dock_fail=[k for k,v in bc.items() if not v]
    except Exception as e:
        dock_pass=None; dock_fail=[f"ERR:{type(e).__name__}"]
    res.append(dict(model=r.model,target=r.target,pb_redock_project=bool(r.pb_all_pass),pb_dock_rerun=dock_pass,dock_fail=";".join(dock_fail),chir_redock=r.pb_chirality,correct=r.correct))
out=pd.DataFrame(res); out.to_csv("sonnet55_D_pb_dock_vs_redock_output.csv",index=False)
print(pd.crosstab(out.pb_redock_project,out.pb_dock_rerun,dropna=False))
print("chirality-fail under redock (n)",int((out.chir_redock==False).sum())," ; of those dock passes:",int(((out.chir_redock==False)&(out.pb_dock_rerun==True)).sum()))
print(out[out.pb_redock_project!=out.pb_dock_rerun].dock_fail.value_counts().head(10))
