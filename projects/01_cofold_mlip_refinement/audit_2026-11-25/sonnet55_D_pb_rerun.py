"""Re-run PoseBusters (redock, same call as score_poses.py:160-162) on the 9 holdout rescues, untouched vs refined.
Local CPU. Read-only on project files."""
import sys, warnings
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from posebusters import PoseBusters
ROOT="E:/JCIM/projects/01_cofold_mlip_refinement"
d=pd.read_csv(f"{ROOT}/work/test_86_locked/scored_results.csv")
rescued=[("boltz2","8hx2__1__1.A__1.B_1.C"),("boltz2","8br5__1__1.A__1.E"),("boltz2","8wjy__1__1.A__1.B"),
 ("protenix","8i2u__1__1.A__1.B_1.C"),("protenix","8j3c__1__1.A__1.B_1.C"),("protenix","8hym__1__2.A__2.B_2.C"),
 ("protenix","8hxh__1__1.A__1.B_1.C"),("protenix","8hyp__1__2.A__2.B_2.C"),("protenix","8qel__1__1.B__1.C")]
def loc(p): return p.replace("/content/jcim_repo/projects/01_cofold_mlip_refinement", ROOT)
buster=PoseBusters(config="redock")
rows=[]
for model,t in rescued:
    for arm in ["untouched","pocket_aimnet2_tethered"]:
        r=d[(d.model==model)&(d.target==t)&(d.arm==arm)].iloc[0]
        gt=f"{ROOT}/work/test_86_locked/ground_truth/{t}/ligand_files/{r.ligand_instance_chain}.sdf"
        try:
            df=buster.bust([loc(r.ligand_sdf)], gt, loc(r.receptor_pdb))
            row=df.iloc[0]
            boolcols={k:bool(v) for k,v in row.items() if isinstance(v,(bool,np.bool_)) and "rmsd" not in k.lower()}
            fails=[k for k,v in boolcols.items() if not v]
            rows.append((model,t,arm,r.pb_all_pass,all(boolcols.values()),fails))
        except Exception as e:
            rows.append((model,t,arm,r.pb_all_pass,None,[f"ERR {type(e).__name__}: {str(e)[:100]}"]))
    print(rows[-2]); print(rows[-1], flush=True)
pd.DataFrame(rows,columns=["model","target","arm","pb_all_pass_project","pb_all_pass_rerun","failed_checks"]).to_csv("sonnet55_D_pb_rerun_output.csv",index=False)
# list all check names once
df=buster.bust([loc(r.ligand_sdf)], gt, loc(r.receptor_pdb))
print("ALL CHECK COLUMNS:", list(df.columns))
