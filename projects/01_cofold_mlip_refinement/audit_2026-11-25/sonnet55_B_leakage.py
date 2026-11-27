import sys
sys.path.insert(0, "E:/JCIM/projects/01_cofold_mlip_refinement/audit_2026-11-25")
from sonnet55_common import *
sp = pd.read_csv(SPLIT)
dev=sp[sp.split=='development']; te=sp[sp.split=='test']
print('entry overlap', len(set(dev.entry_pdb_id)&set(te.entry_pdb_id)))
print('target overlap', len(set(dev.target)&set(te.target)))
print('component overlap', len(set(dev.component)&set(te.component)))
print('ligand smiles exact overlap', len(set(dev.ligand_smiles)&set(te.ligand_smiles)), sorted(set(dev.ligand_smiles)&set(te.ligand_smiles))[:10])
print('scaffold overlap', len(set(dev.scaffold)&set(te.scaffold)), sorted(set(dev.scaffold)&set(te.scaffold))[:15])
print('protein_group overlap', len(set(dev.protein_group)&set(te.protein_group)))
# test component sizes
cs=te.groupby('component').size().sort_values(ascending=False)
print('test comps', len(cs), cs.head(10).to_dict(), 'singletons', int((cs==1).sum()))
ds=dev.groupby('component').size().sort_values(ascending=False)
print('dev comps', len(ds), ds.head(5).to_dict(), 'singletons', int((ds==1).sum()))
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
def fp(s):
    m=Chem.MolFromSmiles(s)
    return AllChem.GetMorganFingerprintAsBitVect(m,2,2048) if m else None
dfp=[(t,fp(s)) for t,s in zip(dev.target,dev.ligand_smiles)]
tfp=[(t,fp(s)) for t,s in zip(te.target,te.ligand_smiles)]
mx=[]
for t,f in tfp:
    sims=DataStructs.BulkTanimotoSimilarity(f,[x[1] for x in dfp])
    i=int(np.argmax(sims)); mx.append((sims[i],t,dfp[i][0]))
mx.sort(reverse=True)
print('max cross-split Morgan Tanimoto top5', mx[:5])
print('n test ligands with a dev ligand >=0.5:', sum(1 for m in mx if m[0]>=0.5),' >=0.7:', sum(1 for m in mx if m[0]>=0.7), ' >=0.85:',sum(1 for m in mx if m[0]>=0.85))
