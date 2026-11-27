import sys
sys.path.insert(0, "E:/JCIM/projects/01_cofold_mlip_refinement/audit_2026-11-25")
from sonnet55_common import *
pd.set_option('display.width',250)
sp = pd.read_csv(SPLIT)
print(sp.groupby('split').release_date.agg(['min','max']))
print(sp.groupby('split').size())
# dev comp 7fw3 details
big = sp[sp.component=='7fw3__1__1.A__1.B']
print('7fw3 component: n=',len(big),' release range',big.release_date.min(),big.release_date.max(), ' n entries',big.entry_pdb_id.nunique(),' n scaffolds',big.scaffold.nunique(), 'protein_group', big.protein_group.nunique())
print(big.head(5)[['target','entry_pdb_id','release_date','ligand_smiles','group_key']].to_string())
print(big.group_key.str.split('__').str[0].value_counts().head())

def gate_delta(w, arm='pocket_aimnet2_tethered'):
    base=(w.untouched__correct & w.untouched__pb).values
    trig=(~w.untouched__pb).values
    rj=(w[f'{arm}__correct']&w[f'{arm}__pb']).values; ok=w[f'{arm}__ok'].values
    fin=np.where(trig,np.where(ok,rj,base),base)
    return base,fin
wd = wide(load('dev_310'))
for name,m in [('dev ALL', np.ones(len(wd),bool)), ('dev excluding 7fw3', (wd.component!='7fw3__1__1.A__1.B').values), ('dev only 7fw3',(wd.component=='7fw3__1__1.A__1.B').values),
               ('dev clean excl 7fw3', (wd.pocket_class.isin(CLEAN)&(wd.component!='7fw3__1__1.A__1.B')).values), ('dev clean only 7fw3',(wd.pocket_class.isin(CLEAN)&(wd.component=='7fw3__1__1.A__1.B')).values)]:
    b,f=gate_delta(wd[m])
    print(f'{name:25s} n={m.sum()} comps={wd[m].component.nunique()} base={100*b.mean():.2f}% gated={100*f.mean():.2f}% resc={int((~b&f).sum())} regr={int((b&~f).sum())}')
print(wd[wd.component=='7fw3__1__1.A__1.B'].pocket_class.value_counts())
print('dev pocket_class distribution by component size:')
print(wd.groupby('pocket_class').component.nunique())
# rescues per dev component
base,fin=gate_delta(wd)
r=pd.Series((~base&fin).astype(int)).groupby(wd.component.values).sum(); r=r[r>0].sort_values(ascending=False); print(r)
# unconditional arms w/o 7fw3
for arm in ARMS[1:]:
    mm=(wd.component!='7fw3__1__1.A__1.B').values
    ww=wd[mm]; j=joint(ww,arm,True).values.astype(bool); b=(ww.untouched__correct&ww.untouched__pb).values
    print(f'  excl 7fw3 {arm:30s} base={100*b.mean():.2f}% arm={100*j.mean():.2f}% resc={int((~b&j).sum())} regr={int((b&~j).sum())}')
