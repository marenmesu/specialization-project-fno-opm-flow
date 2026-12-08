import numpy as np, json, re
src=open('train_fno_fault.py').read().split('\n')
code='\n'.join(src[114:237])   # load_and_prepare ... ridge_baseline (numpy only)
exec('import numpy as np\n'+code)
data=load_and_prepare('dataset_fault1000.npz',False,20,0)
keys=data['keys']; nk=len(keys); t=data['t_years']
tr,va,te=data['train'],data['val'],data['test']
print('split',len(tr),len(va),len(te))
true=data['C'][te]
pred=ridge_baseline(data)
m=curve_metrics(pred,true,keys)
print(f"{'curve':16s} relL2")
for k in keys: print(f'{k:16s} {m[k]["rel_L2"]:.3f}')
print('mean relL2 over curves:',np.mean([m[k]['rel_L2'] for k in keys]).round(3))
for w in ('PROD1','PROD2','PROD3'):
    j=keys.index(f'S_WWCT_{w}')
    bt=breakthrough_times(true[:,j],t); bp=breakthrough_times(pred[:,j],t)
    print(w,'breakthrough MAE years',np.mean(np.abs(bt-bp)).round(3),'true range',bt.min().round(2),bt.max().round(2))
# learning curve: ridge with n_train subsets, same val/test
def ridge_n(ntr):
    d=dict(data); d['train']=tr[:ntr]
    # note: normalisation stats stay from the full train set (fine for a baseline learning curve)
    p=ridge_baseline(d); mm=curve_metrics(p,true,keys)
    return np.mean([mm[k]['rel_L2'] for k in keys])
print('learning curve (ridge, mean relL2):')
lc={}
for n in (50,100,200,400,800):
    lc[n]=float(ridge_n(min(n,len(tr)))); print(n,round(lc[n],3))
json.dump({'per_curve':{k:m[k] for k in keys},'learning_curve':lc},open('ridge_metrics.json','w'),indent=1)
