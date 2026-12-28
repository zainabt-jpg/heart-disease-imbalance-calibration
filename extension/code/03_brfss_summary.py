import pandas as pd, numpy as np
R=pd.read_csv('external_data/results.csv')
print(R.state.nunique(),'states')
# A: AUC/calibration of raw models by strategy
raw=R[R['var']=='raw']
A=raw.groupby(['model','strat']).agg(auc=('auc','median'),citl=('citl','median'),slope=('slope','median'),ll=('ll','median')).round(4); print(A)
base=raw[raw.strat=='none'].set_index(['model','state'])
for (m,s),g in raw[raw.strat!='none'].groupby(['model','strat']):
    d=g.set_index(['model','state']).auc-base.auc.reindex(g.set_index(['model','state']).index)
    print(m,s,'dAUC median',round(d.median(),4),'max|d|',round(d.abs().max(),4))
# B on 'none'
for v in ['B1_oracle','B2_EM']:
    for m in ['LR','LGBM']:
        a=R[(R.model==m)&(R.strat=='none')&(R['var']=='raw')].set_index('state')
        b=R[(R.model==m)&(R.strat=='none')&(R['var']==v)].set_index('state')
        c=(b.citl.abs()<a.citl.abs()); l=(b.ll<a.ll)
        print(v,m,'citl better %',round(c.mean()*100,1),'ll better %',round(l.mean()*100,1),'both %',round((c&l).mean()*100,1),'median dLL',round((a.ll-b.ll).median(),5),'median|citl| raw->new',round(a.citl.abs().median(),3),round(b.citl.abs().median(),3))
# undo for corrected
for s in ['weights','under','smote']:
  for m in ['LR','LGBM']:
    g=R[(R.model==m)&(R.strat==s)].pivot(index='state',columns='var',values='citl')
    if 'undo_only' in g: print('undo',m,s,'|citl| raw',round(g.raw.abs().median(),3),'undo',round(g.undo_only.abs().median(),3))
# heterogeneity: raw citl vs state prevalence
a=R[(R.model=='LR')&(R.strat=='none')&(R['var']=='raw')]
print('corr citl~logit prev', np.corrcoef(a.citl, np.log(a.prev/(1-a.prev)))[0,1].round(3), 'range citl',a.citl.min().round(3),a.citl.max().round(3))
