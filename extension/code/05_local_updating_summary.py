import pandas as pd, numpy as np, sys
R=pd.read_csv(sys.argv[1])
med=R.groupby(['model','site','n','method']).agg(ll=('ll','median'),citl=('citl',lambda x: np.median(np.abs(x))),auc=('auc','median')).reset_index()
for (m,n),g in med.groupby(['model','n']):
    p=g.pivot(index='site',columns='method',values='ll'); c=g.pivot(index='site',columns='method',values='citl'); a=g.pivot(index='site',columns='method',values='auc')
    s=[]
    for k in ['U1','U2','U4','U3']:
        okll=((p[k]<p.U0)&(p[k]<p.U3)).mean() if k!='U3' else (p[k]<p.U0).mean()
        okc=(c[k]<c.U0).mean()
        s.append(f"{k}: ll-win {okll*100:.0f}% citl-win {okc*100:.0f}% |citl| {c[k].median():.3f} auc {a[k].median():.3f}")
    print(m,'n=',n,'| U0 |citl|',round(c.U0.median(),3),'auc',round(a.U0.median(),3)); [print('   ',x) for x in s]
