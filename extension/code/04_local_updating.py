import pandas as pd, numpy as np, warnings, sys; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
lg=lambda p: np.log(p/(1-p)); ex=lambda z: 1/(1+np.exp(-z))
def irls(X,y,off,ridge=1e-4,it=50):
    b=np.zeros(X.shape[1])
    for _ in range(it):
        p=ex(X@b+off); W=p*(1-p)+1e-9
        H=X.T@(X*W[:,None])+ridge*np.eye(X.shape[1]); g=X.T@(y-p)-ridge*b
        step=np.linalg.solve(H,g); b+=step
        if np.abs(step).max()<1e-7: break
    return b
def citl(y,p):
    z=lg(p); return irls(np.ones((len(y),1)),y,z)[0]
def ll(y,p): return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
MAXT=10**9
def run_site(name,ptest_full,yfull,Xfull,pi_tr,nlist,draws,rng):
    out=[]
    N=len(yfull)
    for n in nlist:
        if N-n<40: continue
        for d in range(draws):
            idx=rng.permutation(N); L=idx[:n]; T=idx[n:][:MAXT]
            yl=yfull[L]; yt=yfull[T]
            if yt.min()==yt.max(): continue
            zl=lg(ptest_full[L]); zt=lg(ptest_full[T])
            res={}
            res['U0']=ex(zt)
            if yl.min()==yl.max():
                res['U1']=res['U2']=res['U4']=res['U0']; res['U3']=np.full(len(T),np.clip(yl.mean(),0.01,0.99))
            else:
                a=irls(np.ones((n,1)),yl,zl)[0]; res['U1']=ex(zt+a)
                b=irls(np.column_stack([np.ones(n),zl]),yl,np.zeros(n)); res['U2']=ex(b[0]+b[1]*zt)
                pil=np.clip(yl.mean(),0.01,0.99); res['U4']=ex(zt+lg(pil)-lg(pi_tr))
                m=LogisticRegression(C=1.0,max_iter=500).fit(Xfull[L],yl); res['U3']=m.predict_proba(Xfull[T])[:,1]
            for k,p in res.items():
                p=np.clip(p,1e-6,1-1e-6)
                out.append(dict(site=name,n=n,draw=d,method=k,ll=ll(yt,p),citl=citl(yt,p),auc=roc_auc_score(yt,p)))
    return out
rng=np.random.default_rng(2026)
which=sys.argv[1]
rows=[]
if which=='uci':
    cols=['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal','num']
    dfs=[]
    for c in ['cleveland','hungarian','switzerland','va']:
        d=pd.read_csv(f'data/{c}.data',header=None,names=cols,na_values='?'); d['centre']=c; dfs.append(d)
    df=pd.concat(dfs,ignore_index=True); df['y']=(df.num>0).astype(int)
    for v in ['chol','trestbps']: df.loc[df[v]==0,v]=np.nan
    num=['age','trestbps','chol','thalach','oldpeak','ca']; binv=['sex','fbs','exang']; cat=['cp','restecg','slope','thal']
    for c in cat: df[c]=df[c].fillna(-1).astype(int).astype(str)
    pre=ColumnTransformer([('n',Pipeline([('i',SimpleImputer(strategy='median',add_indicator=True)),('s',StandardScaler())]),num),('b',SimpleImputer(strategy='most_frequent'),binv),('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)])
    for tgt in df.centre.unique():
        tr=df[df.centre!=tgt]; te=df[df.centre==tgt]
        Xtr=pre.fit_transform(tr); Xte=pre.transform(te); pi_tr=tr.y.mean()
        for mname in ['LR','LGBM']:
            m=LogisticRegression(C=1.0,max_iter=2000) if mname=='LR' else lgb.LGBMClassifier(n_estimators=200,learning_rate=0.05,num_leaves=7,verbose=-1)
            m.fit(Xtr,tr.y.values); p=np.clip(m.predict_proba(Xte)[:,1],1e-6,1-1e-6)
            for r in run_site(tgt,p,te.y.values,Xte,pi_tr,[25,50,100],200,rng): r['model']=mname; rows.append(r)
        print(tgt,'done',flush=True)
else:
    exec(open('extension/code/brfss_prep.py').read())
    MAXT=3000
    gi=int(sys.argv[2]); g=groups[gi]; rng=np.random.default_rng(2026+gi)
    if True:
        tr=df[~df._STATE.isin(g)]; te=df[df._STATE.isin(g)]
        Xtr=pre.fit_transform(tr); Xte=pre.transform(te); pi_tr=tr.y.mean()
        sub=rng.choice(len(tr),100000,replace=False)
        ms={'LR':LogisticRegression(C=1.0,max_iter=2000).fit(Xtr,tr.y.values),'LGBM':lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=15,verbose=-1).fit(Xtr[sub],tr.y.values[sub])}
        P={k:np.clip(m.predict_proba(Xte)[:,1],1e-6,1-1e-6) for k,m in ms.items()}
        for st in g:
            idx=(te._STATE==st).values
            for k,p in P.items():
                for r in run_site(int(st),p[idx],te.y.values[idx],Xte[idx],pi_tr,[50,100,200,500],50,rng): r['model']=k; rows.append(r)
        print('group',gi,'done',flush=True)
pd.DataFrame(rows).to_csv(f'out/upd_{which}'+(f'_{sys.argv[2]}' if which!='uci' else '')+'.csv',index=False)
