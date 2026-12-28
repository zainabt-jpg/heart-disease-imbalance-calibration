import pandas as pd, numpy as np, pyreadstat, warnings, sys; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
lg=lambda p: np.log(p/(1-p)); ex=lambda z: 1/(1+np.exp(-z))
def irls(X,y,off,ridge=1e-6,it=50):
    b=np.zeros(X.shape[1])
    for _ in range(it):
        p=ex(X@b+off); W=p*(1-p)+1e-9
        H=X.T@(X*W[:,None])+ridge*np.eye(X.shape[1]); g=X.T@(y-p)-ridge*b
        st=np.linalg.solve(H,g); b+=st
        if np.abs(st).max()<1e-8: break
    p=ex(X@b+off); se=np.sqrt(1/np.sum(p*(1-p)))
    return b[0],se
def ll(y,p): p=np.clip(p,1e-6,1-1e-6); return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
cat=['SEXVAR','_AGEG5YR','BPHIGH6','TOLDHI3','DIABETE4','_SMOKER3','CHCKDNY2','CVDSTRK3','GENHLTH','_EDUCAG']
def brfss(path):
    cols=['_STATE','CVDCRHD4','CVDINFR4','_BMI5']+cat
    d,_=pyreadstat.read_xport(path,usecols=cols,encoding='latin1'); d=d[d._STATE<=56]
    c,m=d.CVDCRHD4,d.CVDINFR4
    d['y']=np.where((c==1)|(m==1),1,np.where((c==2)&(m==2),0,np.nan)); d=d[~d.y.isna()].copy(); d['y']=d.y.astype(int)
    d['BMI']=d._BMI5/100; return d
def prep(d):
    for c in cat: d[c]=d[c].fillna(99).astype(int).astype(str)
    return d
b23=prep(brfss('external_data/LLCP2023.XPT ')); b21=prep(brfss('external_data/LLCP2021.XPT '))
# NHANES
r=lambda f: pyreadstat.read_xport(f'external_data/nhanes/{f}.xpt')[0].set_index('SEQN')
nh=r('P_DEMO')[['RIDAGEYR','RIAGENDR','DMDEDUC2']].join([r('P_MCQ')[['MCQ160C','MCQ160D','MCQ160E','MCQ160F']],r('P_BPQ')[['BPQ020','BPQ080']],r('P_DIQ')[['DIQ010']],r('P_SMQ')[['SMQ020','SMQ040']],r('P_BMX')[['BMXBMI']],r('P_HUQ')[['HUQ010']],r('P_KIQ_U')[['KIQ022']]],how='left')
nh=nh[nh.RIDAGEYR>=18].copy()
cc,an,mi=nh.MCQ160C,nh.MCQ160D,nh.MCQ160E
nh['y']=np.where((cc==1)|(an==1)|(mi==1),1,np.where((cc==2)&(an==2)&(mi==2),0,np.nan)); nh=nh[~nh.y.isna()].copy(); nh['y']=nh.y.astype(int)
a=nh.RIDAGEYR; nh['_AGEG5YR']=np.where(a<25,1,np.minimum(13,((a-25)//5)+2))
nh['SEXVAR']=nh.RIAGENDR
nh['BPHIGH6']=nh.BPQ020.map({1:1,2:3}); nh['TOLDHI3']=nh.BPQ080.map({1:1,2:2})
nh['DIABETE4']=nh.DIQ010.map({1:1,2:3,3:4})
nh['_SMOKER3']=np.where(nh.SMQ020==2,4,nh.SMQ040.map({1:1,2:2,3:3}))
nh['CHCKDNY2']=nh.KIQ022.map({1:1,2:2}); nh['CVDSTRK3']=nh.MCQ160F.map({1:1,2:2})
nh['GENHLTH']=nh.HUQ010.where(nh.HUQ010<=5); nh['_EDUCAG']=nh.DMDEDUC2.map({1:1,2:1,3:2,4:3,5:4}); nh['BMI']=nh.BMXBMI
nh=prep(nh)
pre=ColumnTransformer([('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat),('n',Pipeline([('i',SimpleImputer(strategy='median',add_indicator=True)),('s',StandardScaler())]),['BMI'])])
X=pre.fit_transform(b23); m_=LogisticRegression(C=1.0,max_iter=3000).fit(X,b23.y.values)
#print('BRFSS23 n',len(b23),'BRFSS21 n',len(b21),'NHANES n',len(nh),'prev',nh.y.mean().round(3))
def evaluate(site,p,y,nlist,draws,rng,maxt):
    out=[]; N=len(y)
    for n in nlist:
        for dr in range(draws):
            idx=rng.permutation(N); L=idx[:n]; T=idx[n:][:maxt]; yl,yt=y[L],y[T]
            if yl.min()==yl.max() or yt.min()==yt.max(): a,se=0.0,np.inf
            else: a,se=irls(np.ones((n,1)),yl,lg(p[L]))
            zt=lg(p[T]); u1=ex(zt+a); apply=abs(a)>1.96*se
            out.append(dict(site=site,n=n,draw=dr,ll_U0=ll(yt,ex(zt)),ll_U1=ll(yt,u1),ll_R=ll(yt,u1 if apply else ex(zt)),applied=apply))
    return out

rng=np.random.default_rng(2026); rows=[]
def thr90(scores): return np.quantile(scores,0.10)
def run(site,p,y,th,draws):
    cases=np.where(y==1)[0]; ctrl=np.where(y==0)[0]
    s0=(p[y==1]>=th).mean(); c0=(p[y==0]<th).mean()
    rows.append(dict(site=site,k=0,draw=0,sens=s0,spec=c0,n_cases=len(cases)))
    for k in [10,20,50]:
        if len(cases)<k+10: continue
        for dr in range(draws):
            # local sample: random patients until k cases (keeps site case-mix)
            perm=rng.permutation(len(y)); cum=np.cumsum(y[perm]==1); m=np.searchsorted(cum,k)+1
            L=perm[:m]; T=perm[m:]
            t1=thr90(p[L][y[L]==1]); yt=y[T]; pt=p[T]
            rows.append(dict(site=site,k=k,draw=dr,sens=(pt[yt==1]>=t1).mean(),spec=(pt[yt==0]<t1).mean() if (yt==0).any() else np.nan,n_cases=len(cases)))
# BRFSS / NHANES
ptr=m_.predict_proba(X)[:,1]; th=thr90(ptr[b23.y.values==1])
run('NHANES',m_.predict_proba(pre.transform(nh))[:,1],nh.y.values,th,200)
p21=m_.predict_proba(pre.transform(b21))[:,1]
for st in sorted(b21._STATE.unique()):
    i=(b21._STATE==st).values; run(int(st),p21[i],b21.y.values[i],th,50)
# UCI LOCO
cols=['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal','num']
U=[]
for c in ['cleveland','hungarian','switzerland','va']:
    x=pd.read_csv(f'data/{c}.data',header=None,names=cols,na_values='?'); x['centre']=c; U.append(x)
U=pd.concat(U); U['y']=(U.num>0).astype(int)
for v in ['chol','trestbps']: U.loc[U[v]==0,v]=np.nan
cc=['sex','cp','fbs','restecg','exang','slope','thal']; nn=['age','trestbps','chol','thalach','oldpeak','ca']
for v in cc: U[v]=U[v].fillna(-1).astype(int).astype(str)
pu=ColumnTransformer([('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cc),('n',Pipeline([('i',SimpleImputer(strategy='median',add_indicator=True)),('s',StandardScaler())]),nn)])
for c in ['cleveland','hungarian','switzerland','va']:
    tr=U[U.centre!=c]; te=U[U.centre==c]
    pp=Pipeline([('p',pu),('m',LogisticRegression(C=1.0,max_iter=3000))]).fit(tr,tr.y)
    th=thr90(pp.predict_proba(tr)[:,1][tr.y.values==1])
    run('UCI_'+c,pp.predict_proba(te)[:,1],te.y.values,th,200)
pd.DataFrame(rows).to_csv('out/threshold_transport_results.csv',index=False)
print('done')
