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
X=pre.fit_transform(b23); m=LogisticRegression(C=1.0,max_iter=3000).fit(X,b23.y.values)
print('BRFSS23 n',len(b23),'BRFSS21 n',len(b21),'NHANES n',len(nh),'prev',nh.y.mean().round(3))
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
pn=np.clip(m.predict_proba(pre.transform(nh))[:,1],1e-6,1-1e-6); yn=nh.y.values
a_all,_=irls(np.ones((len(yn),1)),yn,lg(pn)); print('NHANES full-sample CITL',round(a_all,3),'AUC',round(__import__('sklearn.metrics',fromlist=['roc_auc_score']).roc_auc_score(yn,pn),3))
rows+=evaluate('NHANES',pn,yn,[25,50,100,200],200,rng,10**9)
p21=np.clip(m.predict_proba(pre.transform(b21))[:,1],1e-6,1-1e-6)
cit=[]
for st in sorted(b21._STATE.unique()):
    i=(b21._STATE==st).values; cit.append(irls(np.ones((i.sum(),1)),b21.y.values[i],lg(p21[i]))[0])
    rows+=evaluate(int(st),p21[i],b21.y.values[i],[25,50,100,200],50,rng,3000)
print('BRFSS21 state |CITL| median',round(np.median(np.abs(cit)),3),'max',round(np.max(np.abs(cit)),3))
pd.DataFrame(rows).to_csv('out/check_then_update_results.csv',index=False)
