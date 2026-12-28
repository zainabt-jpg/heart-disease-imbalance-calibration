import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import lightgbm as lgb
rng=np.random.default_rng(2026)
df=pd.read_pickle('external_data/sub.pkl')
df=df[df._STATE<=56]
chd=df.CVDCRHD4; mi=df.CVDINFR4
y=np.where((chd==1)|(mi==1),1,np.where(chd.isin([2])&mi.isin([2]),0,np.nan))
df['y']=y; df=df[~np.isnan(df.y)].copy(); df['y']=df.y.astype(int)
cat=['SEXVAR','_AGEG5YR','BPHIGH6','TOLDHI3','DIABETE4','_SMOKER3','_TOTINDA','CHCKDNY2','CVDSTRK3','GENHLTH','_INCOMG1','_EDUCAG','ADDEPEV3','_RFDRHV8']
for c in cat: df[c]=df[c].fillna(99).astype(int).astype(str)
df['BMI']=df._BMI5/100; df['BMI_miss']=df.BMI.isna().astype(int)
num=['BMI','BMI_miss']
print('n',len(df),'prev',df.y.mean().round(4),'states',df._STATE.nunique())
sp=df.groupby('_STATE').y.agg(['mean','size']); print('state prev range',sp['mean'].min().round(3),sp['mean'].max().round(3))
states=np.array(sorted(df._STATE.unique())); rng.shuffle(states); groups=np.array_split(states,5)
pre=ColumnTransformer([('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat),('n',Pipeline([('i',__import__('sklearn.impute',fromlist=['SimpleImputer']).SimpleImputer(strategy='median')),('s',StandardScaler())]),num)])
lg=lambda p: np.log(p/(1-p))
ex=lambda z: 1/(1+np.exp(-z))
def em_prior(p,pi_tr,it=100):
    pi=pi_tr
    for _ in range(it):
        q=ex(lg(np.clip(p,1e-6,1-1e-6))+lg(pi)-lg(pi_tr)); new=q.mean()
        if abs(new-pi)<1e-6: break
        pi=new
    return pi
def citl(y,p):
    # calibration intercept with logit(p) offset
    from statsmodels.api import GLM, families
    z=lg(np.clip(p,1e-6,1-1e-6))
    m=GLM(y,np.ones((len(y),1)),family=families.Binomial(),offset=z).fit(); return m.params[0]
def slope(y,p):
    from statsmodels.api import GLM, families, add_constant
    z=lg(np.clip(p,1e-6,1-1e-6)); return GLM(y,add_constant(z,has_constant='add'),family=families.Binomial()).fit().params[1]
rows=[]
for gi,g in enumerate(groups):
    tr=df[~df._STATE.isin(g)]; te=df[df._STATE.isin(g)]
    Xtr=pre.fit_transform(tr); pi_tr=tr.y.mean()
    sub=rng.choice(len(tr),100000,replace=False); Xs=Xtr[sub]; ys=tr.y.values[sub]
    Xte=pre.transform(te)
    fits={}
    for model in ['LR','LGBM']:
        for strat in ['none','weights','under','smote']:
            X,yy=(Xtr,tr.y.values) if model=='LR' else (Xs,ys)
            if strat=='smote': X,yy=SMOTE(random_state=0).fit_resample(Xs,ys)
            if strat=='under': X,yy=RandomUnderSampler(random_state=0).fit_resample(X,yy)
            cw='balanced' if strat=='weights' else None
            m=LogisticRegression(C=1.0,max_iter=2000,class_weight=cw) if model=='LR' else lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=15,class_weight=cw,verbose=-1)
            m.fit(X,yy); fits[(model,strat)]=(m.predict_proba(Xte)[:,1], yy.mean())
    for st in g:
        idx=(te._STATE==st).values; yt=te.y.values[idx]; pit=yt.mean()
        for (model,strat),(p,pfit) in fits.items():
            pp=np.clip(p[idx],1e-6,1-1e-6)
            variants={'raw':pp,
                      'B1_oracle':ex(lg(pp)+lg(pit)-lg(pfit)),
                      'B2_EM':ex(lg(pp)+lg(em_prior(pp,pfit))-lg(pfit)),
                      'undo_only':ex(lg(pp)+lg(pi_tr)-lg(pfit))}
            for v,q in variants.items():
                if strat=='none' and v=='undo_only': continue
                rows.append(dict(group=gi,state=st,n=idx.sum(),prev=pit,model=model,strat=strat,var=v,auc=roc_auc_score(yt,q),ll=log_loss(yt,q),brier=brier_score_loss(yt,q),citl=citl(yt,q),slope=slope(yt,q)))
    print('group',gi,'done',flush=True)
R=pd.DataFrame(rows); R.to_csv('external_data/results.csv',index=False)
