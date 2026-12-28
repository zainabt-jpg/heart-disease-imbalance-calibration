import numpy as np
from sklearn.impute import SimpleImputer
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
states=np.array(sorted(df._STATE.unique())); np.random.default_rng(2026).shuffle(states); groups=np.array_split(states,5)
pre=ColumnTransformer([('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat),('n',Pipeline([('i',SimpleImputer(strategy='median')),('s',StandardScaler())]),num)])
