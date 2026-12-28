import pyreadstat, pandas as pd
cols=['_STATE','SEXVAR','_AGEG5YR','_BMI5','CVDCRHD4','CVDINFR4','CVDSTRK3','BPHIGH6','TOLDHI3','DIABETE4','_SMOKER3','_TOTINDA','CHCKDNY2','GENHLTH','_LLCPWT','_INCOMG1','_EDUCAG','ADDEPEV3','_RFDRHV8','EXERANY2']
df,meta=pyreadstat.read_xport('external_data/LLCP2023.XPT ',usecols=None,metadataonly=True,encoding='latin1')
have=[c for c in cols if c in meta.column_names]; print('missing',set(cols)-set(have))
df,meta=pyreadstat.read_xport('external_data/LLCP2023.XPT ',usecols=have,encoding='latin1')
df.to_pickle('external_data/sub.pkl'); print(df.shape); print(df.describe().T[['count','min','max']])
