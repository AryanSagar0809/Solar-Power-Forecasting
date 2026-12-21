import sys
import pandas as pd
import numpy as np
from project_paths import RAW_CAPACITY, RAW_SOLAR
pd.set_option("display.width",200); pd.set_option("display.max_columns",50)
def section(t): print("\n"+"="*20,t,"="*20)
df=pd.read_csv(RAW_SOLAR)
section("HEAD / TAIL"); print(df.head()); print(df.tail())
section("SHAPE / DTYPES"); print(df.shape); print(df.dtypes)
date_col=None
for c in df.columns:
    p=pd.to_datetime(df[c],errors="coerce")
    if p.notna().mean()>0.9 and not pd.api.types.is_numeric_dtype(df[c]):
        date_col,df[c]=c,p;break
if date_col is None: print("no date col"); sys.exit()
section("DATES"); print(df[date_col].min(),df[date_col].max(),df[date_col].is_monotonic_increasing)
print("dup dates:",df[date_col].duplicated().sum(),"dup rows:",df.duplicated().sum())
full=pd.date_range(df[date_col].min(),df[date_col].max(),freq="D")
md=full.difference(df[date_col]); print("expected",len(full),"actual",len(df),"missing days",len(md)); print(list(md[:15].date))
section("MISSING"); print(df.isna().sum())
num=df.select_dtypes(include=np.number)
section("DESCRIBE"); print(num.describe())
section("OUTLIERS/ZEROS")
for c in num.columns:
    q1,q3=num[c].quantile([.25,.75]);i=q3-q1
    print(c,((num[c]<q1-1.5*i)|(num[c]>q3+1.5*i)).sum(),"zeros",(num[c]==0).sum(),"neg",(num[c]<0).sum())
section("YEARLY")
first="Total" if "Total" in num.columns else num.columns[0]
print(df.groupby(df[date_col].dt.year)[first].agg(["count","mean","max"]))
section("CAP"); c=pd.read_csv(RAW_CAPACITY); print(c.shape); print(c.head())
