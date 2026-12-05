"""Problem 5: monthly log returns, ARCH(2) MLE and genuine forecasts."""
import pandas as pd
from hw5_common import *
d=pd.read_csv(ROOT/"3M_stock_returns_monthly_1946-2008.txt",sep=r"\s+")
r=np.log1p(d.simple_return.to_numpy())
a=r-r.mean()
print("n mean",len(r),r.mean(),"LB squared",ljung(a*a,(6,12)))
p=pacf(a*a)
print("PACF",[(i,float(v)) for i,v in enumerate(p) if i and abs(v)>1.96/np.sqrt(len(r))])
fig,ax=plt.subplots(figsize=(9,3))
correlogram(ax,p,len(r),"PACF of squared centered 3M log returns")
save(fig,"p5_pacf.png")
v,e,h,fit=volatility_fit(r,2)
print("full mu omega alpha1 alpha2",v,"converged",fit.success)
diagnostics(e/np.sqrt(h),"p5_diagnostics.png")
v,e,h,fit=volatility_fit(r[:750],2)
print("train mu omega alpha1 alpha2",v,"converged",fit.success,"last squared",e[-2:]**2)
# Replace every unobserved future squared shock by its predicted conditional variance.
history=list(e**2); forecasts=[]
for j in range(5):
    f=v[1]+v[2]*history[-1]+v[3]*history[-2]
    forecasts.append(f); history.append(f)
print("forecasts",forecasts)
