"""Problem 2: seeded GARCH simulation and conditional Gaussian MLE."""
import numpy as np
from scipy.stats import jarque_bera
from hw5_common import *
rng=np.random.default_rng(2026)
n=300
# No finite unconditional variance at alpha+beta=1; initialize explicitly.
h=np.empty(n); a=np.empty(n); h[0]=10.
a[0]=np.sqrt(h[0])*rng.standard_normal()
for t in range(1,n):
    h[t]=5+.5*a[t-1]**2+.5*h[t-1]
    a[t]=np.sqrt(h[t])*rng.standard_normal()
fig,axs=plt.subplots(2,1,figsize=(10,5))
axs[0].plot(a,lw=.8); axs[0].set(title="Simulated GARCH(1,1)")
correlogram(axs[1],acf(a),n,"ACF of simulated innovations")
save(fig,"p2_simulation.png")
fig,axs=plt.subplots(3,1,figsize=(10,7))
axs[0].plot(a**2,lw=.8); axs[0].set(title="Squared innovations")
correlogram(axs[1],acf(a**2),n,"ACF")
correlogram(axs[2],pacf(a**2),n,"PACF")
save(fig,"p2_squared.png")
print("mean",a.mean(),"std",a.std(),"max abs",abs(a).max())
print("raw LB",ljung(a),"square LB",ljung(a**2))
print("square acf",acf(a**2)[:8],"square pacf",pacf(a**2)[:8])
v,e,h,fit=volatility_fit(a-a.mean(),1,garch=True,mean=False)
print("omega alpha beta",v,"persistence",sum(v[1:]),"converged",fit.success)
z=e/np.sqrt(h)
print("standardized mean variance",z.mean(),z.var(),"JB",jarque_bera(z))
diagnostics(z,"p2_diagnostics.png")
