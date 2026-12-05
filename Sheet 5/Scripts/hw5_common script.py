"""Small reproducible statistical helpers (NumPy/SciPy; no proprietary tools)."""
from pathlib import Path
import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.stats import chi2
from scipy.signal import lfilter
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "hw5_outputs"
OUT.mkdir(exist_ok=True)

def acf(x, lag=24):
    x = np.asarray(x) - np.mean(x)
    return np.array([x[h:] @ x[:len(x)-h] / (x @ x) for h in range(lag+1)])

def pacf(x, lag=24):
    r = acf(x, lag)
    return np.r_[1., [solve_toeplitz(r[:h], r[1:h+1])[-1] for h in range(1, lag+1)]]

def ljung(x, lags=(6,12,24), df=0):
    n = len(x)
    r = acf(x, max(lags))
    return [(h, float(q := n*(n+2)*np.sum(r[1:h+1]**2/(n-np.arange(1,h+1)))),
             float(chi2.sf(q,h-df)) if h>df else np.nan) for h in lags]

def correlogram(ax, values, n, title, start=1):
    h = np.arange(start, len(values))
    ax.vlines(h, 0, values[start:], color="#205985", lw=1.6)
    ax.axhline(0, color="black", lw=.6)
    for b in [-1.96/np.sqrt(n), 1.96/np.sqrt(n)]:
        ax.axhline(b, color="#9b3030", ls="--", lw=.8)
    ax.set(title=title, xlabel="Lag")

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT/name, dpi=160, bbox_inches="tight")
    plt.close(fig)

def volatility_fit(y, m, garch=False, mean=True):
    # Work in standardized units for conditioning; convert estimates back.
    y=np.asarray(y); scale=np.std(y); x=y/scale
    backcast=np.mean((x-x.mean())**2)
    def variances(v):
        mu=v[0] if mean else 0.
        omega=v[int(mean)]; alpha=v[int(mean)+1:int(mean)+1+m]
        beta=v[-1] if garch else 0.
        e=x-mu
        # Pre-sample squared shocks and variance use the sample backcast.
        a2=np.r_[np.full(m,backcast),e**2]
        drive=omega+sum(alpha[j]*a2[m-j-1:len(x)+m-j-1] for j in range(m))
        h=lfilter([1.],[1.,-beta],drive,zi=[beta*backcast])[0] if garch else drive
        return e,h
    def nll(v):
        e,h=variances(v)
        return .5*np.sum(np.log(2*np.pi*h)+e**2/h)
    start=np.r_[x.mean() if mean else [], .15 if garch else .7,
                np.full(m,.15/m), .75 if garch else []]
    bounds=([(None,None)] if mean else [])+[(1e-8,None)]+[(0.,None)]*(m+int(garch))
    # Permit near-integrated estimates, rather than requiring strict stationarity.
    result=minimize(nll,start,method="L-BFGS-B",bounds=bounds,
                    options={"maxiter":2000,"ftol":1e-12,"gtol":1e-6})
    if not result.success: raise RuntimeError(result.message)
    e,h=variances(result.x)
    v=result.x.copy()
    if mean: v[0]*=scale
    v[int(mean)]*=scale**2
    return v,e*scale,h*scale**2,result

def diagnostics(z, name):
    fig,axs=plt.subplots(1,3,figsize=(11,3.1))
    for ax,x,label in zip(axs,[z,z**2,np.abs(z)],["z","z squared","|z|"]):
        correlogram(ax,acf(x),len(x),label)
        print(label,ljung(x))
    save(fig,name)
