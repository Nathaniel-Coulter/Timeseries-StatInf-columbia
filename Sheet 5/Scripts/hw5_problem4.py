"""Problem 4: vector autoregression and sparse vector moving average."""
import pandas as pd
from scipy.signal import lfilter
from scipy.optimize import minimize
from hw5_common import *
d=pd.read_csv(ROOT/"treasury_rates_monthly_1953-2009.txt",sep=r"\s+")
dates=pd.to_datetime(d[["year","month","day"]])
rates=d[["rate1y","rate10y"]].to_numpy()
c=np.diff(rates,axis=0)
n=len(c)
def cross(x,lag=24):
    z=x-x.mean(0); norms=np.sqrt(np.sum(z*z,axis=0))
    return np.array([z[h:].T@z[:len(z)-h]/np.outer(norms,norms)
                     for h in range(lag+1)])
def plot_cross(x,name):
    r=cross(x)
    fig,axs=plt.subplots(2,2,figsize=(9,6))
    for i in range(2):
        for j in range(2):
            correlogram(axs[i,j],r[:,i,j],len(x),f"rho({i+1},{j+1})",0)
    save(fig,name)
    return r
def check(e):
    print("LB", [ljung(e[:,i],(12,24)) for i in range(2)])
    r=cross(e); b=1.96/np.sqrt(len(e))
    print("residual significant positive lags",[(i+1,j+1,np.where(abs(r[1:,i,j])>b)[0]+1) for i in range(2) for j in range(2)])
def criteria(e,k):
    N=len(e); s=e.T@e/N
    dev=N*(2*(1+np.log(2*np.pi))+np.linalg.slogdet(s)[1])
    return np.array([dev+2*k,dev+np.log(N)*k,dev+2*k+2*k*(k+1)/(N-k-1)])
fig,axs=plt.subplots(2,1,figsize=(10,6),sharex=True)
for i,l in enumerate(["1-year","10-year"]):
    axs[0].plot(dates,rates[:,i],label=l,lw=.9)
    axs[1].plot(dates.iloc[1:],c[:,i],label=l,lw=.8)
for ax,title in zip(axs,["Treasury rates (%)","Monthly changes (percentage points)"]):
    ax.set_title(title); ax.legend()
save(fig,"p4_series.png")
r=plot_cross(c,"p4_correlations.png")
b=1.96/np.sqrt(n)
print("n bound",n,b)
for i in range(2):
    for j in range(2):
        print("rho",i+1,j+1,[(h,round(r[h,i,j],5)) for h in range(25) if abs(r[h,i,j])>b])
def fit_var(p,start,mask=None):
    Y=c[start:]
    X=np.column_stack([c[start-j:n-j] for j in range(1,p+1)]) if p else np.empty((len(Y),0))
    B=np.zeros((2*p,2)); T=B.copy(); E=Y.copy()
    for i in range(2):
        keep=np.ones(2*p,dtype=bool) if mask is None else mask[:,i]
        xx=X[:,keep]
        if xx.shape[1]:
            coef=np.linalg.lstsq(xx,Y[:,i],rcond=None)[0]
            B[keep,i]=coef; E[:,i]-=xx@coef
            se=np.sqrt(np.diag(np.linalg.inv(xx.T@xx))*np.sum(E[:,i]**2)/(len(Y)-len(coef)))
            T[keep,i]=coef/se
    return B,T,E
print("VAR IC (common start 24)")
for p in range(25):
    _,_,e=fit_var(p,24)
    print(p,np.round(criteria(e,4*p+3),3))
print("VAR diagnostics for candidates")
for p in [1,2,3,4,5,6,7,8,9,10,11,12,15,20,21,24]:
    B,T,e=fit_var(p,p)
    print(p,[(round(j[2],4)) for i in range(2) for j in ljung(e[:,i],(12,24))])
def restricted_var(p,start,mask):
    # Iterated GLS (SUR) accounts for contemporaneous covariance after restrictions.
    B,T,E=fit_var(p,start,mask)
    Y=c[start:]
    X=np.column_stack([c[start-j:n-j] for j in range(1,p+1)])
    Xs=[X[:,mask[:,i]] for i in range(2)]
    sizes=[a.shape[1] for a in Xs]
    for _ in range(100):
        P=np.linalg.inv(E.T@E/len(E))
        H=np.block([[P[i,j]*(Xs[i].T@Xs[j]) for j in range(2)] for i in range(2)])
        g=np.concatenate([sum(P[i,j]*(Xs[i].T@Y[:,j]) for j in range(2)) for i in range(2)])
        v=np.linalg.solve(H,g)
        new=Y-np.column_stack([Xs[0]@v[:sizes[0]],Xs[1]@v[sizes[0]:]])
        if np.max(abs(new-E))<1e-10:
            E=new; break
        E=new
    se=np.sqrt(np.diag(np.linalg.inv(H)))
    B=np.zeros((2*p,2)); T=B.copy()
    for i,(a,b) in enumerate([(0,sizes[0]),(sizes[0],sum(sizes))]):
        B[mask[:,i],i]=v[a:b]; T[mask[:,i],i]=v[a:b]/se[a:b]
    return B,T,E
for p0 in [12,19,22]:
    _,t0,_=fit_var(p0,24)
    mask=abs(t0)>=1.96
    B,T,E=restricted_var(p0,24,mask)
    print("restricted common",p0,"k",mask.sum(),criteria(E,mask.sum()+3))
    check(E)
p=22
_,t0,_=fit_var(p,p)
mask=abs(t0)>=1.96
B,T,E=restricted_var(p,p,mask)
print("selected VAR",p,"parameters",mask.sum())
for j in range(p):
    if mask[2*j:2*j+2].any():
        print("lag",j+1,"B",B[2*j:2*j+2].T.tolist(),"initial t",t0[2*j:2*j+2].T.tolist(),"refit t",T[2*j:2*j+2].T.tolist())
S=E.T@E/len(E)
print("VAR sigma",S,"correlation",S[0,1]/np.sqrt(S[0,0]*S[1,1]))
comp=np.vstack([B.T,np.eye(2*(p-1),2*p)])
print("VAR companion radius",max(abs(np.linalg.eigvals(comp))))
check(E); plot_cross(E,"p4_VAR_residuals.png")
# For VMA use selected positive lags at which at least one cross-correlation
# is significant. At each lag estimate an unrestricted 2 by 2 matrix.
lags=np.where(np.any(abs(r[1:])>b,axis=(1,2)))[0]+1
q=max(lags)
print("MA lags",lags)
def ma_resid(v):
    a=np.zeros((q+1,2,2)); a[0]=np.eye(2)
    a[lags]=v.reshape(-1,2,2)
    # Invert the 2x2 lag-polynomial matrix by adjugate/determinant.
    # Zero pre-sample innovations, conditional likelihood.
    den=np.convolve(a[:,0,0],a[:,1,1])-np.convolve(a[:,0,1],a[:,1,0])
    with np.errstate(over="ignore",invalid="ignore"):
        w=np.column_stack([lfilter(a[:,1,1],den,c[:,0])-lfilter(a[:,0,1],den,c[:,1]),
                          lfilter(a[:,0,0],den,c[:,1])-lfilter(a[:,1,0],den,c[:,0])])
    return w,a
def ma_loss(v):
    w,_=ma_resid(v)
    if not np.isfinite(w).all() or np.max(abs(w))>1e5: return 1e9+np.sum(v*v)
    e=w[24:]
    s=e.T@e/len(e)
    sgn,ld=np.linalg.slogdet(s)
    return len(e)*ld if sgn>0 else 1e9
start=np.zeros(4*len(lags))
res=minimize(ma_loss,start,method="L-BFGS-B",bounds=[(-1.5,1.5)]*len(start),
             options={"maxiter":2000,"ftol":1e-12,"gtol":1e-5,"maxls":40})
print("MA convergence",res.success,res.message,"objective",res.fun)
w,a=ma_resid(res.x)
comp=np.vstack([-np.concatenate(a[1:],axis=1),np.eye(2*(q-1),2*q)])
print("MA inverse companion radius",max(abs(np.linalg.eigvals(comp))))
for j in lags: print("MA lag",j,a[j].tolist())
em=w[24:]; sm=em.T@em/len(em)
print("MA sigma",sm,"correlation",sm[0,1]/np.sqrt(sm[0,0]*sm[1,1]))
print("MA common IC",criteria(em,len(start)+3))
_,_,ev=restricted_var(p,24,mask)
print("selected VAR common IC",criteria(ev,mask.sum()+3))
check(em); plot_cross(em,"p4_VMA_residuals.png")
