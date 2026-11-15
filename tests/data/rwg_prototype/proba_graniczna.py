import numpy as np
from scipy.linalg import cho_factor,cho_solve
from time import perf_counter

def run(seed,p,enriched):
    rng=np.random.default_rng(seed)
    n=18432
    x=rng.standard_normal((n,p))
    z=rng.standard_normal((n,2)); noise=rng.standard_normal((n,7))
    a,b,c=np.split(np.arange(n),3)
    med=np.median(x[a],axis=0)
    sx=np.where(x>med,1.,-1.)
    # Intentional limited conditional-mean fit: main effects, no pairs.
    D=np.column_stack([np.ones(n),sx,np.tanh(x),np.tanh(x*x-1)])
    T=D[b]; g=T.T@T; g.flat[::len(g)+1]+=0.001*len(b)
    fac=cho_factor(g)
    def project(v):
        return D[c]@cho_solve(fac,T.T@v[b])
    def target(u):
        return np.column_stack([np.full(n,.2),.4+.28*u,.4-.28*u])
    s=np.sign(z[:,0]); u=.40*sx[:,0]+.25*np.tanh(x[:,1]**2-1)+.35*s
    q=target(u)
    inter=s*sx[:,0]
    reverse=inter.copy(); reverse[c]*=-1
    cases=[('copy', x[:,:1], q),('square',x[:,1:2]**2,q),('noise',noise[:,:1],q),('new',z[:,:1],q),('new+7noise',np.column_stack([z[:,0],noise]),q),('interaction',z[:,:1],target(inter)),('reverse',z[:,:1],target(reverse)),('pure_pair',z,target(np.sign(z[:,0]*z[:,1]))),('flat_signal',z[:,:1],np.column_stack([.4+.25*s,.3-.125*s,.3-.125*s])),('hidden_cube',(sx[:,1]*sx[:,2]*sx[:,3])[:,None],target(sx[:,1]*sx[:,2]*sx[:,3])),('hidden_copy',(sx[:,1]*sx[:,2])[:,None],target(sx[:,1]*sx[:,2]))]
    # Candidate rule chosen with block A only. Null and signal ranks use no validation targets.
    ans={}; D0=D; cache={}
    # For the selected binary rule, compare the joint BASE projection to flexible
    # single-column conditional mean estimates on a later subsection of block B.
    # Fit bins only on the earlier portion, choose on the later portion.
    bfit,bcheck=np.split(b,2)
    bins=np.column_stack([np.searchsorted(np.quantile(xx[bfit],np.arange(1,64)/64),xx) for xx in x.T])
    codes=bins+64*np.arange(p)
    bf=codes[bfit].ravel(); counts=np.bincount(bf,minlength=64*p)

    for name,Z,Q in cases:
        start=perf_counter()
        th=np.median(Z[a],axis=0); hi=np.max(Z[a],axis=0); lo=np.min(Z[a],axis=0); th=np.where((th==hi)&(hi>lo),(hi+lo)/2,th)
        sign=np.where(Z>th,1.,-1.)
        if id(Q) not in cache:
            D=D0
            if enriched:
                # Choose BASE-BASE interactions on discovery block only; target-driven but no case names.
                qa=Q[a]-Q[a].mean(0); tri=np.triu_indices(p,1)
                strength=sum((((sx[a]*qc[:,None]).T@sx[a]/len(a))[tri])**2 for qc in qa.T)
                top=np.argsort(strength)[-min(16,len(strength)):]
                D=np.column_stack([D0,sx[:,tri[0][top]]*sx[:,tri[1][top]]])
            def fact(Ds):
                g=Ds.T@Ds;g.flat[::len(g)+1]+=.001*len(Ds)
                return cho_factor(g)
            Da=D[a]; T=D[b]; fac=fact(T)
            res=Q[a]-Da@cho_solve(fact(Da),Da.T@Q[a])
            cache[id(Q)]=(res,project(Q),D,T,fac)
        res,M,D,T,fac=cache[id(Q)]
        W=sign[a]; ii,jj=np.triu_indices(W.shape[1],1)
        vv=[]; pi=Q[a].mean(0)
        for rc in res.T:
            J=(W*rc[:,None]).T@sx[a]/len(a)
            u=W.T@rc/len(a)
            pair=((W*rc[:,None]).T@W/len(a))[ii,jj]
            vv.append(np.r_[u,J.ravel(),pair])
        v=np.array(vv).T; ix=np.argmax((v*v/(pi+.0001)).sum(1))
        def rule(V,rows):
            W=np.where(V>th,1.,-1.)
            if ix<len(u):return W[:,ix]
            if ix<len(u)+J.size:
                i,j=np.unravel_index(ix-len(u),J.shape); return W[:,i]*sx[rows,j]
            k=ix-len(u)-J.size;return W[:,ii[k]]*W[:,jj[k]]
        r=rule(Z,np.arange(n)); amp=np.clip(v[ix]/(pi+.0001),-.8,.8)
        H=project(r)
        # Common intercept/ridge solution for the candidate rule, same design
        # as for target masses. Early-B model used to compare on late B only.
        Dc=D[bfit]; cf=cho_factor(Dc.T@Dc+.001*len(Dc)*np.eye(Dc.shape[1]))
        Tbc=D[bcheck]@cho_solve(cf,D[bfit].T@r[bfit])
        av=(np.bincount(bf,weights=np.repeat(r[bfit],p),minlength=64*p)+2*r[bfit].mean())/(counts+2)
        losses=((av[codes[bcheck]]-r[bcheck,None])**2).mean(0)
        i=np.argmin(losses); lossr=np.mean((Tbc-r[bcheck])**2)
        if losses[i]<lossr: H=av[codes[c,i]]
        # Temper the frozen witness for features already predictable from BASE.
        amp*=min(1.,min(lossr,losses[i])/max(np.var(r[bcheck]),1e-12))
        def gain(rr,hh):
            t=amp*rr[:,None]; h=amp*hh[:,None]
            return np.mean((Q[c]*np.log1p(t)-M*t-(Q[c]-M)*h).sum(1))
        raw=gain(r[c],H)
        shifts=[len(c)//5,len(c)//2,4*len(c)//5]
        # frozen projection as in the project; shifted diagnostics are not conditional bounds.
        extra=[gain(rule(np.roll(Z[c],shift,axis=0),c),H) for shift in shifts]
        ans[name]=(raw,raw-max(0,*extra),perf_counter()-start)
    return ans
for enriched in (True,):
 for p in (150,):
  arr=[run(seed,p,enriched) for seed in (137,138,139)]
  for k in arr[0]:
    print(enriched,p,k,np.round(np.median([a[k] for a in arr],axis=0),6),flush=True)
