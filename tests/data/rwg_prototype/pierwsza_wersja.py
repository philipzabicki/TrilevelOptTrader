import numpy as np
from scipy.linalg import cho_factor,cho_solve
from time import perf_counter

def run(seed,p,enriched):
    from feature_info_control import latent,x_matrix,z_matrix,target_q
    lat=latent(seed,regime,36864,150); edges=np.arange(0,36865,6144)
    a=np.arange(0,9216,2); b=np.arange(9216,18432,2); c=np.arange(18432,24576,3)
    x,_=x_matrix(lat,p,'base'); n=len(x)
    med=np.median(x[a],axis=0);sx=np.where(x>med,1.,-1.)
    D=np.column_stack([np.ones(n),sx,np.tanh(x),np.tanh(x*x-1)])
    def project(v):return D[c]@cho_solve(fac,T.T@v[b])
    sets=['noise','copy','func_x','redundant_joint','signal','weak_1','weak_4','width_noise','pair','pair_single','xor','t_const','t_flip']
    labels={k:('pair' if k.startswith('pair') else 'xor' if k=='xor' else 'tconst' if k=='t_const' else 'tflip' if k=='t_flip' else 'base') for k in sets}
    qs={v:target_q(lat,v,edges) for v in set(labels.values())}
    cases=[(k,z_matrix(k,lat),qs[labels[k]]) for k in sets]
    # Candidate rule chosen with block A only. Null and signal ranks use no validation targets.
    ans={}; D0=D; cache={}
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
        def gain(rr,hh):
            t=amp*rr[:,None]; h=amp*hh[:,None]
            return np.mean((Q[c]*np.log1p(t)-M*t-(Q[c]-M)*h).sum(1))
        raw=gain(r[c],H)
        shifts=[len(c)//5,len(c)//2,4*len(c)//5]
        # frozen projection as in the project; shifted diagnostics are not conditional bounds.
        extra=[gain(rule(Z[18432+(c-18432-3*shift)%6144],c),H) for shift in shifts]
        ans[name]=(raw,raw-max(0,*extra),perf_counter()-start)
    return ans
for regime in ('iid','persistent'):
 arr=[run(seed,150,True) for seed in (37,38,39)]
 for k in arr[0]:
    print(regime,k,np.round(np.median([a[k] for a in arr],axis=0),6),flush=True)
