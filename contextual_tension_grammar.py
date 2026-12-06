"""
Grammaire de tension contextuelle pour Ising classique/quantique.

Principe : la signature d'une cible depend du contexte (les autres flux).
Ablation = retrait d'un flux du contexte, puis transformation de verdict.
Pas de score composite : verdicts discrets only.
"""
import itertools, json, math, os, time
import numpy as np, pandas as pd

def higuchi_fd(x,kmax=4):
    x=np.asarray(x,float); n=len(x)
    if n<2*kmax+1: return np.nan
    Ls=[]
    for k in range(1,kmax+1):
        Lk=0.0
        for m in range(k):
            idx=np.arange(m,n,k)
            if len(idx)<2: continue
            Lk+=np.abs(np.diff(x[idx])).sum()
        Ls.append(Lk/k)
    Ls=np.array(Ls); ks=np.arange(1,kmax+1)
    if np.any(~np.isfinite(Ls)) or np.all(Ls<=0): return np.nan
    return float(-np.polyfit(np.log(ks),np.log(Ls),1)[0])

def permutation_entropy(x,order=3):
    x=np.asarray(x,float); n=len(x)
    if n<order+1: return np.nan
    patterns={}
    for i in range(n-order+1):
        w=x[i:i+order]; key=tuple(np.argsort(w))
        patterns[key]=patterns.get(key,0)+1
    counts=np.array(list(patterns.values()),float); p=counts/counts.sum()
    return float(-(p*np.log(p)).sum()/math.log(math.factorial(order)))

def levina_bickel_dim(x,m=3,tau=1,k=2):
    x=np.asarray(x,float); n=len(x)
    if n<m*tau+k+2: return np.nan
    emb=np.array([x[i:i+m*tau:tau] for i in range(n-(m-1)*tau)])
    if len(emb)<k+2: return np.nan
    from scipy.spatial.distance import pdist,squareform
    D=squareform(pdist(emb)); np.fill_diagonal(D,np.inf)
    d_k=np.sort(D,axis=1)[:,k-1]; d_1=np.sort(D,axis=1)[:,0]
    mask=(d_1>0)&np.isfinite(d_k)&np.isfinite(d_1)
    if mask.sum()<3: return np.nan
    return float((np.mean(np.log(d_k[mask]/d_1[mask])))**(-1))

def spectral_slope(x):
    x=np.asarray(x,float); n=len(x)
    if n<8: return np.nan
    f=np.fft.rfftfreq(n); P=np.abs(np.fft.rfft(x-x.mean()))**2
    mask=(f>0)&(P>0)
    if mask.sum()<3: return np.nan
    return float(np.polyfit(np.log(f[mask]),np.log(P[mask]),1)[0])

def ridge_residual(target,context):
    y=np.asarray(target,float); X=np.asarray(context,float)
    if X.ndim==1: X=X.reshape(-1,1)
    n,p=X.shape
    if p==0: return y.copy()
    Xc=X-X.mean(0); yc=y-y.mean()
    lam=1e-6*max(1.0,np.trace(Xc.T@Xc)/p)
    A=Xc.T@Xc+lam*np.eye(p)
    beta=np.linalg.solve(A,Xc.T@yc)
    return yc-Xc@beta

def block_permute(x,block=3,rng=None):
    x=np.asarray(x,float); n=len(x)
    blocks=[x[i:i+block] for i in range(0,n,block)]
    rng.shuffle(blocks)
    return np.concatenate(blocks)

def signature(x,nperm=100,block=3,seed=0):
    x=np.asarray(x,float); rng=np.random.default_rng(seed)
    obs={'dsat':higuchi_fd(x),'dcrit':permutation_entropy(x),'ddiv':levina_bickel_dim(x),'dnull':spectral_slope(x)}
    nulls={k:[] for k in obs}
    for _ in range(nperm):
        xp=block_permute(x,block,rng)
        nulls['dsat'].append(higuchi_fd(xp))
        nulls['dcrit'].append(permutation_entropy(xp))
        nulls['ddiv'].append(levina_bickel_dim(xp))
        nulls['dnull'].append(spectral_slope(xp))
    z={}
    for k in obs:
        arr=np.array([v for v in nulls[k] if np.isfinite(v)])
        if len(arr)<10 or not np.isfinite(obs[k]): z[k]=np.nan
        else:
            mu,sd=arr.mean(),arr.std()
            z[k]=(obs[k]-mu)/sd if sd>1e-12 else 0.0
    tg=obs['ddiv']-obs['dsat'] if np.isfinite(obs['ddiv']) and np.isfinite(obs['dsat']) else np.nan
    return dict(obs=obs,z=z,tension_gap=tg,nperm=nperm)

def verdict_from_signature(sig,n_points):
    z=sig['z']
    if n_points<12: return 'UNDERPOWERED'
    if all((not np.isfinite(z[k])) or abs(z[k])<2 for k in z): return 'NULL_CONTRADICTED'
    if np.isfinite(z['ddiv']) and z['ddiv']>2 and np.isfinite(z['dsat']) and z['dsat']>2: return 'TENSION_SPLIT'
    if np.isfinite(z['ddiv']) and z['ddiv']>2: return 'DIVERGENT'
    if np.isfinite(z['dcrit']) and z['dcrit']>2: return 'CRITICAL'
    if np.isfinite(z['dsat']) and z['dsat']>2: return 'SATURATED'
    return 'NULL_CONTRADICTED'

def run_contextual_grammar(dataframes, output_directory='output'):
    os.makedirs(output_directory,exist_ok=True)
    ctx_rows=[]; abl_rows=[]
    for sysname,df in dataframes.items():
        cols=[c for c in df.columns if c not in ('temperature','transverse_field')]
        for tgt in cols:
            context=[c for c in cols if c!=tgt]
            y=df[tgt].values
            Xfull=df[context].values if context else np.zeros((len(y),0))
            res_full=ridge_residual(y,Xfull)
            sig_full=signature(res_full,nperm=100,seed=abs(hash(sysname+tgt))%10000)
            v_full=verdict_from_signature(sig_full,len(y))
            ctx_rows.append(dict(system=sysname,target=tgt,context='FULL',verdict=v_full,tension_gap=sig_full['tension_gap']))
            for f in context:
                Xred=df[[c for c in context if c!=f]].values if len(context)>1 else np.zeros((len(y),0))
                res=ridge_residual(y,Xred)
                sig=signature(res,nperm=100,seed=abs(hash(sysname+tgt+f))%10000)
                v=verdict_from_signature(sig,len(y))
                ctx_rows.append(dict(system=sysname,target=tgt,context=f'REMOVED_{f}',verdict=v,tension_gap=sig['tension_gap']))
                abl_rows.append(dict(system=sysname,target=tgt,removed_flux=f,verdict_full=v_full,verdict_ablated=v,transformation=f'{v_full}->{v}',changed=v_full!=v))
    ctx_df=pd.DataFrame(ctx_rows); abl_df=pd.DataFrame(abl_rows)
    ctx_df.to_csv(os.path.join(output_directory,'contextual_tension_signatures.csv'),index=False)
    abl_df.to_csv(os.path.join(output_directory,'contextual_tension_ablation_transformations.csv'),index=False)
    return {'n_signatures':len(ctx_df),'n_ablations':len(abl_df),'change_rate':float(abl_df.changed.mean())}

if __name__=='__main__':
    systems={}
    for N in (16,32,64):
        systems[f'classical_N{N}']=pd.read_csv(f'output/classical_N{N}_fluxes.csv')
    for N in (8,10):
        systems[f'quantum_N{N}']=pd.read_csv(f'output/quantum_N{N}_fluxes.csv')
    print(json.dumps(run_contextual_grammar(systems),indent=2))
