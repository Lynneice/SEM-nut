import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2
from sklearn.decomposition import FactorAnalysis
from sklearn.model_selection import train_test_split

CORE={'Preparation':['prior_grade','diagnostic','course_mastery'], 'Engagement':['study_time','study_consistency','completion'], 'Wellbeing':['sleep','confidence','low_anxiety']}

def demo(n=800,seed=42):
    r=np.random.default_rng(seed); out=[]
    for g in ['SAT','MCAT']:
        z=r.normal(size=(n,4)); d={}
        for j,cols in enumerate(list(CORE.values())+[['domain_1','domain_2','domain_3']]):
            for c in cols: d[c]=z[:,j]*.8+r.normal(size=n)*.6
        d['score']= (z@np.array([.5,.2,.15,.3] if g=='SAT' else [.3,.5,.15,.5])+r.normal(size=n)*.6)*100+500
        d['exam']=g; out.append(pd.DataFrame(d))
    return pd.concat(out,ignore_index=True)

def discover(df, cols, maximum=8, threshold=.4, seed=42):
    if len(cols)<3: return {},pd.DataFrame(),pd.DataFrame()
    x=df[cols].to_numpy(float); x=(x-x.mean(0))/x.std(0)
    eig=lambda a: np.linalg.eigvalsh(np.corrcoef(a,rowvar=False))[::-1]
    observed=eig(x); rng=np.random.default_rng(seed)
    null=np.quantile([eig(np.column_stack([rng.permutation(c) for c in x.T])) for _ in range(100)],.95,axis=0)
    k=min(maximum,len(cols)//3,int(np.sum(observed>null)))
    parallel=pd.DataFrame({'observed':observed,'null95':null})
    if not k:return {},pd.DataFrame(),parallel
    fa=FactorAnalysis(n_components=k,rotation='varimax',random_state=seed).fit(x)
    L=fa.components_.T; load=pd.DataFrame(L,index=cols,columns=[f'Candidate{i+1}' for i in range(k)])
    factors={}
    for j,name in enumerate(load.columns):
        selected=[c for i,c in enumerate(cols) if np.argmax(abs(L[i]))==j and abs(L[i,j])>=threshold and (k==1 or abs(L[i,j])-np.sort(abs(L[i]))[-2]>=.15)]
        if len(selected)>=3:factors[name]=selected
    return factors,load,parallel

def invariance(groups,factors):
    """Joint normal-theory ML CFA with marker identification and raw means."""
    cols=sum(factors.values(),[]); p=len(cols); q=len(factors); G=len(groups)
    if len(set(cols))!=p:raise ValueError('Indicators must not overlap')
    stats=[(len(d),d[cols].mean().to_numpy(),np.cov(d[cols].to_numpy(),rowvar=False,bias=True)) for d in groups]
    free=[]; markers=[]; pos=0
    for j,cs in enumerate(factors.values()):
        markers.append((pos,j)); free.extend((i,j) for i in range(pos+1,pos+len(cs))); pos+=len(cs)
    # common affine scaling preserves equality constraints, improves conditioning
    allx=pd.concat(groups)[cols]; center=allx.mean().to_numpy(); scale=allx.std().to_numpy()
    stats=[(n,(m-center)/scale,S/np.outer(scale,scale)) for n,m,S in stats]
    tri=np.tril_indices(q); rows=[]
    for level in ['configural','metric','scalar']:
        blocks=[]; initial=[]; bounds=[]
        def alloc(vals,b=None):
            start=len(initial); initial.extend(vals); bounds.extend([b or (None,None)]*len(vals)); return slice(start,len(initial))
        sharedL=alloc([.8]*len(free)) if level!='configural' else None
        sharedI=alloc([0.]*p) if level=='scalar' else None
        for g in range(G):
            l=sharedL if sharedL is not None else alloc([.8]*len(free))
            intercept=sharedI if sharedI is not None else alloc([0.]*p)
            chol=alloc([.7 if i==j else 0. for i,j in zip(*tri)])
            err=alloc([-.7]*p,(-12,8)); mean=alloc([0.]*q) if level=='scalar' and g>0 else None
            blocks.append((l,intercept,chol,err,mean))
        def objective(v):
            total=0.
            for (n,m,S),(l,it,ch,e,a) in zip(stats,blocks):
                L=np.zeros((p,q));
                for i,j in markers:L[i,j]=1
                for (i,j),val in zip(free,v[l]):L[i,j]=val
                C=np.zeros((q,q)); C[tri]=v[ch]; V=L@C@C.T@L.T+np.diag(np.exp(v[e])); delta=m-v[it]-(L@v[a] if a is not None else 0)
                sign,ld=np.linalg.slogdet(V)
                if sign<=0:return 1e30
                total+=n*(ld+np.trace(np.linalg.solve(V,S+np.outer(delta,delta))))
            return total
        fit=minimize(objective,initial,bounds=bounds,method='L-BFGS-B',options={'maxiter':2000,'ftol':1e-11})
        sat=sum(n*(np.linalg.slogdet(S)[1]+p) for n,m,S in stats)
        df=G*(p*(p+1)//2+p)-len(initial); stat=max(0,fit.fun-sat)
        rows.append(dict(level=level,chi2=stat,df=df,p=chi2.sf(stat,df) if df>0 else np.nan,converged=fit.success))
    result=pd.DataFrame(rows); result['delta_chi2']=result.chi2.diff(); result['delta_df']=result.df.diff(); result['delta_p']=chi2.sf(result.delta_chi2.clip(lower=0),result.delta_df); return result

def fit_sem(df,factors,controls=()):
    from semopy import Model,calc_stats
    spec='\n'.join(f'{f} =~ '+ ' + '.join(cs) for f,cs in factors.items())+'\nscore ~ '+' + '.join(list(factors)+list(controls))
    m=Model(spec); result=m.fit(df)
    if not result.success:raise RuntimeError(str(result))
    estimates=m.inspect(std_est=True); return m,estimates,calc_stats(m),spec

def validate_prediction(model,train,test):
    # Conditional expectation under fitted joint Gaussian covariance; no outcome leakage.
    cov=model.calc_sigma()[0]; names=list(model.vars['observed']); j=names.index('score'); ix=[i for i in range(len(names)) if i!=j]; cols=[names[i] for i in ix]
    weights=np.linalg.solve(cov[np.ix_(ix,ix)],cov[ix,j]); pred=train.score.mean()+(test[cols]-train[cols].mean()).to_numpy()@weights
    y=test.score.to_numpy(); return {'RMSE':float(np.sqrt(np.mean((y-pred)**2))),'R2':float(1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2))}
