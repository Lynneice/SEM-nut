import json,re
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from scipy.stats import norm
from engine import CORE,demo,discover,invariance,fit_sem,validate_prediction
st.set_page_config(page_title='Academic SEM V2',layout='wide')
st.title('Academic SEM Workbench V2')
st.caption('Hybrid discovery • independent validation • comparative SEM')
file=st.file_uploader('CSV with exam (SAT/MCAT), score and numeric indicators',type='csv')
df=pd.read_csv(file) if file else demo()
if not file:st.info('Synthetic demonstration — not empirical SAT/MCAT evidence.')
core_text=st.text_area('Shared reflective constructs (JSON)',json.dumps(CORE,indent=2),height=200)
maxf=st.slider('Maximum exploratory factors per exam',1,8,8)
threshold=st.slider('Minimum absolute loading',.3,.8,.4)
controls=st.multiselect('Observed controls (excluded from discovery)',[c for c in df.select_dtypes('number').columns if c!='score'])
if st.button('Run analysis',type='primary'):
    try:
        core=json.loads(core_text); used=sum(core.values(),[])
        if not core or any(len(v)<3 for v in core.values()) or len(set(used))!=len(used):raise ValueError('Each shared factor needs at least 3 unique, nonoverlapping indicators.')
        if set(controls)&set(used):raise ValueError('Controls cannot also be indicators.')
        if any(not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*',c) for c in list(core)+list(df.columns)):raise ValueError('Use identifier-style column and factor names.')
        if set(core)&set(df.columns):raise ValueError('Factor names must differ from columns.')
        groups={}; paths={}; results={}
        for g in ['SAT','MCAT']:
            st.header(g); d=df[df.exam==g].copy(); candidates=[c for c in d.select_dtypes('number') if c not in used+controls+['score'] and d[c].notna().mean()>=.9 and d[c].nunique()>1]
            cols=used+controls+['score']+candidates; d=d[cols].replace([np.inf,-np.inf],np.nan).dropna(); st.write(f'Complete cases: {len(d)}')
            if len(d)<150:raise ValueError('At least 150 complete cases per exam required by this prototype.')
            train,rest=train_test_split(d,test_size=.5,random_state=42); val,test=train_test_split(rest,test_size=.5,random_state=43)
            if (train.std()==0).any():raise ValueError('Constant training column')
            mu,sd=train.score.mean(),train.score.std(); train=train.copy();val=val.copy();test=test.copy()
            for x in [train,val,test]:x['score']=(x.score-mu)/sd
            found,load,pa=discover(train,candidates,maxf,threshold); found={f'{g}_{k}':v for k,v in found.items()}; factors={**core,**found}; st.json(factors)
            st.write('Exploratory loadings');st.dataframe(load);st.dataframe(pa)
            m,e,fit,spec=fit_sem(train,factors,controls); _,ev,fv,_=fit_sem(val,factors,controls)
            st.write('Independent validation fit');st.dataframe(fv);st.write('Validation loadings and paths');st.dataframe(ev)
            st.write('Held-out prediction (training model)');st.json(validate_prediction(m,train,test));st.code(spec)
            groups[g]=val; results[g]=(train,val,test);st.download_button(f'Download {g} estimates',ev.to_csv(index=False),f'{g}_estimates.csv')
        st.header('Shared measurement invariance — validation samples')
        inv=invariance(list(groups.values()),core);st.dataframe(inv);st.download_button('Download invariance',inv.to_csv(index=False),'invariance.csv')
        st.caption('Nested likelihood ratio tests; non-rejection is not proof of invariance. Check convergence and model fit.')
        st.header('Comparable structural paths — shared-only model')
        for g,val in groups.items():
            _,e,f,_=fit_sem(val,core,controls);paths[g]=e[(e.lval=='score')&(e.op=='~')].set_index('rval');st.write(g);st.dataframe(f)
        a,b=paths['SAT'],paths['MCAT']; table=pd.DataFrame({'SAT_std':a['Est. Std'],'MCAT_std':b['Est. Std'],'SAT_raw':a.Estimate,'MCAT_raw':b.Estimate});table['difference_std']=table.MCAT_std-table.SAT_std
        st.dataframe(table);st.download_button('Download comparison',table.to_csv(),'comparison.csv')
        st.warning('Structural differences are descriptive, not formal equality tests. Interpret only if shared measurement is sufficiently invariant. Exam-specific factors are excluded from this comparison.')
    except Exception as exc:st.exception(exc)
