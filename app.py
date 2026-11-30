import numpy as np
import pandas as pd
import streamlit as st
from semopy import Model, calc_stats

DEFAULT = '''# Measurement model
Resources =~ income + parent_education + learning_resources
Environment =~ teacher_support + school_resources + classroom_climate
Engagement =~ attendance + study_time + homework_completion
Wellbeing =~ sleep_quality + belonging + low_stress
# Structural model
Environment ~ Resources
Engagement ~ Resources + Environment + Wellbeing
score ~ Resources + Environment + Engagement + Wellbeing + prior_score
Resources ~~ Wellbeing
'''

def demo(n=1000, seed=42):
    r = np.random.default_rng(seed)
    noise = lambda: r.normal(size=n)
    s = noise(); w = .25*s + noise(); l = .45*s + noise()
    p = .35*s + noise(); e = .2*s + .45*l + .35*w + noise()
    y = .15*s + .15*l + .45*e + .2*w + .5*p + noise()
    d = {'prior_score': p, 'score': (y-y.mean())/y.std()}
    for factor, names in [(s,['income','parent_education','learning_resources']), (l,['teacher_support','school_resources','classroom_climate']), (e,['attendance','study_time','homework_completion']), (w,['sleep_quality','belonging','low_stress'])]:
        for name in names: d[name] = .8*factor + .6*noise()
    return pd.DataFrame(d)

def effects(paths, outcome):
    # Enumerate directed paths in the structural DAG only.
    edges = {}
    for _, row in paths.iterrows():
        edges.setdefault(row['rval'], []).append((row['lval'], float(row['Est. Std'])))
    def walk(node, visited, weight, length):
        if node == outcome:
            return [(length, weight)]
        return [result for dest, coef in edges.get(node, []) if dest not in visited for result in walk(dest, visited | {dest}, weight*coef, length+1)]
    rows = []
    for source in edges:
        if source == outcome: continue
        terms = walk(source, {source}, 1., 0)
        if terms:
            direct = sum(v for k,v in terms if k==1); indirect = sum(v for k,v in terms if k>1)
            rows.append({'Predictor':source,'Direct':direct,'Indirect':indirect,'Total':direct+indirect})
    return pd.DataFrame(rows)

st.set_page_config(page_title='Academic SEM', layout='wide')
st.title('Academic success | SEM workbench')
st.caption('Exploratory covariance-based SEM • continuous indicators • local execution')
upload = st.sidebar.file_uploader('Student-level CSV', type='csv')
try:
    raw = pd.read_csv(upload) if upload else demo(st.sidebar.slider('Synthetic sample size',100,3000,1000,100))
except Exception as exc:
    st.error(str(exc)); st.stop()
if not upload: st.warning('Synthetic demonstration data — results are not evidence about real students.')
st.download_button('Download input CSV',raw.to_csv(index=False),'student_data.csv')
st.dataframe(raw.head(15))
syntax = st.text_area('Model specification (semopy syntax)', DEFAULT, height=310)
outcome = st.text_input('Outcome column / model variable','score')
normalize = st.checkbox('Z-standardize outcome within this analysis sample',False)
missing = st.radio('Missing data handling',['Complete cases','FIML'],horizontal=True)
if st.button('Fit structural equation model',type='primary'):
    try:
        model = Model(syntax)
        cols = sorted(model.vars['observed'])
        absent = set(cols)-set(raw.columns)
        if absent: raise ValueError(f'Missing columns: {sorted(absent)}')
        if outcome not in cols: raise ValueError('Outcome must be an observed model variable.')
        data = raw[cols].apply(pd.to_numeric,errors='raise').replace([np.inf,-np.inf],np.nan)
        st.write('Missing values by variable',data.isna().sum().to_frame('Missing'))
        if missing=='Complete cases': data = data.dropna()
        else: data = data.dropna(how='all')
        if len(data)<3 or (data.nunique()<2).any(): raise ValueError('Insufficient observations or constant variables.')
        if normalize: data[outcome]=(data[outcome]-data[outcome].mean())/data[outcome].std(ddof=0)
        result = model.fit(data,obj='FIML' if missing=='FIML' else 'MLW')
        if not result.success: raise ValueError(f'Optimization failed: {result.message}')
        estimates = model.inspect(std_est=True)
        stats = calc_stats(model).T.rename(columns={'Value':'Estimate'})
        latent = set(model.vars['latent'])
        loadings = estimates[(estimates.op=='~') & estimates.lval.isin(model.vars['indicator']) & estimates.rval.isin(latent)]
        paths = estimates[(estimates.op=='~') & ~estimates.index.isin(loadings.index)]
        st.session_state['fit'] = (estimates,stats,loadings,paths,effects(paths,outcome),len(data),len(raw),missing,outcome)
    except Exception as exc:
        st.session_state.pop('fit',None); st.error(f'Fit failed: {exc}')
if 'fit' in st.session_state:
    est,stats,loads,paths,eff,n,total,method,target = st.session_state['fit']
    st.info(f'Last fitted model: {n}/{total} rows; {method}; outcome: {target}. Refit after changing inputs.')
    a,b,c,d = st.tabs(['Model fit','Measurement','Structural paths','Effects'])
    with a:
        st.dataframe(stats)
        st.caption('Inspect CFI/TLI, RMSEA, chi-square and degrees of freedom jointly. Fit indices are not proof of causal validity. FIML fit statistics in semopy require particular caution.')
        if 'DoF' in stats.index and stats.loc['DoF','Estimate']<=0: st.warning('Nonpositive degrees of freedom: global fit is not informative.')
        variances=est[(est.op=='~~') & (est.lval==est.rval)]
        if (variances.Estimate<=0).any(): st.warning('Nonpositive variance estimate: inspect for improper solutions.')
    with b: st.dataframe(loads)
    with c:
        st.dataframe(paths)
        direct=paths[paths.lval==target].set_index('rval')['Est. Std'].astype(float)
        if not direct.empty: st.bar_chart(direct)
    with d:
        st.dataframe(eff)
        if not eff.empty: st.bar_chart(eff.set_index('Predictor')[['Direct','Indirect','Total']],stack=False)
        st.caption('Standardized path products; no indirect-effect confidence intervals. Valid for recursive models without feedback loops; associations, not identified causal effects.')
    st.download_button('Export parameter estimates',est.to_csv(index=False),'estimates.csv')
    st.download_button('Export fit statistics',stats.to_csv(),'fit.csv')
    st.download_button('Export effects',eff.to_csv(index=False),'effects.csv')
