"""Final HW3 analysis (E-I). Run from repo root in locked environment.
Reads committed scores and ranks. No fitting; annotations are computational only.
All analyses retrospective, CIs conditional on observed model/shuffle seeds.
"""
from pathlib import Path
import os, json, ast, hashlib, platform, subprocess
os.environ['MPLBACKEND']='Agg'
import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm
from scipy.linalg import pinv
import matplotlib.pyplot as plt
from hw3_followup import context, paired_cos, sha256_file
from analyze import ndcg
from train_lightfm_three import load_candidates, blend_popularity, positive_ranks

A=Path('analysis/sections_7_2_8_2'); R=A/'results'; P=Path('data/processed_temporal_item2')
O=R/'final_audit'; SEEDS=(42,43,44); KEY=['u','pos_i']; B=10000
CAT={'course':['desserts','main-dish','side-dishes','appetizers','soups-stews','breads','salads','breakfast'], 'cuisine':['asian','european','north-american','mexican','italian','indian','chinese','thai'], 'diet':['vegetarian','vegan','gluten-free','low-fat','low-carb'], 'method':['oven','baking','bread-machine','grilling','crock-pot-slow-cooker']}

def save(rows,name):
    if not isinstance(rows,pd.DataFrame): rows=pd.DataFrame(rows)
    rows.to_csv(O/name,index=False)

def align(df,keys):
    assert not df.duplicated(KEY).any() and not keys.duplicated(KEY).any()
    assert len(df)==len(keys) and set(map(tuple,df[KEY].to_numpy()))==set(map(tuple,keys[KEY].to_numpy()))
    return keys[KEY].merge(df,on=KEY,validate='one_to_one')

def boot(d,cluster=None):
    d=np.asarray(d,float); assert np.isfinite(d).all() and len(d)
    if cluster is None: sums=d; counts=np.ones(len(d))
    else:
        _,inv=np.unique(cluster,return_inverse=True); sums=np.bincount(inv,weights=d);counts=np.bincount(inv)
    rng=np.random.default_rng(20261203); draws=[]; n=len(sums)
    for start in range(0,B,128):
        idx=rng.integers(n,size=(min(128,B-start),n)); draws.append(sums[idx].sum(axis=1)/counts[idx].sum(axis=1))
    lo,hi=np.quantile(np.concatenate(draws),[.025,.975]);return float(lo),float(hi)

def effect(d,cluster=None):
    d=np.asarray(d,float);lo,hi=boot(d,cluster);return dict(n=len(d),delta=float(d.mean()),ci_low=lo,ci_high=hi)

def get_npz(path,keys,expected_cands):
    with np.load(path,allow_pickle=False) as z:
        k=pd.DataFrame({'u':z['users'],'pos_i':z['candidates'][:,0]});k['row']=np.arange(len(k)); ix=align(k,keys).row.to_numpy();c=z['candidates'][ix];s=z['base_scores'][ix];b=z['blended_scores'][ix]
    assert np.array_equal(c,expected_cands),path
    assert s.shape==c.shape==b.shape and np.isfinite(s).all() and np.isfinite(b).all(),path
    return s,b

def candidate_order(keys,split):
    u,c=load_candidates(P/f'{split}_negatives.jsonl'); k=pd.DataFrame({'u':u,'pos_i':c[:,0],'row':np.arange(len(u))});ix=align(k,keys).row.to_numpy();return u[ix],c[ix]

def matrix(df,m): return df[[f'{m}_rank_{s}' for s in SEEDS]].to_numpy(int)
def avg_nd(r):return ndcg(r).mean(axis=1)
def zscore(a):
    a=np.asarray(a,dtype=float);d=a-a.mean(axis=1,keepdims=True);sd=a.std(axis=1,keepdims=True);return np.divide(d,sd,out=np.zeros_like(d),where=sd>0)

def split_features(split,tr,rec,pop,item,profile):
    u,c=load_candidates(P/f'{split}_negatives.jsonl'); k=pd.DataFrame({'u':u,'pos_i':c[:,0]}); assert k.u.is_unique
    sim=paired_cos(profile,item,np.repeat(u,c.shape[1]),c.ravel()).reshape(c.shape)
    k['tfidf_cosine']=sim[:,0]; k['relative_similarity_percentile']=(sim[:,1:]<sim[:,:1]).mean(axis=1)+.5*(sim[:,1:]==sim[:,:1]).mean(axis=1)
    k['pos_train_pop']=pop[c[:,0]];k['history_n']=k.u.map(tr.u.value_counts());k['pop_bucket']=pd.cut(k.pos_train_pop,[0,2,5,20,np.inf],labels=['1–2','3–5','6–20','21+']).astype(str);k['history_bucket']=pd.cut(k.history_n,[0,10,30,100,np.inf],labels=['5–10','11–30','31–100','101+']).astype(str)
    return k,u,c,sim

def displacement(keys,u,c,sim,raw,bl,pop,rec,split,seed):
    before=raw[:,1:]>=raw[:,:1]; after=bl[:,1:]>=bl[:,:1];prom=~before&after;dem=before&~after
    r0=1+before.sum(1);r1=1+after.sum(1);assert np.array_equal(r1-r0,prom.sum(1)-dem.sum(1))
    p=pop[c];zs=zscore(raw);zp=zscore(np.log1p(p));ds=zs[:,1:]-zs[:,:1];dp=zp[:,1:]-zp[:,:1];cross=np.divide(-ds,dp-ds,out=np.full_like(ds,np.nan),where=(dp-ds)!=0)
    # Verify same blend operation, avoiding interpretation of threshold roundoff as causal.
    assert np.allclose(bl,blend_popularity(raw,c,pop,.25),rtol=1e-10,atol=1e-10)
    weaker=sim[:,1:]<sim[:,:1];stronger=sim[:,1:]>sim[:,:1];names=rec.name.reindex(np.arange(len(rec))).astype(str).to_numpy()
    def evidence(mask,j):
        ix=np.flatnonzero(mask[j]); ix=ix[np.argsort(np.abs(cross[j,ix]-.25))][:3];return json.dumps([dict(item_i=int(c[j,k+1]),name=names[c[j,k+1]],popularity=int(p[j,k+1]),similarity=float(sim[j,k+1]),personal_gap=float(ds[j,k]),popularity_gap=float(dp[j,k]),crossing_weight=float(cross[j,k]) if np.isfinite(cross[j,k]) else None) for k in ix],ensure_ascii=False,allow_nan=False)
    x=keys[KEY+['pop_bucket','history_bucket','pos_train_pop','tfidf_cosine']].copy();x['split']=split;x['seed']=seed;x['rank_before']=r0;x['rank_after']=r1;x['rank_delta']=r1-r0;x['ndcg_delta']=ndcg(r1)-ndcg(r0);x['overtakers']=prom.sum(1);x['overtaken']=dem.sum(1);x['lower_similarity_overtakers']=(prom&weaker).sum(1);x['higher_similarity_overtakers']=(prom&stronger).sum(1);x['higher_pop_overtakers']=(prom&(p[:,1:]>p[:,:1])).sum(1);x['rescue']=(r0>10)&(r1<=10);x['regression']=(r0<=10)&(r1>10);x['severe_regression20']=(r0<=10)&(r1>20);x['severe_regression50']=(r0<=10)&(r1>50);x['both_hit']=(r0<=10)&(r1<=10);x['both_miss']=(r0>10)&(r1>10)
    x['overtaker_examples_json']=[evidence(prom,j) for j in range(len(x))];x['overtaken_examples_json']=[evidence(dem,j) for j in range(len(x))];return x

def summarize_displacement(d):
    rows=[]
    for split,g in d.groupby('split'):
        for dim in ['all','pop_bucket','history_bucket']:
            groups=[('all',g)] if dim=='all' else g.groupby(dim,observed=True)
            for label,x in groups:
                # Average per query across seeds before summarizing/bootstrapping.
                q=x.assign(worse=x.rank_delta>0,better=x.rank_delta<0).groupby(KEY)[['worse','better','rescue','regression','severe_regression20','severe_regression50','both_miss','rank_delta','ndcg_delta','overtakers','lower_similarity_overtakers','higher_pop_overtakers']].mean()
                lo,hi=boot(q.ndcg_delta);o=x.overtakers.sum();row=dict(split=split,dimension=dim,slice=str(label),n_queries=len(q),n_seed_query_rows=len(x),ndcg_ci_low=lo,ndcg_ci_high=hi,lower_similarity_overtaker_share=x.lower_similarity_overtakers.sum()/o if o else np.nan,higher_pop_overtaker_share=x.higher_pop_overtakers.sum()/o if o else np.nan,stable_regression_rate=float(x.groupby(KEY).regression.all().mean()),stable_both_miss_rate=float(x.groupby(KEY).both_miss.all().mean()));row.update({f'mean_{k}':float(v) for k,v in q.mean().items()});rows.append(row)
    return rows

def hc3(keys,d,name):
    cols=['log_pop','log_history','tfidf_cosine','relative_similarity_percentile','preference_entropy','candidate_mean_logpop','tag_specificity'];z=keys.assign(log_pop=np.log1p(keys.pos_train_pop),log_history=np.log1p(keys.history_n))[cols].to_numpy(float);z=(z-z.mean(0))/np.maximum(z.std(0),1e-12);X=np.column_stack([np.ones(len(z)),z,z[:,0]*z[:,2]]);inv=pinv(X.T@X);coef=inv@X.T@d;e=d-X@coef;h=np.sum((X@inv)*X,axis=1);v=inv@(X.T@((e/np.maximum(1-h,1e-10))[:,None]**2*X))@inv;se=np.sqrt(np.maximum(np.diag(v),0));return [dict(contrast=name,term=t,coefficient=b,hc3_se=s,ci_low=b-1.96*s,ci_high=b+1.96*s) for t,b,s in zip(['intercept',*cols,'log_pop_x_tfidf'],coef,se)]

def holm(p):
    p=np.asarray(p,float);ix=np.argsort(p);v=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[ix]);out=np.empty_like(p);out[ix]=np.minimum(v,1);return out

def slices(keys,contrasts,thresholds,rec):
    rows=[]; tags=rec.tags.map(lambda x:set(ast.literal_eval(x)) if isinstance(x,str) and x.startswith('[') else set());target_tags=tags.reindex(keys.pos_i).tolist();groups=[('all','all',np.ones(len(keys),bool))]
    for col in ['pop_bucket','history_bucket']:
        for x in sorted(keys[col].unique()):groups.append((col,x,keys[col].eq(x).to_numpy(dtype=bool)))
    for col,edges in thresholds.items():
        if col not in keys:continue
        q=np.digitize(keys[col],edges,right=True)+1
        for j in range(1,len(edges)+2):groups.append((col,f'Q{j}',q==j))
    for dim,names in CAT.items():
        for name in names:groups.append((f'category_{dim}',name,np.array([isinstance(t,set) and name in t for t in target_tags])))
    for name,d in contrasts.items():
        print(f'  Bootstrap slices: {name}',flush=True)
        for dim,label,mask in groups:
            if mask.sum()<30:continue
            x=d[mask];row=dict(contrast=name,dimension=dim,slice=label,**effect(x));se=x.std(ddof=1)/np.sqrt(len(x));row['p_normal_approx']=float(2*norm.sf(abs(x.mean()/se))) if se else (1. if x.mean()==0 else 0.);rows.append(row)
    result=pd.DataFrame(rows);result['holm_p_within_contrast_dimension']=result.groupby(['contrast','dimension']).p_normal_approx.transform(lambda x:holm(x.to_numpy()));return result

def get_controls(keys,split,w):
    rr=[]
    for s in SEEDS:
        for rep in range(2):
            p=R/'followup/controls'/f'{split}_seed{s}_shuffle{10000+100*s+rep}_w{w:g}.csv';x=align(pd.read_csv(p),keys);rr.append(x['rank'].to_numpy(int))
    return np.column_stack(rr)

def main():
    O.mkdir(parents=True,exist_ok=True)
    (O/'manifest.json').unlink(missing_ok=True)
    print('[1/6] Loading verified inputs and training-only profiles',flush=True)
    keys,ranks,tr,rec,pop,item,profile=context();keys=keys.reset_index(drop=True);replay=R/'followup/replay';f=align(pd.read_csv(R/'factorial/joined_ranks.csv'),keys);fac={m:matrix(f,m) for m in ['A_ID','B_Tags','C_ID_pop','D_Tags_pop']};assert len(keys)==3154
    parity=pd.read_csv(replay/'replay_parity.csv');assert len(parity)==9 and parity.n_different.eq(0).all()
    all_disp=[];temporal=[];temporal_data={};inputs=[]
    print('[2/6] Auditing all candidate crossings on validation and test',flush=True)
    for split in ['valid','test']:
        k,u,c,sim=split_features(split,tr,rec,pop,item,profile); rr={'MostPop':np.repeat(positive_ranks(pop[c])[:,None],3,axis=1)};rr.update({m:[] for m in ['ID','Tags','Hybrid']})
        for j,s in enumerate(SEEDS):
            for m in ['ID','Tags']:
                p=replay/f'{split}_{m}_seed{s}_scores.npz';inputs.append(p);raw,bl=get_npz(p,k,c);r0=positive_ranks(raw);rr[m].append(r0)
                if m=='Tags':rr['Hybrid'].append(positive_ranks(bl));all_disp.append(displacement(k,u,c,sim,raw,bl,pop,rec,split,s))
            print(f'  {split} seed {s}: scored files audited',flush=True)
        rr={m:np.column_stack(v) if isinstance(v,list) else v for m,v in rr.items()};
        if split=='test':
            for m,r in rr.items():assert np.array_equal(align(k.assign(**{f'r{s}':r[:,j] for j,s in enumerate(SEEDS)}),keys)[[f'r{s}' for s in SEEDS]].to_numpy(),ranks[m]),m
        temporal_data[split]=(k,rr)
    d=pd.concat(all_disp,ignore_index=True);save(d.drop(columns=['overtaker_examples_json','overtaken_examples_json']),'population_displacement.csv');save(summarize_displacement(d),'population_displacement_summary.csv')
    print('[3/6] Matched control, temporal and category analyses',flush=True)
    vk,vr=temporal_data['valid'];thresholds={c:np.unique(vk[c].quantile([.25,.5,.75]).to_numpy()).tolist() for c in ['tfidf_cosine','relative_similarity_percentile']};(O/'validation_thresholds.json').write_text(json.dumps(thresholds,indent=2))
    for split,(k,rr) in temporal_data.items():
        ds={f'{a}_minus_{b}':avg_nd(rr[a])-avg_nd(rr[b]) for a,b in [('Hybrid','MostPop'),('Hybrid','ID'),('Hybrid','Tags'),('Tags','ID')]};s=slices(k,ds,thresholds,rec);s.insert(0,'split',split);temporal.append(s)
    save(pd.concat(temporal,ignore_index=True),'temporal_consistency.csv')
    ctrl0=get_controls(keys,'test',0);ctrl25=get_controls(keys,'test',.25)
    a,b,c,dd=[avg_nd(fac[m]) for m in ['A_ID','B_Tags','C_ID_pop','D_Tags_pop']];r0=avg_nd(ctrl0);r25=avg_nd(ctrl25)
    contrasts={'B_minus_A':b-a,'D_minus_C':dd-c,'C_minus_A':c-a,'D_minus_B':dd-b,'factorial_interaction':dd-c-b+a,'real_minus_random_w0':b-r0,'real_minus_random_w025':dd-r25,'random_minus_ID_w0':r0-a,'random_minus_ID_w025':r25-c}
    matched=slices(keys,contrasts,thresholds,rec);save(matched,'controlled_heterogeneity.csv');save([row for n,x in contrasts.items() for row in hc3(keys,x,n)],'controlled_regression.csv')
    print('[4/6] Clustered uncertainty and risk',flush=True)
    original={f'Hybrid_minus_{m}':avg_nd(ranks['Hybrid'])-avg_nd(ranks[m]) for m in ['MostPop','ID','Tags']};all_contrasts={**original,**contrasts};rows=[]
    for n,x in all_contrasts.items():
        for unit in ['user','target_item']:
            rows.append(dict(contrast=n,bootstrap_unit=unit,n_clusters=len(keys) if unit=='user' else keys.pos_i.nunique(),**effect(x,None if unit=='user' else keys.pos_i)))
    save(rows,'clustered_effects.csv')
    risk=[]
    for m in ['MostPop','ID','Tags']:
        a0=ranks[m];b0=ranks['Hybrid'];x=avg_nd(b0)-avg_nd(a0);dr=(b0-a0).mean(1)
        for dim in ['all','pop_bucket','history_bucket']:
            groups=[('all',np.ones(len(keys),bool))] if dim=='all' else [(l,keys[dim].eq(l).to_numpy()) for l in sorted(keys[dim].unique())]
            for label,mask in groups:
                z=x[mask];rd=dr[mask];q=np.sort(z);risk.append(dict(comparator=m,dimension=dim,slice=label,n=len(z),ndcg_improved=float((z>1e-10).mean()),ndcg_worse=float((z<-1e-10).mean()),ndcg_unchanged=float((abs(z)<=1e-10).mean()),mean_gain_if_improved=float(z[z>1e-10].mean()) if (z>1e-10).any() else np.nan,mean_loss_if_worse=float(z[z<-1e-10].mean()) if (z<-1e-10).any() else np.nan,bottom_decile_mean=float(q[:max(1,int(np.ceil(.1*len(q))))].mean()),mean_rank_delta=float(rd.mean()),rank_worse=float((rd>0).mean()),stable_top10_regression=float(((a0[mask]<=10)&(b0[mask]>10)).all(1).mean()),stable_hybrid_miss=float((b0[mask]>10).all(1).mean())))
    save(risk,'risk_summary.csv')
    print('[5/6] Preparing evidence-backed annotation worksheet',flush=True)
    sample=pd.read_csv(R/'followup/ranks/annotation_sample.csv');assert len(sample)==100 and not sample.duplicated(KEY).any();test42=d[(d.split=='test')&(d.seed==42)].copy();cols=KEY+['rank_before','rank_after','rank_delta','overtakers','overtaken','lower_similarity_overtakers','higher_pop_overtakers','overtaker_examples_json','overtaken_examples_json'];ann=sample.merge(test42[cols],on=KEY,validate='one_to_one');assert len(ann)==len(sample)
    def mechanism(r):
        if r.rank_after>r.rank_before:return 'popularity_net_displacement'
        if r.rank_after<r.rank_before:return 'popularity_net_recovery'
        if r.overtakers or r.overtaken:return 'offsetting_candidate_crossings'
        return 'no_candidate_crossing'
    ann['verified_rank_mechanism']=ann.apply(mechanism,axis=1);ann['mechanism_evidence']='same-checkpoint score crossing; does not establish true user preference';ann['human_reason_id']='';ann['human_semantic_interpretation']='';ann['human_confidence']='';ann['human_reviewer']='';save(ann,'annotation_evidence.csv')
    # Exact whole-population counts, not extrapolated from selected examples.
    test42['stratum']=np.select([test42.rescue,test42.regression,test42.both_hit],['rescue','regression','both_hit'],default='both_miss');test42['verified_rank_mechanism']=test42.apply(mechanism,axis=1);counts=test42.groupby(['stratum','verified_rank_mechanism']).size().rename('count').reset_index();counts['within_stratum_share']=counts['count']/counts.groupby('stratum')['count'].transform('sum');save(counts,'verified_error_taxonomy.csv')
    (O/'annotation_codebook.md').write_text('''# Evidence codebook\n- R1: semantic representation helps. Matched real-vs-random evidence supports aggregate attribution; positive feature scores and history similarity support a case interpretation, not necessity.\n- R2: popularity displacement. Verify rank deterioration and net crossings at the same checkpoint. Lower TF-IDF similarity is a proxy, not a negative relevance label.\n- R3: popularity recovery. Verify rank improvement and net crossings at the same checkpoint.\n- U: unknown or mixed semantic cause. No unsupported inference about user intent, irrelevant competitors, or why a trained tag representation failed.\n\n`annotation_evidence.csv` contains 100 seed-42 stratified examples and automatically verified computational outcomes. Human fields are deliberately blank. Independently review histories and competitor evidence; allow multiple reason IDs. Do not treat these auto-labels as independent human annotation or report inter-rater agreement without two reviewers. `verified_error_taxonomy.csv` gives exact population counts of rank mechanisms for seed 42.\n''')
    # Preserve the three previously audited illustrative cases separately from random sample.
    report_users=[737,1832,1800]
    cases=pd.read_csv(R/'existing/case_candidates_with_history.csv')
    cases=cases[cases.u.isin(report_users)].drop_duplicates(KEY)
    assert len(cases)==3, 'Expected three distinct report cases'
    evidence=cases.merge(d[(d.split=='test')&d.u.isin(report_users)][KEY+['seed','rank_before','rank_after','rank_delta','overtakers','overtaken','lower_similarity_overtakers','overtaker_examples_json','overtaken_examples_json']],on=KEY,validate='one_to_many')
    assert len(evidence)==9
    save(evidence,'report_case_evidence.csv')
    ft=pd.read_csv(replay/'feature_contributions.csv');save(ft[ft.u.isin(report_users)],'report_case_feature_contributions.csv')
    print('[6/6] Exporting compact report figures and provenance',flush=True)
    select=matched[(matched.dimension=='pop_bucket')&matched.contrast.isin(['real_minus_random_w0','real_minus_random_w025','factorial_interaction'])];fig,ax=plt.subplots(figsize=(7,4));labels=['1–2','3–5','6–20','21+'];
    for n,off,label in [('real_minus_random_w0',-.15,'Real − random tags'),('real_minus_random_w025',0,'Real − random + popularity'),('factorial_interaction',.15,'Factorial interaction')]:
        x=select[select.contrast==n].set_index('slice').reindex(labels);ax.errorbar(np.arange(4)+off,x.delta,yerr=np.maximum(0,np.vstack([x.delta-x.ci_low,x.ci_high-x.delta])),fmt='o',capsize=3,label=label)
    ax.axhline(0,color='gray',ls='--');ax.set_xticks(range(4),labels);ax.set_xlabel('Target training interactions');ax.set_ylabel('Paired Δ NDCG@10');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(O/'controlled_popularity_effects.png',dpi=220);plt.close(fig)
    save(matched[(matched.dimension=='all')|((matched.dimension=='pop_bucket')&matched.contrast.isin(['B_minus_A','D_minus_B','factorial_interaction','real_minus_random_w0','real_minus_random_w025']))],'report_effects.csv')
    # Inputs include scores, rank files, and data used to reconstruct profiles.
    inputs+=list((R/'followup/controls').glob('test_*csv'))+[R/'factorial/joined_ranks.csv',R/'existing/joined_ranks.csv',R/'followup/ranks/annotation_sample.csv',replay/'replay_parity.csv',replay/'feature_contributions.csv',R/'existing/case_candidates_with_history.csv',Path(__file__),A/'analyze.py',A/'hw3_followup.py']+[P/x for x in ['train.csv','recipes_clean.csv','id_maps.json','lightfm_item_features_tags.npz','valid_negatives.jsonl','test_negatives.jsonl']]
    (O/'manifest.json').write_text(json.dumps(dict(status='completed; retrospective exploratory; no model fitting; human annotations pending',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),bootstrap_resamples=B,bootstrap_seed=20261203,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,input_sha256={str(p):sha256_file(p) for p in inputs}),indent=2));print('DONE:',O,flush=True)

if __name__=='__main__':main()
