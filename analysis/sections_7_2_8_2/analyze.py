"""HW3 G02: post-hoc audit of fixed temporal test results; optional matched 2x2.
Run from repo root. No test-driven model selection. All ranks use positive-last ties.
"""
import argparse, json, hashlib, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import binomtest
import os
os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt

P=Path('data/processed_temporal_item2')
BASE=Path('outputs/temporal_item2_test')
SEEDS=(42,43,44)
KEY=['u','pos_i']
METHODS=['MostPop','ID','Tags','Hybrid']
K=10

def ndcg(r,k=10): return np.where(r<=k,1/np.log2(r+1),0.)
def metric(r,name,k=10):
    return {'HR':lambda: (r<=k).astype(float),'NDCG':lambda:ndcg(r,k),'MRR':lambda:1/r}[name]()
def bootstrap(d,seed=42,B=10000):
    d=np.asarray(d,float); rng=np.random.default_rng(seed)
    if not len(d): return (np.nan,np.nan)
    draws=np.concatenate([d[rng.integers(len(d),size=(min(128,B-i),len(d)))].mean(axis=1) for i in range(0,B,128)])
    return tuple(np.quantile(draws,[.025,.975]))
def read_rank(path,keys):
    x=pd.read_csv(path)
    assert not x.duplicated(KEY).any(),path
    assert set(map(tuple,x[KEY].to_numpy()))==set(map(tuple,keys[KEY].to_numpy())),path
    y=keys[KEY].merge(x,on=KEY,validate='one_to_one')
    assert y['rank'].between(1,101).all(),path
    return y

def load_existing():
    keys=pd.read_csv(BASE/'mostpop/ranks.csv')[KEY]
    assert len(keys)==3154 and keys.u.is_unique
    queries=[json.loads(line) for line in (P/'test_negatives.jsonl').open()]
    assert len(queries)==len(keys) and all(len(q['neg_i'])==100 and len(set([q['pos_i'],*q['neg_i']]))==101 for q in queries)
    assert set(map(tuple,keys.to_numpy()))=={(q['u'],q['pos_i']) for q in queries}
    pop=read_rank(BASE/'mostpop/ranks.csv',keys)['rank'].to_numpy()
    ranks={'MostPop':np.repeat(pop[:,None],len(SEEDS),axis=1)}
    for method in METHODS[1:]:
        rr=[]
        for seed in SEEDS:
            p=BASE/('' if seed==42 else f'seed{seed}')/'lightfm'
            stem={'ID':'temporal_item2_id_only_dim64_lr0.05_test_ranks.csv','Tags':'temporal_item2_tags_dim64_lr0.025_pop0.25_test_lightfm_only_ranks.csv','Hybrid':'temporal_item2_tags_dim64_lr0.025_pop0.25_test_ranks.csv'}[method]
            r=read_rank(p/stem,keys); rr.append(r['rank'].to_numpy())
            if 'pos_train_pop' in keys: assert np.array_equal(keys.pos_train_pop,r.pos_train_pop)
            else: keys['pos_train_pop']=r.pos_train_pop
        ranks[method]=np.column_stack(rr)
    return keys,ranks

def analyze(keys,ranks,out,contrasts):
    out.mkdir(parents=True,exist_ok=True)
    records=[]; paired=[]; trans=[]; cases=[]; allrows=keys.copy(); seedrows=[]
    # Mean over seeds, then users: conditional user-bootstrap, not a CI over training randomness.
    for method,r in ranks.items():
        for j,s in enumerate(SEEDS): allrows[f'{method}_rank_{s}']=r[:,j]
        for k in [1,5,10,20]:
            for m in ['HR','NDCG','MRR']:
                if m=='MRR' and k!=10: continue
                v=metric(r,m,k); avg=v.mean(axis=0); lo,hi=bootstrap(v.mean(axis=1));
                for s,a in zip(SEEDS,avg): seedrows.append(dict(method=method,seed=s,metric=m,k=k,value=a))
                records.append(dict(method=method,metric=m,k=k,n=len(r),mean=avg.mean(),seed_sd=avg.std(ddof=1) if method!='MostPop' else np.nan,ci_low=lo,ci_high=hi))
    pd.DataFrame(records).to_csv(out/'metrics.csv',index=False);pd.DataFrame(seedrows).to_csv(out/'per_seed.csv',index=False)
    slice_cols=[c for c in ['pop_bucket','history_bucket','tag_overlap_bucket','complexity_bucket'] if c in keys]
    groups=[('all','all',np.ones(len(keys),bool))]
    for c in slice_cols:
        for val in keys[c].dropna().unique(): groups.append((c,str(val),keys[c].eq(val).to_numpy()))
    for dimension,label,mask in groups:
        n=int(mask.sum());
        if not n: continue
        for a,b in contrasts:
            for m in ['NDCG','HR','MRR']:
                va=metric(ranks[a][mask],m); vb=metric(ranks[b][mask],m); d=(va-vb).mean(axis=1);lo,hi=bootstrap(d)
                paired.append(dict(dimension=dimension,slice=label,n=n,method=a,comparator=b,metric=m,method_mean=va.mean(),baseline_mean=vb.mean(),delta=d.mean(),ci_low=lo,ci_high=hi,small_n=n<50,exploratory=dimension!='all'))
    for a,b in contrasts:
        ra,rb=ranks[a],ranks[b];ha,hb=ra<=K,rb<=K
        masks={'rescue':ha&~hb,'regression':~ha&hb,'both_hit':ha&hb,'both_miss':~ha&~hb}
        for dim,label,mask in groups:
            for cat,mat in masks.items():
                stable=mat.all(axis=1)&mask
                trans.append(dict(method=a,comparator=b,dimension=dim,slice=label,category=cat,n=int(mask.sum()),seed42_count=int((mat[:,0]&mask).sum()),seed_mean_count=float(mat[mask].sum(axis=0).mean()),all_seeds_count=int(stable.sum())))
        # exact McNemar on seed 42, additional seeds reported independently, not pooled as IID
        for j,s in enumerate(SEEDS):
            win=int(masks['rescue'][:,j].sum());loss=int(masks['regression'][:,j].sum());
            trans.append(dict(method=a,comparator=b,dimension='all',slice='all',category=f'McNemar_seed{s}',n=len(ra),seed42_count=np.nan,seed_mean_count=np.nan,all_seeds_count=np.nan,p_exact=binomtest(win,win+loss,.5).pvalue if win+loss else 1.))
        # Stable cross-seed cases; select closest to median absolute rank difference, no cherry-picked extremes.
        # Select one case per category and comparator; rank table includes all methods/seeds.
        for cat in ['rescue','regression','both_hit','both_miss']:
            mask=masks[cat].all(axis=1)
            if cat in ('both_hit','both_miss'): mask &= (np.abs(ra-rb).mean(axis=1)>=3)
            ids=np.flatnonzero(mask)
            if not len(ids): continue
            diff=np.abs(ra[ids]-rb[ids]).mean(axis=1); order=np.lexsort((keys.u.to_numpy()[ids],np.abs(diff-np.median(diff))))
            for idx in ids[order[:3]]:
                row=allrows.iloc[idx].to_dict();row.update(method=a,comparator=b,category=cat,stable_pool_n=len(ids),mean_abs_rank_delta=float(np.abs(ra[idx]-rb[idx]).mean()),reason_id='',verified_cause='',evidence='',proposed_improvement='');cases.append(row)
    pr=pd.DataFrame(paired);pr.to_csv(out/'paired_bootstrap.csv',index=False);pd.DataFrame(trans).to_csv(out/'transitions.csv',index=False);allrows.to_csv(out/'joined_ranks.csv',index=False)
    case=pd.DataFrame(cases);case.to_csv(out/'case_candidates.csv',index=False)
    for dim in slice_cols:
        p=pr[(pr.dimension==dim)&(pr.metric=='NDCG')]
        if p.empty: continue
        fig,ax=plt.subplots(figsize=(9,max(3,.28*len(p))));y=np.arange(len(p));ax.errorbar(p.delta,y,xerr=np.maximum(0,np.vstack([p.delta-p.ci_low,p.ci_high-p.delta])),fmt='o',capsize=3);ax.axvline(0,ls='--',color='gray');ax.set_yticks(y,[f'{x.method} − {x.comparator}: {x.slice} (n={x.n})' for x in p.itertuples()]);ax.set_xlabel('Paired Δ NDCG@10 (95% user-bootstrap CI; exploratory)');ax.invert_yaxis();fig.tight_layout();fig.savefig(out/f'{dim}_effects.png',dpi=180);plt.close(fig)
    return case

def metadata(keys):
    # Only training interactions and training-catalog metadata define slices.
    tr=pd.read_csv(P/'train.csv',usecols=['u','i','date','rating']);recipes=pd.read_csv(P/'recipes_clean.csv');maps=json.loads((P/'id_maps.json').read_text());rmap={int(k):v for k,v in maps['recipe_id_to_index'].items()};recipes['i']=recipes.id.map(rmap);recipes=recipes.set_index('i',verify_integrity=True)
    assert tr.date.max()<'2010-01-01'
    assert len(tr)==483908 and len(recipes)==81450
    cnt=tr.i.value_counts();assert np.array_equal(keys.pos_train_pop.to_numpy(),keys.pos_i.map(cnt).to_numpy())
    hist=tr.u.value_counts();keys['history_n']=keys.u.map(hist);keys['history_bucket']=pd.cut(keys.history_n,[0,10,30,100,np.inf],labels=['5–10','11–30','31–100','101+']).astype(str)
    keys['pop_bucket']=pd.cut(keys.pos_train_pop,[0,2,5,20,np.inf],labels=['1–2','3–5','6–20','21+']).astype(str)
    tags=sp.load_npz(P/'lightfm_item_features_tags.npz').tocsr()[:,len(recipes):];tags.data[:]=1
    h=sp.csr_matrix((np.ones(len(tr)),(tr.u,tr.i)),shape=(len(maps['user_id_to_index']),len(recipes)))@tags;h.data[:]=1
    both=np.asarray(h[keys.u.to_numpy()].multiply(tags[keys.pos_i.to_numpy()]).sum(axis=1)).ravel();den=np.asarray(tags[keys.pos_i.to_numpy()].sum(axis=1)).ravel();keys['tag_overlap']=np.divide(both,den,out=np.zeros_like(both,float),where=den>0);keys['tag_overlap_bucket']=np.where(den==0,'no retained tags',np.where(both==0,'zero',np.where(keys.tag_overlap<.5,'0–<0.5','0.5–1')))
    if 'n_ingredients' in recipes: keys['complexity_bucket']=pd.cut(keys.pos_i.map(recipes.n_ingredients),[-1,5,10,np.inf],labels=['≤5','6–10','11+']).astype(str)
    keys['target_name']=keys.pos_i.map(recipes.name); keys['target_recipe_id']=keys.pos_i.map(recipes.id);keys['target_tags']=keys.pos_i.map(recipes.tags)
    return keys,tr,recipes

def enrich_cases(case,tr,recipes,out):
    if case.empty:return
    users=set(case.u);hist=tr[tr.u.isin(users)].sort_values(['u','date','i']); rows=[]
    for row in case.itertuples():
        g=hist[hist.u==row.u];history=[{'recipe_id':int(recipes.loc[i,'id']),'name':str(recipes.loc[i,'name']),'tags':str(recipes.loc[i,'tags']),'date':str(d),'rating':int(r)} for i,d,r in zip(g.i,g.date,g.rating)]
        rows.append(json.dumps(history,ensure_ascii=False))
    case['full_training_history_json']=rows;case.to_csv(out/'case_candidates_with_history.csv',index=False)

def factorial(keys,out):
    # Same fixed budget and LR for both features, inherited from final model; exploratory post-hoc audit.
    # Two model fits per seed, two rerankings from each same checkpoint. No test selection.
    from lightfm import LightFM
    sys.path.insert(0,str(Path.cwd()/'linda_exp_setting'))
    from train_lightfm_three import load_data,build_item_features,load_candidates,score_candidates,positive_ranks,blend_popularity
    users,cands=load_candidates(P/'test_negatives.jsonl');k=pd.DataFrame({'u':users,'pos_i':cands[:,0]});assert k.equals(keys[KEY].astype(k.dtypes.to_dict()).reset_index(drop=True)) or set(map(tuple,k.to_numpy()))==set(map(tuple,keys[KEY].to_numpy()))
    order=k.assign(j=np.arange(len(k))).set_index(KEY).loc[pd.MultiIndex.from_frame(keys[KEY])].j.to_numpy()
    result={m:[] for m in ['A_ID','B_Tags','C_ID_pop','D_Tags_pop']};out.mkdir(parents=True,exist_ok=True)
    exposure=[]; displacement=[]
    for seed in SEEDS:
        for variant,m0,m1 in [('id_only','A_ID','C_ID_pop'),('tags','B_Tags','D_Tags_pop')]:
            tr,inter,feat,nu,ni,_=load_data(P,variant);X=build_item_features(feat,variant,False,1.0 if variant=='tags' else None);pop=np.bincount(tr.i,minlength=ni)
            model=LightFM(no_components=64,loss='warp',learning_rate=.025,random_state=seed)
            for epoch in range(35): model.fit_partial(inter,item_features=X,epochs=1,num_threads=1)
            scores=score_candidates(model,users,cands,X,1);blend=blend_popularity(scores,cands,pop,.25)
            # Retain every candidate score for mechanistic and exposure diagnostics.
            np.savez_compressed(out/f'{variant}_seed{seed}_scores.npz',users=users,candidates=cands,base_scores=scores,blended_scores=blend)
            above_before=scores[:,1:]>=scores[:,:1];above_after=blend[:,1:]>=blend[:,:1]
            promoted=~above_before & above_after;demoted=above_before & ~above_after
            for j in range(len(users)):
                passed=cands[j,1:][promoted[j]]; dropped=cands[j,1:][demoted[j]]
                displacement.append(dict(variant=variant,seed=seed,u=int(users[j]),pos_i=int(cands[j,0]),target_train_pop=int(pop[cands[j,0]]),rank_before=int(1+above_before[j].sum()),rank_after=int(1+above_after[j].sum()),n_overtaking=int(promoted[j].sum()),n_overtaken=int(demoted[j].sum()),overtaking_items=json.dumps(passed.tolist()),overtaking_train_pop=json.dumps(pop[passed].tolist()),overtaken_items=json.dumps(dropped.tolist())))
            for m,s in [(m0,scores),(m1,blend)]:
                r=positive_ranks(s)[order];result[m].append(r)
                # Stable ranking: positives last on ties, negatives by item index.
                tie=np.broadcast_to(cands,cands.shape).copy();tie[:,0]=ni+1;ix=np.lexsort((tie,-s),axis=1)[:,:10];top=np.take_along_axis(cands,ix,axis=1);pd.DataFrame({'u':users,'pos_i':cands[:,0],'top10': [json.dumps(x.tolist()) for x in top]}).to_csv(out/f'{m}_seed{seed}_top10.csv',index=False)
                unique=np.unique(top);tail=(pop>=1)&(pop<=5);exposure.append(dict(method=m,seed=seed,catalog_coverage=len(unique)/ni,long_tail_slot_share=float(tail[top].mean()),long_tail_catalog_coverage=float(tail[unique].sum()/max(tail.sum(),1)),mean_train_pop=float(pop[top].mean())))
    pd.DataFrame(exposure).to_csv(out/'exposure.csv',index=False);pd.DataFrame(displacement).to_csv(out/'popularity_displacement.csv',index=False)
    r={m:np.column_stack(a) for m,a in result.items()};d=(ndcg(r['D_Tags_pop'])-ndcg(r['C_ID_pop'])-ndcg(r['B_Tags'])+ndcg(r['A_ID'])).mean(axis=1);lo,hi=bootstrap(d);(out/'interaction.json').write_text(json.dumps({'metric':'NDCG@10','n':len(d),'delta':float(d.mean()),'ci_low':lo,'ci_high':hi,'fixed_lr':.025,'fixed_epochs':35,'status':'post-hoc confirmatory evidence unavailable; exploratory fixed-budget contrast'},indent=2));return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('analysis/sections_7_2_8_2/results'));ap.add_argument('--metadata',action='store_true');ap.add_argument('--factorial',action='store_true');a=ap.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    keys,ranks=load_existing();keys['pop_bucket']=pd.cut(keys.pos_train_pop,[0,2,5,20,np.inf],labels=['1–2','3–5','6–20','21+']).astype(str)
    if a.metadata or a.factorial:keys,tr,recipes=metadata(keys)
    case=analyze(keys,ranks,out/'existing',[('Hybrid','MostPop'),('Hybrid','ID'),('Hybrid','Tags'),('Tags','ID'),('Tags','MostPop')])
    if a.metadata or a.factorial:enrich_cases(case,tr,recipes,out/'existing')
    if a.factorial:
        rr=factorial(keys,out/'factorial');cc=analyze(keys,rr,out/'factorial',[('B_Tags','A_ID'),('D_Tags_pop','C_ID_pop'),('C_ID_pop','A_ID'),('D_Tags_pop','B_Tags')]);enrich_cases(cc,tr,recipes,out/'factorial')
    paths=list(BASE.rglob('*test*ranks.csv'))+[BASE/'mostpop/ranks.csv'];manifest={'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'seeds':SEEDS,'bootstrap_seed':42,'bootstrap_resamples':10000,'test_tuned':False,'analysis_status':'post-hoc exploratory on previously evaluated test set','python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'rank_input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}};(out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('Outputs:',out)
if __name__=='__main__':main()
