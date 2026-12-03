"""HW3 post-hoc follow-up. Run from repository root. Independent output directories.
python -u analysis/sections_7_2_8_2/hw3_followup.py --job ranks|replay|controls
Optional --raw-candidates downloads nothing; requires hydrated RAW_interactions.csv.
"""
import argparse, json, sys, hashlib, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata
from scipy.special import xlogy
from scipy.linalg import pinv
import os
os.environ["MPLBACKEND"] = "Agg"
from analyze import P, BASE, SEEDS, KEY, load_existing, metadata, bootstrap, ndcg
sys.path.insert(0,str(Path.cwd()/'linda_exp_setting'))
from train_lightfm_three import load_data, build_item_features, load_candidates, score_candidates, positive_ranks, blend_popularity
OUT=Path('analysis/sections_7_2_8_2/results/followup')

def save(rows,path): pd.DataFrame(rows).to_csv(path,index=False)
def js(x): return json.dumps(x,ensure_ascii=False)
def normalize(X):
    norm=np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel());return sp.diags(1/np.maximum(norm,1e-12))@X

def paired_cos(profile,item,u,i,chunk=10000):
    return np.concatenate([np.asarray(profile[u[j:j+chunk]].multiply(item[i[j:j+chunk]]).sum(axis=1)).ravel() for j in range(0,len(u),chunk)])

def context():
    keys,ranks=load_existing(); keys,tr,rec=metadata(keys); nu=int(tr.u.max()+1); ni=len(rec)
    tag=sp.load_npz(P/'lightfm_item_features_tags.npz').tocsr()[:,ni:].astype(float);tag.data[:]=1
    idf=np.log((1+ni)/(1+np.asarray(tag.sum(axis=0)).ravel()))+1
    item=normalize(tag.multiply(idf).tocsr()).tocsr()
    counts=sp.csr_matrix((np.ones(len(tr)),(tr.u,tr.i)),shape=(nu,ni))
    profile=normalize(counts@item).tocsr(); pc=counts@tag; total=np.asarray(pc.sum(axis=1)).ravel(); probs=sp.diags(1/np.maximum(total,1))@pc; ent=probs.copy();ent.data=-xlogy(ent.data,ent.data);entropy=np.asarray(ent.sum(axis=1)).ravel()
    pop=np.bincount(tr.i,minlength=ni); u,c=load_candidates(P/'test_negatives.jsonl');idx=pd.MultiIndex.from_arrays([u,c[:,0]]); order=pd.Series(np.arange(len(u)),index=idx).loc[pd.MultiIndex.from_frame(keys[KEY])].to_numpy();u,c=u[order],c[order]
    sim=np.asarray(profile[u].multiply(item[c[:,0]]).sum(axis=1)).ravel(); cs=paired_cos(profile,item,np.repeat(u,c.shape[1]),c.ravel()).reshape(c.shape)
    keys['tfidf_cosine']=sim;keys['relative_similarity_percentile']=(cs[:,1:]<cs[:,:1]).mean(axis=1)+.5*(cs[:,1:]==cs[:,:1]).mean(axis=1);keys['preference_entropy']=entropy[u];keys['candidate_mean_logpop']=np.log1p(pop[c[:,1:]]).mean(axis=1)
    keys['tag_specificity']=np.asarray(tag[c[:,0]].multiply(idf).sum(axis=1)).ravel()/np.maximum(np.asarray(tag[c[:,0]].sum(axis=1)).ravel(),1)
    return keys,ranks,tr,rec,pop,item,profile

def effect(d):
    lo,hi=bootstrap(d,B=3000);return dict(n=len(d),delta=float(np.mean(d)),ci_low=lo,ci_high=hi)

def ranks_job(out):
    keys,ranks,tr,rec,pop,item,profile=context(); deltas={f'{a}_minus_{b}':(ndcg(ranks[a])-ndcg(ranks[b])).mean(axis=1) for a,b in [('Hybrid','MostPop'),('Hybrid','Tags'),('Tags','ID')]};rows=[];contrib=[];reg=[]
    for name,d in deltas.items():
        keys[name]=d
        for (p,h),g in keys.groupby(['pop_bucket','history_bucket'],observed=True):
            ix=g.index.to_numpy();rows.append(dict(contrast=name,pop_bucket=p,history_bucket=h,**effect(d[ix])))
        for p,g in keys.groupby('pop_bucket',observed=True):
            ix=g.index.to_numpy();contrib.append(dict(contrast=name,pop_bucket=p,weight=len(ix)/len(d),contribution=d[ix].sum()/len(d),**effect(d[ix])))
        for col in ['tfidf_cosine','relative_similarity_percentile','preference_entropy','tag_specificity']:
            bins=pd.qcut(keys[col],4,duplicates='drop');
            for label,g in keys.groupby(bins,observed=True):rows.append(dict(contrast=name,pop_bucket='all',history_bucket='all',slice_variable=col,slice=str(label),**effect(d[g.index.to_numpy()])))
        # Descriptive regression, heteroskedasticity-robust HC3. Standardized covariates; not causal.
        cols=['log_pop','log_history','tfidf_cosine','relative_similarity_percentile','preference_entropy','candidate_mean_logpop','tag_specificity']; z=keys.assign(log_pop=np.log1p(keys.pos_train_pop),log_history=np.log1p(keys.history_n))[cols].to_numpy(float);z=(z-z.mean(axis=0))/np.maximum(z.std(axis=0),1e-12);X=np.column_stack([np.ones(len(z)),z,z[:,0]*z[:,2]]);names=['intercept',*cols,'log_pop_x_tfidf']; inv=pinv(X.T@X);b=inv@X.T@d;e=d-X@b;leverage=np.sum((X@inv)*X,axis=1);v=inv@(X.T@((e/np.maximum(1-leverage,1e-10))[:,None]**2*X))@inv;se=np.sqrt(np.maximum(np.diag(v),0));reg.extend(dict(contrast=name,term=t,coefficient=a,hc3_se=s,ci_low=a-1.96*s,ci_high=a+1.96*s) for t,a,s in zip(names,b,se))
    save(rows,out/'heterogeneity.csv');save(contrib,out/'contributions.csv');save(reg,out/'conditional_associations.csv');keys.to_csv(out/'query_features.csv',index=False)
    # Prespecified sample of seed-42 outcome strata, not only stable extremes.
    rng=np.random.default_rng(20261203);a=ranks['Hybrid'][:,0]<=10;b=ranks['Tags'][:,0]<=10;rows=[];hr=tr.sort_values(['u','date','i']).groupby('u')
    for name,mask in [('rescue',a&~b),('regression',~a&b),('both_hit',a&b),('both_miss',~a&~b)]:
        pool=np.flatnonzero(mask)
        for j in rng.choice(pool,min(25,len(pool)),replace=False):
            r=keys.iloc[j];hist=hr.get_group(r.u);row=r.to_dict();row.update(stratum=name,population_n=len(pool),sample_n=min(25,len(pool)),sample_weight=len(pool)/min(25,len(pool)),reason_id='',observed_mechanism='',semantic_evidence='',annotator='',confidence='',history_json=js([{'name':str(rec.loc[i,'name']),'tags':str(rec.loc[i,'tags']),'date':str(d),'rating':int(v)} for i,d,v in zip(hist.i,hist.date,hist.rating)]));
            for m,rr in ranks.items():
                for q,s in enumerate(SEEDS):row[f'{m}_rank_{s}']=int(rr[j,q])
            rows.append(row)
    save(rows,out/'annotation_sample.csv')

def fit(variant,seed,epochs,lr,shuffle=None):
    from lightfm import LightFM
    tr,inter,raw,nu,ni,_=load_data(P,variant)
    if shuffle is not None:
        raw=raw.tocsr();side=raw[:,ni:].tocsr();count=np.diff(side.indptr);pop=np.bincount(tr.i,minlength=ni);bucket=np.digitize(pop,[3,6,21]);rng=np.random.default_rng(shuffle);perm=np.arange(ni)
        for p in np.unique(bucket):
            for c in np.unique(count[bucket==p]):
                ids=np.flatnonzero((bucket==p)&(count==c));perm[ids]=rng.permutation(ids)
        raw=sp.hstack([raw[:,:ni],side[perm]],format='csr');assert np.array_equal(np.diff(raw[:,ni:].indptr),count);assert np.array_equal(np.asarray(raw[:,ni:].sum(axis=0)),np.asarray(side.sum(axis=0))); print('shuffle',shuffle,'fraction rows reassigned',np.mean(perm!=np.arange(ni)),flush=True)
    X=build_item_features(raw,variant,False,1.0 if variant=='tags' else None)
    model=LightFM(no_components=64,loss='warp',learning_rate=lr,random_state=seed)
    for e in range(epochs):
        model.fit_partial(inter,item_features=X,epochs=1,num_threads=1)
        if (e+1)%5==0 or e+1==epochs:print(variant,seed,shuffle,'epoch',e+1,'/',epochs,flush=True)
    return model,X,np.bincount(tr.i,minlength=ni)

def controls_job(out,shuffle_reps):
    # Identical fixed budget to analyze.py factorial; compare real tags and ID once factorial exists.
    u,c=load_candidates(P/'test_negatives.jsonl');v,vc=load_candidates(P/'valid_negatives.jsonl');rows=[]
    for s in SEEDS:
        for rep in range(shuffle_reps):
            sh=10000+100*s+rep; model,X,pop=fit('tags',s,35,.025,sh)
            for split,users,cands in [('valid',v,vc),('test',u,c)]:
                sc=score_candidates(model,users,cands,X,1)
                for w in [0,.25]:
                    rank=positive_ranks(sc if w==0 else blend_popularity(sc,cands,pop,w));save(dict(u=users,pos_i=cands[:,0],rank=rank,pos_train_pop=pop[cands[:,0]]),out/f'{split}_seed{s}_shuffle{sh}_w{w}.csv');rows.append(dict(split=split,model_seed=s,shuffle_seed=sh,weight=w,hr10=float((rank<=10).mean()),ndcg10=float(ndcg(rank).mean())))
            save(rows,out/'summary.csv')

def score_stats(scores,c,pop):
    g=(scores[:,1:]>scores[:,:1]).sum(axis=1);t=(scores[:,1:]==scores[:,:1]).sum(axis=1);r=1+g+t
    random_hr=np.clip((10-g)/(t+1),0,1);prefix=np.r_[0.,np.cumsum(ndcg(np.arange(1,scores.shape[1]+1)))];random_nd=(prefix[g+t+1]-prefix[g])/(t+1)
    tie=np.broadcast_to(c,c.shape).copy();tie[:,0]=pop.size+1;ix=np.lexsort((tie,-scores),axis=1)[:,:10];top=np.take_along_axis(c,ix,axis=1);uniq=np.unique(top)
    return dict(hr10=float((r<=10).mean()),ndcg10=float(ndcg(r).mean()),random_tie_hr10=float(random_hr.mean()),random_tie_ndcg10=float(random_nd.mean()),positive_first_hr10=float((g<10).mean()),item_id_tie_hr10=float(((1+g+((scores[:,1:]==scores[:,:1])&(c[:,1:]<c[:,:1])).sum(axis=1))<=10).mean()),coverage=len(uniq)/len(pop),tail_exposure=float((pop[top]<=5).mean()),mean_logpop=float(np.log1p(pop[top]).mean())),top

def replay_job(out,raw_candidates):
    keys,ranks,tr,rec,pop,item,profile=context();v,vc=load_candidates(P/'valid_negatives.jsonl');u,c=load_candidates(P/'test_negatives.jsonl');idx=pd.MultiIndex.from_arrays([u,c[:,0]]);order=pd.Series(np.arange(len(u)),index=idx).loc[pd.MultiIndex.from_frame(keys[KEY])].to_numpy();u,c=u[order],c[order];rows=[]; parity=[];disp=[];features=[];exposure=[];rob=[]
    hist_mean_by_user=tr.assign(logpop=np.log1p(pop[tr.i])).groupby('u').logpop.mean();sel_set=set()
    for a,b in [('Hybrid','MostPop'),('Hybrid','ID'),('Hybrid','Tags'),('Tags','ID'),('Tags','MostPop')]:
        ra,rb=ranks[a],ranks[b];ha,hb=ra<=10,rb<=10;dif=np.abs(ra-rb).mean(axis=1)
        for cat,mask in [('rescue',ha&~hb),('regression',~ha&hb),('both_hit',ha&hb),('both_miss',~ha&~hb)]:
            ok=mask.all(axis=1)
            if cat in ('both_hit','both_miss'):ok &= dif>=3
            ids=np.flatnonzero(ok)
            if len(ids):sel_set.update(ids[np.lexsort((keys.u.to_numpy()[ids],np.abs(dif[ids]-np.median(dif[ids]))))[:3]].tolist())
    sel=sorted(sel_set)
    for split,users,cands in [('valid',v,vc),('test',u,c)]:
        met,top=score_stats(pop[cands].astype(float),cands,pop);rows.append(dict(split=split,seed=42,method='MostPop',weight=1,**met))
    candidate_sets=make_candidate_sets(u,c,rec,pop) if raw_candidates else []
    for sidx,s in enumerate(SEEDS):
        p=BASE/('' if s==42 else f'seed{s}')/'lightfm'
        for variant,stem,m in [('id_only','temporal_item2_id_only_dim64_lr0.05','ID'),('tags','temporal_item2_tags_dim64_lr0.025_pop0.25','Tags')]:
            conf=json.loads((p/f'{stem}.json').read_text()); model,X,_=fit(variant,s,conf['best_epoch'],conf['config']['learning_rate']);
            for split,users,cands in [('valid',v,vc),('test',u,c)]:
                sc=score_candidates(model,users,cands,X,1);bl=blend_popularity(sc,cands,pop,.25);np.savez_compressed(out/f'{split}_{m}_seed{s}_scores.npz',users=users,candidates=cands,base_scores=sc,blended_scores=bl)
                if split=='test':
                    for label,ss in [(m,sc)]+([('Hybrid',bl)] if m=='Tags' else []):
                        r=positive_ranks(ss);expected=ranks[label][:,sidx];parity.append(dict(seed=s,method=label,exact_match=float((r==expected).mean()),n_different=int((r!=expected).sum()),max_rank_error=int(np.abs(r-expected).max())))
                    save(parity,out/'replay_parity.csv')
                for w in np.linspace(0,1,21):
                    ss=sc if w==0 else blend_popularity(sc,cands,pop,float(w));met,top=score_stats(ss,cands,pop);rr=positive_ranks(ss);tail=pop[cands[:,0]]<=5;met['tail_ndcg10']=float(ndcg(rr[tail]).mean());met['tail_hr10']=float((rr[tail]<=10).mean());rows.append(dict(split=split,seed=s,method=m,weight=w,**met))
                    if w in [0,.25]:
                        save(dict(u=users,pos_i=cands[:,0],top10=[js(x.tolist()) for x in top]),out/f'{split}_{m}_seed{s}_w{w}_top10.csv')
                        sim=paired_cos(profile,item,np.repeat(users,10),top.ravel()).reshape(top.shape).mean(axis=1);hist_mean=hist_mean_by_user.reindex(users).to_numpy();amp=np.log1p(pop[top]).mean(axis=1)-hist_mean
                        exposure.append(dict(split=split,method=m,seed=s,weight=w,mean_profile_similarity=float(sim.mean()),mean_pop_amplification=float(amp.mean()),median_pop_amplification=float(np.median(amp))))
                if split=='test' and variant=='tags':
                    # Score decomposition is checked numerically before writing attribution.
                    vocab=json.loads((P/'tag_vocab.json').read_text());
                    if isinstance(vocab,dict):
                        if all(isinstance(x,int) for x in vocab.values()):names={v:k for k,v in vocab.items()}
                        else:names={int(k):str(v) for k,v in vocab.items()}
                    else:names=dict(enumerate(vocab))
                    for j in sel:
                        uu=int(users[j]);target=int(cands[j,0]);d=sc[j].astype(float);z=(d-d.mean())/max(d.std(),1e-12);p0=np.log1p(pop[cands[j]]);zp=(p0-p0.mean())/max(p0.std(),1e-12);before=d[1:]>=d[0];after=bl[j,1:]>=bl[j,0];passing=np.flatnonzero(~before&after)+1
                        for k in passing:
                            ii=int(cands[j,k]);dp=z[k]-z[0];dq=zp[k]-zp[0];cross=-dp/(dq-dp) if dq!=dp else np.nan;disp.append(dict(seed=s,u=uu,pos_i=target,target_name=rec.loc[target,'name'],competitor_i=ii,competitor_name=rec.loc[ii,'name'],target_pop=int(pop[target]),competitor_pop=int(pop[ii]),personal_gap=dp,pop_gap=dq,crossing_weight=cross,target_similarity=float(profile[uu].multiply(item[target]).sum()),competitor_similarity=float(profile[uu].multiply(item[ii]).sum())))
                        # Target and top 3 overtaking competitors; additive embeddings + item bias, shared user bias.
                        competitors=list(dict.fromkeys([*passing[:3],*(np.argsort(-d[1:])[:3]+1)]))
                        for k in [0,*competitors]:
                            ii=int(cands[j,k]);f=X.getrow(ii);user=model.user_embeddings[uu];vals=f.data*(model.item_embeddings[f.indices]@user+model.item_biases[f.indices]);pred=float(vals.sum()+model.user_biases[uu]);err=abs(pred-float(d[k]));
                            if not np.isclose(pred,d[k],rtol=1e-4,atol=1e-4):raise RuntimeError(f'decomposition mismatch {err}')
                            for col,val in zip(f.indices,vals):features.append(dict(seed=s,u=uu,pos_i=target,item_i=ii,item_name=rec.loc[ii,'name'],role='target' if k==0 else ('overtaker' if k in passing else 'top_personal_competitor'),feature='recipe_identity' if col<len(pop) else names.get(int(col-len(pop)),f'tag_index_{col-len(pop)}'),contribution=float(val),shared_user_bias=float(model.user_biases[uu]),predicted_score=float(d[k]),reconstruction_error=err))
                save(rows,out/'weight_and_ties.csv');save(exposure,out/'calibration.csv');save(disp,out/'displaced_competitors.csv');save(features,out/'feature_contributions.csv')
            for protocol,cc in candidate_sets:
                ss=score_candidates(model,u,cc,X,1)
                for w in [0,.25]:
                    rr=positive_ranks(ss if w==0 else blend_popularity(ss,cc,pop,w));rob.append(dict(protocol=protocol,seed=s,method=m,weight=w,n=len(rr),hr10=float((rr<=10).mean()),ndcg10=float(ndcg(rr).mean())))
                if m=='ID' and s==42:
                    rr=positive_ranks(pop[cc]);rob.append(dict(protocol=protocol,seed=42,method='MostPop',weight=1,n=len(rr),hr10=float((rr<=10).mean()),ndcg10=float(ndcg(rr).mean())))
            if rob:save(rob,out/'candidate_robustness.csv')
    if any(x['n_different'] for x in parity):print('WARNING: reconstructed ranks differ; do not treat score-level diagnostics as exact explanations of original runs.',flush=True)

def make_candidate_sets(u,c,rec,pop):
    # Reproduce eligibility at 2012-01-01 using all pre-cutoff interactions, not only train positives.
    maps=json.loads((P/'id_maps.json').read_text());um={int(k):v for k,v in maps['user_id_to_index'].items()};im={int(k):v for k,v in maps['recipe_id_to_index'].items()};raw=pd.read_csv('data/RAW_interactions.csv',usecols=['user_id','recipe_id','date','rating']);raw['u']=raw.user_id.map(um);raw['i']=raw.recipe_id.map(im);dates=pd.to_datetime(raw.date,errors='coerce');available=pd.to_datetime(raw.recipe_id.map(rec.set_index('id').submitted),errors='coerce');raw=raw.loc[dates.ge(available)&dates.lt('2012-01-01')&raw.u.isin(u)&raw.i.notna()];blocked=raw.groupby('u').i.agg(lambda x:set(map(int,x))).to_dict(); ni=len(pop);allitems=np.arange(ni);sets=[]
    for uu,row in zip(u,c):
        if set(row)&blocked.get(uu,set()):raise ValueError('Original candidate eligibility mismatch')
    for size,seed,matched in [(100,101,False),(100,102,False),(100,103,False),(500,101,False),(1000,101,False),(100,101,True)]:
        rng=np.random.default_rng(seed);rows=[];buckets=np.digitize(pop,[3,6,21]);fallback=0
        for uu,row in zip(u,c):
            target=int(row[0]);bad=np.fromiter(blocked.get(uu,set())|{target},dtype=int);eligible=np.setdiff1d(allitems,bad,assume_unique=False)
            if matched:
                match=eligible[buckets[eligible]==buckets[target]]
                if len(match)<size:raise ValueError('Not enough popularity-matched candidates')
                eligible=match
            rows.append(np.r_[target,rng.choice(eligible,size,replace=False)])
        sets.append((f'{"popmatched" if matched else "uniform"}_{size}_seed{seed}',np.asarray(rows,dtype=np.int32)))
    return sets

def sha256_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--job',choices=['ranks','replay','controls'],required=True);ap.add_argument('--shuffle-reps',type=int,default=1);ap.add_argument('--raw-candidates',action='store_true');a=ap.parse_args();out=OUT/a.job;out.mkdir(parents=True,exist_ok=True)
    if a.job=='ranks':ranks_job(out)
    elif a.job=='controls':controls_job(out,a.shuffle_reps)
    else:replay_job(out,a.raw_candidates)
    import scipy
    files=[P/x for x in ['train.csv','recipes_clean.csv','id_maps.json','lightfm_item_features_tags.npz','valid_negatives.jsonl','test_negatives.jsonl']]
    if a.raw_candidates:files.append(Path('data/RAW_interactions.csv'))
    (out/'manifest.json').write_text(json.dumps({'job':vars(a),'status':'exploratory post-hoc; no test-based selection','python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'input_sha256':{str(f):sha256_file(f) for f in files}},indent=2));print('DONE',out,flush=True)
if __name__=='__main__':main()
