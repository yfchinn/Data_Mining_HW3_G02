"""Run B1 ID-only, B2 raw ingredients, and Main standardized ingredients on (5,2)-core.

By design ONLY validation is evaluated. No test peeking; same split/candidates/seeds.
Default data and output paths are relative to the repository root.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parent


def run(cmd):
    print('\n$ ' + ' '.join(map(str,cmd)), flush=True)
    subprocess.run(list(map(str,cmd)),check=True)


def check_file(p):
    if not p.exists() or p.stat().st_size < 1024:
        raise FileNotFoundError(f'{p} is missing or is a Git LFS pointer. Run git lfs pull or download actual Food.com dataset.')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--skip-prep',action='store_true')
    ap.add_argument('--raw-dir',type=Path,default=REPO_ROOT/'data')
    ap.add_argument('--clean-dir',type=Path,default=REPO_ROOT/'data/processed_item2')
    ap.add_argument('--split-dir',type=Path,default=REPO_ROOT/'data/processed_sec4_item2')
    ap.add_argument('--out-dir',type=Path,default=REPO_ROOT/'outputs/lightfm_three_item2')
    ap.add_argument('--min-ingr-freq',type=int,default=5)
    ap.add_argument('--seeds',type=int,nargs='+',default=[42])
    ap.add_argument('--max-epochs',type=int,default=50)
    ap.add_argument('--eval-every',type=int,default=5)
    ap.add_argument('--patience',type=int,default=2)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--no-components',type=int,default=64)
    ap.add_argument('--learning-rate',type=float,default=.05)
    ap.add_argument('--loss',default='warp')
    ap.add_argument('--normalize',action='store_true')
    args=ap.parse_args()
    py=sys.executable
    if not args.skip_prep:
        check_file(args.raw_dir/'RAW_recipes.csv')
        check_file(args.raw_dir/'RAW_interactions.csv')
        check_file(args.raw_dir/'ingr_map.pkl')
        run([py,REPO_ROOT/'clean_data.py','--raw-recipes',args.raw_dir/'RAW_recipes.csv',
             '--raw-interactions',args.raw_dir/'RAW_interactions.csv',
             '--min-user-inter',5,'--min-item-inter',2,'--output-dir',args.clean_dir])
        run([py,REPO_ROOT/'process_data.py','--clean-dir',args.clean_dir,'--out-dir',args.split_dir,
             '--raw-interactions',args.raw_dir/'RAW_interactions.csv','--min-ingr-freq',args.min_ingr_freq,
             '--n-neg',100,'--seed',42])
    for p in (args.clean_dir/'recipes_clean.csv',args.split_dir/'train.csv',
              args.split_dir/'id_maps.json',args.split_dir/'valid_negatives.jsonl'):
        check_file(p)
    check_file(args.raw_dir/'ingr_map.pkl')
    run([py,EXPERIMENT_DIR/'build_ingredient_features.py','--clean-dir',args.clean_dir,
         '--split-dir',args.split_dir,'--map-file',args.raw_dir/'ingr_map.pkl',
         '--min-ingr-freq',args.min_ingr_freq])
    args.out_dir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in args.seeds:
        for variant in ('id_only','raw','standardized'):
            tag=f'item2_{variant}_seed{seed}'
            cmd=[py,EXPERIMENT_DIR/'train_lightfm_three.py','--data-dir',args.split_dir,'--out-dir',args.out_dir,
                 '--tag',tag,'--variant',variant,'--seed',seed,'--loss',args.loss,
                 '--max-epochs',args.max_epochs,'--eval-every',args.eval_every,
                 '--patience',args.patience,'--threads',args.threads,
                 '--no-components',args.no_components,'--learning-rate',args.learning_rate]
            if args.normalize:cmd.append('--normalize')
            run(cmd)
            result=json.loads((args.out_dir/f'{tag}.json').read_text())
            rows.append({'variant':variant,'seed':seed,'best_epoch':result['best_epoch'],
                         **result['valid'],'train_sec':result['cost']['train_seconds_total'],
                         **{f'NDCG@10[pop={k}]':v['NDCG@10'] for k,v in result['valid_by_item_popularity'].items()}})
            pd.DataFrame(rows).to_csv(args.out_dir/'compare_item2_three_methods.csv',index=False)
    df=pd.DataFrame(rows)
    print('\n=== (5,2)-core VALIDATION (test untouched) ===')
    print(df.to_string(index=False))
    if len(args.seeds)>1:
        summary=df.groupby('variant').agg({k:['mean','std'] for k in ('HR@10','NDCG@10','MRR','Coverage@10')})
        summary.to_csv(args.out_dir/'compare_item2_mean_std.csv')
        print(summary)

if __name__=='__main__': main()
