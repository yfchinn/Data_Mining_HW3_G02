"""Build comparable LightFM item features from a fixed Food.com (5,2)-core split.

Read only existing clean recipes and recipe ID mapping; never re-split or re-sample validation.
Output ingredient or tag matrices, with optional binned recipe metadata.
"""
import argparse
import ast
import json
import pickle
import re
import unicodedata
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

RECIPE_METADATA_BINS = {
    'minutes': (15, 30, 60, 120),
    'n_steps': (5, 10, 20),
    'n_ingredients': (5, 10, 15),
}


def clean_token(x):
    x = unicodedata.normalize('NFKC', str(x)).casefold().strip()
    x = re.sub(r'\s+', ' ', x)
    return x


def standard_key(x):
    x = clean_token(x)
    x = re.sub(r"[^a-z0-9\s\-&']", ' ', x)
    return re.sub(r'\s+', ' ', x).strip()


def parse_list(s):
    try: v = ast.literal_eval(s) if isinstance(s, str) else s
    except (ValueError, SyntaxError): return []
    return list(v) if isinstance(v, (list, tuple)) else []


def load_map(path):
    """Support Food.com PP_recipes ingr_map.pkl DataFrame or string->string dict."""
    if not path or not path.exists():
        raise FileNotFoundError('Main method requires actual data/ingr_map.pkl; refuse to silently downgrade to raw features')
    obj = pd.read_pickle(path)  # use only trusted local Food.com file
    mappings, conflicts = {}, 0
    if isinstance(obj, pd.DataFrame):
        columns = set(obj.columns)
        key_col = next((c for c in ('raw_ingr','raw_ingredient','ingredient','name') if c in columns), None)
        val_col = next((c for c in ('replaced','processed','standardized','canonical') if c in columns), None)
        if key_col is None or val_col is None:
            raise ValueError(f'Unrecognized ingr_map DataFrame columns: {sorted(columns)}')
        pairs = zip(obj[key_col], obj[val_col])
    elif isinstance(obj, dict):
        pairs = obj.items()
    else:
        raise ValueError(f'Unrecognized ingr_map pickle type: {type(obj).__name__}')
    for raw, canon in pairs:
        if pd.isna(raw) or pd.isna(canon):continue
        key, value = standard_key(raw), standard_key(canon)
        if not key or not value: continue
        if key in mappings and mappings[key] != value:
            conflicts += 1
            continue
        mappings[key] = value
    return mappings, conflicts


def feature_matrix(recipes, rid_to_index, mode, mapping, min_freq):
    n_items = len(rid_to_index)
    feature_lists = [None] * n_items
    column = 'tags' if mode == 'tags' else 'ingredients'
    mapped = unmapped = 0
    for row in recipes.itertuples(index=False):
        rid = str(int(row.id))
        if rid not in rid_to_index:continue
        idx = int(rid_to_index[rid])
        parsed = parse_list(getattr(row, column))
        vals = []
        for ingredient in parsed:
            raw = clean_token(ingredient)
            if not raw: continue
            if mode in ('raw', 'tags'):
                vals.append(raw)
            else:
                key = standard_key(raw)
                if key in mapping:
                    vals.append(mapping[key]); mapped += 1
                else:
                    vals.append(key); unmapped += 1
        feature_lists[idx] = sorted(set(v for v in vals if v))
    if any(v is None for v in feature_lists):
        raise ValueError('Every ID-mapped recipe must have a matching row in recipes_clean.csv')
    counts = Counter(x for values in feature_lists for x in values)
    vocab = sorted(x for x, count in counts.items() if count >= min_freq)
    vindex = {x: j for j,x in enumerate(vocab)}
    row_ids = list(range(n_items))
    col_ids = list(range(n_items))
    empty_count = 0
    for item_id, values in enumerate(feature_lists):
        keep = [x for x in values if x in vindex]
        empty_count += not bool(keep)
        row_ids.extend([item_id] * len(keep))
        col_ids.extend(n_items + vindex[x] for x in keep)
    X = sparse.coo_matrix((np.ones(len(row_ids), np.float32), (row_ids, col_ids)),
                          shape=(n_items,n_items+len(vocab)), dtype=np.float32).tocsr()
    X.sum_duplicates(); X.sort_indices()
    audit = {'mode':mode,'n_items':n_items,f'n_{column}_before_frequency_filter':len(counts),
             f'n_{column}_after_frequency_filter':len(vocab),'n_empty_after_filter':empty_count,
             'n_mapping_hits':mapped,'n_mapping_misses':unmapped,'matrix_shape':list(X.shape),
             'nnz':int(X.nnz),
             'min_tag_frequency' if mode == 'tags' else 'min_ingredient_frequency':min_freq}
    return X, vocab, audit


def build_metadata_features(recipes, rid_to_index):
    """Add one active interval feature per numerical field and recipe."""
    item_indices = recipes['id'].astype(str).map(rid_to_index)
    included = item_indices.notna()
    rows = item_indices[included].to_numpy(dtype=np.int64)
    if len(rows) != len(rid_to_index) or len(np.unique(rows)) != len(rows):
        raise ValueError('Expected exactly one metadata row per mapped recipe')

    blocks = []
    audit = {}
    for field, upper_bounds in RECIPE_METADATA_BINS.items():
        values = pd.to_numeric(recipes.loc[included, field], errors='coerce').to_numpy(dtype=float)
        valid = np.isfinite(values) & (values >= 0)
        bucket = np.searchsorted(upper_bounds, values, side='left')
        bucket[~valid] = len(upper_bounds) + 1
        column_count = len(upper_bounds) + 2  # includes overflow and missing
        blocks.append(sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, bucket)),
            shape=(len(rid_to_index), column_count),
        ))
        audit[field] = {
            'inclusive_upper_bounds': upper_bounds,
            'bucket_counts_including_overflow_and_missing': np.bincount(
                bucket, minlength=column_count
            ).tolist(),
        }
    return sparse.hstack(blocks, format='csr'), audit


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--clean-dir', type=Path, default=Path('data/processed_item2'))
    a.add_argument('--split-dir', type=Path, default=Path('data/processed_sec4_item2'))
    a.add_argument('--map-file', type=Path, default=Path('data/ingr_map.pkl'))
    a.add_argument('--min-ingr-freq', type=int, default=5)
    modes = a.add_mutually_exclusive_group()
    modes.add_argument('--tags-only', action='store_true', help='Build only the ID + tags matrix')
    modes.add_argument('--tags-with-metadata', action='store_true',
                       help='Build the ID + tags + binned recipe metadata matrix')
    a.add_argument('--min-tag-freq', type=int, default=5)
    args = a.parse_args()
    with (args.split_dir/'id_maps.json').open() as f: ids = json.load(f)['recipe_id_to_index']
    if args.tags_only or args.tags_with_metadata:
        if args.min_tag_freq < 1:
            a.error('--min-tag-freq must be positive')
        columns = ['id', 'tags']
        if args.tags_with_metadata:
            columns.extend(RECIPE_METADATA_BINS)
        recipes = pd.read_csv(args.clean_dir/'recipes_clean.csv', usecols=columns)
        X, vocab, audit = feature_matrix(recipes, ids, 'tags', {}, args.min_tag_freq)
        variant = 'tags'
        artifact_prefix = 'tag'
        if args.tags_with_metadata:
            metadata, metadata_audit = build_metadata_features(recipes, ids)
            X = sparse.hstack((X, metadata), format='csr')
            variant = 'tags_metadata'
            artifact_prefix = 'tag_metadata'
            audit.update(mode=variant, matrix_shape=list(X.shape), nnz=int(X.nnz),
                         n_metadata_features=metadata.shape[1], metadata=metadata_audit)
        sparse.save_npz(args.split_dir/f'lightfm_item_features_{variant}.npz', X)
        (args.split_dir/f'{artifact_prefix}_vocab.json').write_text(
            json.dumps(vocab, ensure_ascii=False), encoding='utf-8'
        )
        audit_json = json.dumps(audit, indent=2, ensure_ascii=False)
        (args.split_dir/f'{artifact_prefix}_features_audit.json').write_text(
            audit_json + '\n', encoding='utf-8'
        )
        print(audit_json)
        return
    recipes = pd.read_csv(args.clean_dir/'recipes_clean.csv', usecols=['id','ingredients'])
    mapping, conflicts = load_map(args.map_file)
    audits = {}
    for mode in ('raw','standardized'):
        X,vocab,audit=feature_matrix(recipes,ids,mode,mapping,args.min_ingr_freq)
        sparse.save_npz(args.split_dir/f'lightfm_item_features_{mode}.npz',X)
        (args.split_dir/f'ingredient_vocab_{mode}.json').write_text(json.dumps(vocab,ensure_ascii=False),encoding='utf-8')
        audits[mode]=audit
    audits['ingredient_map']={'source':str(args.map_file),'entries':len(mapping),'conflicting_keys':conflicts}
    # A genuine standardization effect must actually alter at least some ingredient mappings.
    audits['comparison']={'changed_vocabulary':audits['raw']['n_ingredients_before_frequency_filter']!=audits['standardized']['n_ingredients_before_frequency_filter'],
                          'changed_feature_matrix_size':audits['raw']['matrix_shape']!=audits['standardized']['matrix_shape']}
    (args.split_dir/'ingredient_features_audit.json').write_text(json.dumps(audits,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(audits,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
