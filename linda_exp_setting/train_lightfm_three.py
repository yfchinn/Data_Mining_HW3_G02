"""
LightFM 訓練 + validation 評估（HW3 G02，§5 Method / §6 Experimental Setup）

用 validation set 選最佳 epoch；指定 --evaluate-test 時再用該模型評估 test set。

用法（在 repo 根目錄執行）：
  # 主方法：食譜 ID + 食材
  python train_lightfm.py --data-dir data/processed_sec4 --variant full
  # Baseline B1（Same model, without our processing）：只有食譜 ID
  python train_lightfm.py --data-dir data/processed_sec4 --variant id_only

輸入（process_data.py 的輸出）：
  train.csv, valid_negatives.jsonl, id_maps.json, lightfm_item_features.npz
輸出（--out-dir，預設 outputs/lightfm）：
  <tag>.json            設定、最佳 epoch、validation 指標、冷門程度分層結果、耗時
  <tag>_valid_ranks.csv 每位使用者正解的排名（給 bootstrap / 案例分析用）
  <tag>_test_ranks.csv  指定 --evaluate-test 時的逐題排名
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

K = 10
# 依「正解食譜在 train 中的正向互動數」分層，用來看冷門食譜上的差異
POP_BUCKETS = [(0, 0, "0 (unseen)"), (1, 2, "1-2"), (3, 5, "3-5"),
               (6, 20, "6-20"), (21, 10**9, "21+")]


# ---------------------------------------------------------------- data
def load_data(d: Path, variant: str, user_profile: str | None = None):
    maps = json.load(open(d / "id_maps.json", encoding="utf-8"))
    n_users = len(maps["user_id_to_index"])
    n_items = len(maps["recipe_id_to_index"])
    columns = ["u", "i"] if user_profile is None else ["u", "i", "date", "recipe_id"]
    train = pd.read_csv(d / "train.csv", usecols=columns)
    history = None
    if user_profile is not None:
        train = train.sort_values(["u", "date", "recipe_id"])
        groups = train.groupby("u")
        is_history = groups.cumcount() < groups["i"].transform("size") // 2
        history, train = train.loc[is_history], train.loc[~is_history]
    inter = sp.coo_matrix(
        (np.ones(len(train), dtype=np.float32), (train["u"].values, train["i"].values)),
        shape=(n_users, n_items))
    item_feat = None if variant == "id_only" else sp.load_npz(
        d / f"lightfm_item_features_{variant}.npz").tocsr()
    assert item_feat is None or item_feat.shape[0] == n_items, "特徵矩陣列數和食譜數不一致"
    return train, inter, item_feat, n_users, n_items, history


def build_user_features(history, item_features, n_users, n_items):
    """Use identity plus normalized tag counts from the earlier interactions."""
    history_interactions = sp.csr_matrix(
        (np.ones(len(history), dtype=np.float32), (history["u"], history["i"])),
        shape=(n_users, n_items),
    )
    tag_counts = history_interactions @ item_features[:, n_items:]
    totals = np.asarray(tag_counts.sum(axis=1)).ravel()
    tag_weights = sp.diags(1.0 / np.maximum(totals, 1.0)) @ tag_counts
    return sp.hstack((sp.eye(n_users, dtype=np.float32), tag_weights),
                     format="csr", dtype=np.float32)


def build_item_features(item_feat, variant: str, normalize: bool, group_alpha: float | None = None):
    """混合模型的特徵為 [ID | 其他食譜特徵]；id_only 使用 LightFM 的 identity。"""
    if variant == "id_only":
        return None
    X = item_feat.astype(np.float32)
    if group_alpha is not None:
        n_items = X.shape[0]
        item_ids = X[:, :n_items]
        side_features = X[:, n_items:].tocsr()
        counts = np.diff(side_features.indptr)
        scales = group_alpha / np.maximum(counts, 1)
        side_features.data *= np.repeat(scales, counts)
        side_features.eliminate_zeros()
        return sp.hstack((item_ids, side_features), format="csr", dtype=np.float32)
    if normalize:  # 每列總和 = 1（LightFM 官方 Dataset 的預設做法）
        row_sum = np.asarray(X.sum(axis=1)).ravel()
        row_sum[row_sum == 0] = 1.0
        X = sp.diags(1.0 / row_sum) @ X
    return sp.csr_matrix(X, dtype=np.float32)


def load_candidates(path: Path):
    users, cands = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            users.append(r["u"])
            cands.append([r["pos_i"]] + list(r["neg_i"]))  # 第 0 欄 = 正解
    return np.asarray(users, dtype=np.int32), np.asarray(cands, dtype=np.int32)


# ---------------------------------------------------------------- eval
def score_candidates(model, users, cands, item_features, threads, user_features=None):
    n, c = cands.shape
    s = model.predict(np.repeat(users, c), cands.ravel(),
                      item_features=item_features, user_features=user_features, num_threads=threads)
    return np.asarray(s).reshape(n, c)


def positive_ranks(scores):
    """正解的名次（1 = 第一名）。同分時算輸（保守），避免給全部同分的模型高分。"""
    return 1 + (scores[:, 1:] >= scores[:, :1]).sum(axis=1)


def blend_popularity(scores, candidates, train_pop, weight):
    """Blend per-query z-scores of LightFM and log training popularity."""
    def standardize(values):
        values = np.asarray(values, dtype=np.float64)
        centered = values - values.mean(axis=1, keepdims=True)
        scale = values.std(axis=1, keepdims=True)
        return np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 0)

    return ((1 - weight) * standardize(scores)
            + weight * standardize(np.log1p(train_pop[candidates])))


def summarize(ranks, k=K):
    ranks = np.asarray(ranks, dtype=float)
    hit = ranks <= k
    return {
        f"HR@{k}": round(float(hit.mean()), 4),
        f"NDCG@{k}": round(float(np.where(hit, 1.0 / np.log2(ranks + 1), 0.0).mean()), 4),
        "MRR": round(float((1.0 / ranks).mean()), 4),
        "n": int(len(ranks)),
    }


def topk_coverage(scores, cands, n_items, k=K):
    top = np.argsort(-scores, axis=1)[:, :k]
    rec = np.take_along_axis(cands, top, axis=1)
    return round(len(np.unique(rec)) / n_items, 4)


def slice_by_popularity(ranks, pos_items, train_pop):
    pop = train_pop[pos_items]
    out = {}
    for lo, hi, name in POP_BUCKETS:
        m = (pop >= lo) & (pop <= hi)
        if m.any():
            out[name] = summarize(ranks[m])
    return out


def save_ranks(path, users, candidates, ranks, train_pop):
    positive_items = candidates[:, 0]
    pd.DataFrame({
        "u": users, "pos_i": positive_items, "rank": ranks,
        "pos_train_pop": train_pop[positive_items],
    }).to_csv(path, index=False)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed_sec4"))
    ap.add_argument("--variant", choices=["raw", "standardized", "tags", "tags_metadata", "id_only"],
                    default="standardized")
    ap.add_argument("--user-profile", choices=["id_only", "history_tags"],
                    help="前半訓練互動建歷史、後半訓練。指定使用者只用 ID 或加上歷史 tags")
    ap.add_argument("--tag", default=None, help="輸出檔名；預設 <data-dir 名稱>_<variant>")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/lightfm"))
    ap.add_argument("--loss", choices=["warp", "bpr", "logistic", "warp-kos"], default="warp")
    ap.add_argument("--no-components", type=int, default=64)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--item-alpha", type=float, default=0.0)
    ap.add_argument("--user-alpha", type=float, default=0.0)
    weights = ap.add_mutually_exclusive_group()
    weights.add_argument("--normalize", action="store_true", help="特徵每列正規化成總和 1")
    weights.add_argument("--group-alpha", type=float, help="ID 權重固定為 1，其他食譜特徵總權重為 alpha")
    ap.add_argument("--max-epochs", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=2, help="連續幾次評估沒進步就停止")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--popularity-weight", type=float, default=0.0,
                    help="最佳 epoch 選定後，混入標準化熱門度的權重（0 到 1）")
    ap.add_argument("--select-on-blend", action="store_true",
                    help="以混合熱門度後的 validation NDCG@10 選最佳 epoch")
    ap.add_argument("--evaluate-test", action="store_true", help="用 validation 選出的模型評估測試集")
    args = ap.parse_args()
    if not 0 <= args.popularity_weight <= 1:
        ap.error("--popularity-weight must be between 0 and 1")
    if args.select_on_blend and args.popularity_weight == 0:
        ap.error("--select-on-blend requires a positive --popularity-weight")
    if args.user_profile is not None and args.variant != "tags":
        ap.error("--user-profile requires --variant tags")
    if args.group_alpha is not None and (not np.isfinite(args.group_alpha) or args.group_alpha < 0):
        ap.error("--group-alpha must be finite and non-negative")

    from lightfm import LightFM  # 放在這裡，沒裝 lightfm 時 --help 仍可用

    tag = args.tag or f"{args.data_dir.name}_{args.variant}"
    if args.user_profile is not None and args.tag is None:
        tag += f"_users_{args.user_profile}"
    if args.popularity_weight and args.tag is None:
        tag += f"_pop{args.popularity_weight:g}"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train, inter, item_feat_raw, n_users, n_items, user_history = load_data(
        args.data_dir, args.variant, args.user_profile
    )
    X = build_item_features(item_feat_raw, args.variant, args.normalize, args.group_alpha)
    U = None
    if args.user_profile == "history_tags":
        U = build_user_features(user_history, item_feat_raw, n_users, n_items)
    v_users, v_cands = load_candidates(args.data_dir / "valid_negatives.jsonl")
    assert len(v_cands) and v_cands.shape[1] == 101, "Expected 1 positive + 100 shared negative candidates per validation user"
    assert v_cands.max() < n_items and v_cands.min() >= 0
    assert v_users.max() < n_users and v_users.min() >= 0
    train_pop = np.bincount(train["i"].values, minlength=n_items)
    feat_desc = "identity (ID only)" if X is None else f"{X.shape[1]:,}"
    print(f"[{tag}] users={n_users:,} items={n_items:,} train={len(train):,} "
          f"valid={len(v_users):,} features={feat_desc}")

    model = LightFM(no_components=args.no_components, loss=args.loss,
                    learning_rate=args.learning_rate, item_alpha=args.item_alpha,
                    user_alpha=args.user_alpha, random_state=args.seed)

    best = {"ndcg": -1.0, "epoch": 0, "model": None}
    history, bad, train_sec = [], 0, 0.0
    for epoch in range(1, args.max_epochs + 1):
        t0 = time.time()
        model.fit_partial(inter, item_features=X, user_features=U, epochs=1, num_threads=args.threads)
        train_sec += time.time() - t0
        if epoch % args.eval_every and epoch != args.max_epochs:
            continue
        epoch_scores = score_candidates(model, v_users, v_cands, X, args.threads, U)
        if args.select_on_blend:
            epoch_scores = blend_popularity(epoch_scores, v_cands, train_pop, args.popularity_weight)
        ranks = positive_ranks(epoch_scores)
        m = summarize(ranks)
        history.append({"epoch": epoch, **m})
        print(f"  epoch {epoch:3d}  HR@10={m['HR@10']:.4f}  NDCG@10={m['NDCG@10']:.4f}  "
              f"MRR={m['MRR']:.4f}  ({train_sec:.0f}s)")
        if m[f"NDCG@{K}"] > best["ndcg"]:
            best = {"ndcg": m[f"NDCG@{K}"], "epoch": epoch, "model": copy.deepcopy(model)}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print("  early stop")
                break

    # 用最佳 epoch 的模型重新評估並記錄細節
    model = best["model"]
    t0 = time.time()
    scores = score_candidates(model, v_users, v_cands, X, args.threads, U)
    infer_sec = time.time() - t0
    if args.popularity_weight:
        valid_ranks_lightfm = positive_ranks(scores)
        lightfm_only = {
            "epoch": best["epoch"],
            **summarize(valid_ranks_lightfm),
            f"Coverage@{K}": topk_coverage(scores, v_cands, n_items),
        }
        save_ranks(args.out_dir / f"{tag}_valid_lightfm_only_ranks.csv", v_users,
                   v_cands, valid_ranks_lightfm, train_pop)
        t0 = time.time()
        scores = blend_popularity(scores, v_cands, train_pop, args.popularity_weight)
        infer_sec += time.time() - t0
    ranks = positive_ranks(scores)

    result = {
        "tag": tag,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "data": {"users": n_users, "items": n_items, "train_interactions": int(len(train)),
                 "valid_users": int(len(v_users)), "candidates_per_user": int(v_cands.shape[1]),
                 "n_item_features": None if X is None else int(X.shape[1])},
        "best_epoch": best["epoch"],
        "valid": {**summarize(ranks), f"Coverage@{K}": topk_coverage(scores, v_cands, n_items)},
        "valid_by_item_popularity": slice_by_popularity(ranks, v_cands[:, 0], train_pop),
        "cost": {"train_seconds_total": round(train_sec, 1),
                 "inference_ms_per_user": round(infer_sec / len(v_users) * 1000, 3)},
        "history": history,
    }
    if user_history is not None:
        history_size = np.bincount(user_history["u"], minlength=n_users)
        short_history = (history_size[v_users] >= 1) & (history_size[v_users] <= 2)
        result["data"]["profile_interactions"] = len(user_history)
        result["data"]["n_user_features"] = n_users if U is None else U.shape[1]
        if short_history.any():
            result["valid_history_1_to_2"] = summarize(ranks[short_history])
    if args.popularity_weight:
        result["valid_lightfm_only"] = lightfm_only
    if args.evaluate_test:
        test_users, test_cands = load_candidates(args.data_dir / "test_negatives.jsonl")
        assert len(test_cands) and test_cands.shape[1] == 101, "Expected 1 positive + 100 negative candidates per test user"
        assert test_cands.max() < n_items and test_cands.min() >= 0
        assert test_users.max() < n_users and test_users.min() >= 0
        test_scores = score_candidates(model, test_users, test_cands, X, args.threads, U)
        if args.popularity_weight:
            test_ranks_lightfm = positive_ranks(test_scores)
            result["test_lightfm_only"] = {
                **summarize(test_ranks_lightfm),
                f"Coverage@{K}": topk_coverage(test_scores, test_cands, n_items),
            }
            save_ranks(args.out_dir / f"{tag}_test_lightfm_only_ranks.csv", test_users,
                       test_cands, test_ranks_lightfm, train_pop)
            test_scores = blend_popularity(test_scores, test_cands, train_pop, args.popularity_weight)
        test_ranks = positive_ranks(test_scores)
        result["test"] = {
            **summarize(test_ranks),
            f"Coverage@{K}": topk_coverage(test_scores, test_cands, n_items),
        }
        result["test_by_item_popularity"] = slice_by_popularity(
            test_ranks, test_cands[:, 0], train_pop
        )
        save_ranks(args.out_dir / f"{tag}_test_ranks.csv", test_users, test_cands, test_ranks, train_pop)
        print(f"[{tag}] test at epoch {best['epoch']}: {result['test']}")

    with open(args.out_dir / f"{tag}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    save_ranks(args.out_dir / f"{tag}_valid_ranks.csv", v_users, v_cands, ranks, train_pop)

    print(f"[{tag}] best epoch {best['epoch']}: {result['valid']}")
    for name, m in result["valid_by_item_popularity"].items():
        print(f"    pos item train-pop {name:>10}: n={m['n']:6d}  HR@10={m['HR@10']:.4f}  "
              f"NDCG@10={m['NDCG@10']:.4f}")
    print(f"  saved {args.out_dir / (tag + '.json')}")


if __name__ == "__main__":
    main()
