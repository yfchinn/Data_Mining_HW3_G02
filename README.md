# Data Mining HW3 G02 · Food.com 食譜推薦

根據使用者過去給高分的食譜，預測下一道可能喜歡的食譜。比較 LightFM 的食材、標籤與食譜數值特徵，也測試用喜好歷史的標籤表示使用者。MostPop 衡量只按熱門度推薦的表現。

## 資料與評估

資料來自 [Food.com Recipes and Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions)。`data/RAW_recipes.csv` 包含食材、標籤、發布日期和烹調資訊，`data/RAW_interactions.csv` 包含評分、日期和評論。主要實驗使用 `data/processed_sec4_item2/`，由評分 ≥ 4 的正向互動與使用者至少 5 筆、食譜至少 2 筆的篩選條件產生。共有 **19,347 位使用者、110,021 道食譜**。[資料統計](data/processed_sec4_item2/process_stats.json)

每位使用者依日期排序，最後一筆正向互動作 test，倒數第二筆作 validation，其餘 **662,241 筆**用於訓練。同日依食譜 ID 排序。Validation 與 test 各有 **19,347 題**，每題包含 **1 道正例與 100 道固定抽樣候選**。所有 LightFM 設定共用候選集，以 validation NDCG@10 選最佳 epoch。

- **HR@10** 是正例進入前十名的比例。**NDCG@10** 對排得更前面的正例給較高分。**Coverage@10** 是所有 Top‑10 推薦涵蓋的不同食譜占完整目錄的比例。
- 目前是逐使用者切分。現有候選檔使用完整互動紀錄排除曾互動的食譜，且未按每題日期限制發布時間。報告應將結果描述為現有抽樣候選上的離線評估。

### 全域時間切分（新版）

新版資料在 `data/processed_temporal_item2/`。兩個評估窗口各兩年，切點依互動量設定。所有模型會使用相同的訓練期食譜目錄和候選檔。

| 資料集 | 日期 | 筆數 |
| --- | --- | ---: |
| Train | 2010 年前 | 483,908 筆正向互動 |
| Validation | 2010–2011 | 6,329 題 |
| Test | 2012–2013 | 3,154 題 |

訓練期以評分 ≥ 4 定義正例，只用 2010 年前的互動去重與執行使用者至少 5 筆、食譜至少 2 筆的 k-core，得到 **14,311 位使用者、81,450 道食譜**。目錄限於訓練期已發布、通過篩選的食譜。每個評估窗口從已知使用者的互動中選出第一筆符合條件的正例，並用 seed 42 抽 100 道候選。評估以各窗口起日為推薦時間，所有候選都排除該使用者在起日前有任何有效互動的食譜。Test 的候選過濾可使用 validation 期間已發生的互動，模型訓練仍只用 2010 年前資料。新版只衡量已知使用者與已知食譜的推薦。原始資料只有食譜發布日期與一份內容，無法重建歷史標籤的編輯版本。

```bash
uv run --locked process_data.py \
  --train-before 2010-01-01 --test-from 2012-01-01 --test-before 2014-01-01 \
  --out-dir data/processed_temporal_item2
```

切分目錄包含 `train.csv`、`valid.csv`、`test.csv`、兩份候選 JSONL、ID 對照、訓練期食譜表和切分統計。四組共用新版 validation 的 **6,329 題**，同分時正例排在同分候選之後。

| 新版 validation 方法 | HR@10 | NDCG@10 | Coverage@10 |
| --- | ---: | ---: | ---: |
| [MostPop](outputs/temporal_item2_valid/mostpop/metrics.json) | 0.5747 | 0.3949 | — |
| [LightFM 僅 ID（64 維，LR 0.05，seed 42，epoch 5）](outputs/temporal_item2_valid/lightfm/temporal_item2_id_only_dim64_lr0.05.json) | 0.5619 | 0.3765 | 0.2482 |
| [LightFM 食譜 ID＋tags，熱門度權重 0](outputs/temporal_item2_valid/lightfm/temporal_item2_tags_dim64_lr0.025_pop0.25.json) | 0.5773 | 0.3914 | **0.3226** |
| [LightFM 食譜 ID＋tags，熱門度權重 0.25](outputs/temporal_item2_valid/lightfm/temporal_item2_tags_dim64_lr0.025_pop0.25.json) | **0.6082** | **0.4157** | 0.2564 |

MostPop 只統計訓練期正向互動數。僅 ID LightFM 用 WARP 訓練，每 5 個 epochs 驗證一次，兩次未改善即早停。主模型的 449 個 tags 只從訓練期食譜目錄建立。主模型沿用 64 維、LR 0.025、WARP 和 seed 42，跑滿 35 個 epochs，再以混合後的 validation NDCG@10 選出第 35 個 epoch。去熱門度版本用同一個 checkpoint 評估。

主模型在新版 validation 的 NDCG@10 比 MostPop 高 **0.0208**（配對 bootstrap 95% CI **[0.0152, 0.0262]**）。相較於同一 checkpoint 的去熱門度版本，NDCG@10 高 **0.0243**（95% CI **[0.0209, 0.0276]**），Coverage@10 低 **6.62 個百分點**。信賴區間以使用者為單位重抽樣 2,000 次，seed 42。

```bash
uv run --locked linda_exp_setting/build_ingredient_features.py \
  --clean-dir data/processed_temporal_item2 --split-dir data/processed_temporal_item2 \
  --tags-only --min-tag-freq 5

# 一次訓練，輸出有無熱門度的兩組 validation 排名
uv run --locked linda_exp_setting/train_lightfm_three.py \
  --data-dir data/processed_temporal_item2 --variant tags --group-alpha 1 \
  --no-components 64 --threads 1 --seed 42 --learning-rate 0.025 \
  --max-epochs 35 --eval-every 5 --patience 8 --select-on-blend --popularity-weight 0.25 \
  --tag temporal_item2_tags_dim64_lr0.025_pop0.25 --out-dir outputs/temporal_item2_valid/lightfm
```

#### 全域時間切分的正式 test 結果

四組共用 **3,154 題 2012–2013 test**、2010 年前訓練資料與同分規則。下表的 LightFM 成績是模型 seed **42、43、44 的平均**。三輪沿用同一份資料，候選抽樣 seed 固定為 42。MostPop 由訓練互動次數直接打分，三輪共用同一個結果。僅 ID 模型固定用第 5 個 epoch。主模型依各輪混合後的 validation NDCG@10 選出第 35、30、35 個 epoch，去熱門度消融使用各輪的同一個 checkpoint。

| 方法 | 平均 HR@10 | 平均 NDCG@10 | 平均 Coverage@10 |
| --- | ---: | ---: | ---: |
| [MostPop](outputs/temporal_item2_test/mostpop/metrics.json) | 0.5723 | 0.3872 | — |
| LightFM 僅 ID | 0.5505 | 0.3629 | 0.1824 |
| LightFM 食譜 ID＋tags，熱門度權重 0 | 0.5730 | 0.3787 | **0.2213** |
| LightFM 食譜 ID＋tags，熱門度權重 0.25 | **0.6140** | **0.4079** | 0.1868 |

**三個 seed 的主模型都領先 MostPop。** 平均 HR@10 高 **4.17 個百分點**，平均 NDCG@10 高 **0.0207**（配對 bootstrap 95% CI **[0.0130, 0.0283]**），超過預先設定的 0.01 目標。相較於僅 ID，主模型的平均 NDCG@10 高 **0.0450**（95% CI **[0.0384, 0.0512]**）。先平均每位使用者在三個 seed 的 NDCG@10，再以使用者為單位做 2,000 次配對重抽樣（seed 42）。信賴區間衡量固定這三個 seed 時，使用者抽樣造成的不確定性。

**熱門度混合提升整體排序，平均覆蓋率下降 3.45 個百分點。** 相較於同一 checkpoint 的去熱門度版本，平均 NDCG@10 高 **0.0292**（95% CI **[0.0249, 0.0335]**）。當正例在 train 只有 1–5 筆互動時（825 題），加入熱門度後平均 NDCG@10 從 **0.0554** 降到 **0.0316**。主模型在 6–20 筆的分組（910 題）高於 MostPop，**0.2416 對 0.1536**。在 21 筆以上的分組（1,419 題），MostPop 較高，**0.7621 對 0.7333**。

完成全域切分和標籤矩陣後，分別執行 `bash run_test.sh temporal 42`、`bash run_test.sh temporal 43`、`bash run_test.sh temporal 44` 可重現結果。各輪指標和逐題名次分別在 [seed 42](outputs/temporal_item2_test/lightfm/)、[seed 43](outputs/temporal_item2_test/seed43/lightfm/) 和 [seed 44](outputs/temporal_item2_test/seed44/lightfm/)。

## 原本逐使用者切分的結果

### Validation

LightFM 使用 WARP、learning rate 0.05、seed 42，最多訓練 50 epochs。每 5 個 epochs 驗證一次，連續 2 次未改善時早停。ID＋食材的 Group-wise 和 L1 設定另見[組員的權重比較](linda_exp_setting/feature_weight_results.md)。

| LightFM 食譜特徵 | 維度 | 權重 | 最佳 epoch | HR@10 | NDCG@10 | Coverage@10 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 僅 ID | 64 | ID = 1 | 5 | 0.5303 | 0.3597 | 0.3251 |
| ID＋原始食材 | 64 | 二元 | 20 | 0.4701 | 0.3102 | 0.5935 |
| ID＋標準化食材 | 64 | 二元 | 15 | 0.4778 | 0.3173 | 0.5884 |
| ID＋原始食材 | 64 | L1 | 45 | 0.5400 | 0.3627 | 0.5821 |
| ID＋標準化食材 | 64 | L1 | 45 | 0.5334 | 0.3568 | 0.5920 |
| ID＋原始食材 | 64 | Group-wise | 10 | 0.5456 | 0.3704 | 0.4688 |
| ID＋標準化食材 | 64 | Group-wise | 10 | 0.5414 | 0.3698 | 0.4703 |
| [ID＋tags](outputs/lightfm_tags_item2_dim64/processed_sec4_item2_tags.json) | 64 | Group-wise | 10 | **0.5490** | **0.3739** | 0.4481 |
| [純標準化食材](outputs/lightfm_ingredients_only_item2/processed_sec4_item2_standardized_ingredients_only.json) | 64 | 食材平均 | 15 | 0.3213 | 0.1690 | **0.6337** |
| 僅 ID | 100 | ID = 1 | 5 | 0.5223 | 0.3547 | 0.3628 |
| ID＋原始食材 | 100 | 二元 | 30 | 0.4511 | 0.2931 | 0.6152 |
| ID＋標準化食材 | 100 | 二元 | 15 | 0.4585 | 0.3002 | 0.6046 |
| [ID＋tags](outputs/lightfm_tags_item2_dim100/processed_sec4_item2_tags.json) | 100 | Group-wise | 5 | 0.5440 | 0.3688 | 0.4270 |
| [ID＋tags＋數值欄位](outputs/lightfm_tags_metadata_item2_dim100/processed_sec4_item2_tags_metadata.json) | 100 | Group-wise | 5 | 0.5436 | 0.3690 | 0.4269 |

- **64 維 ID＋tags** 在目前 LightFM 驗證結果中排名最高。相較於 64 維 ID＋原始食材（Group-wise），NDCG@10 高 0.0035，覆蓋率低 2.07 個百分點。改成 100 維後，NDCG@10 降到 0.3688。
- **100 維 ID＋tags＋數值欄位** 加入烹調分鐘數、步驟數和食材數，NDCG@10 增加 0.0002，HR@10 下降 0.0004。tags 和三個區間共用 ID 以外的總權重 1，所以加入欄位也會改變每個 tag 的權重。[分箱規則與分布](data/processed_sec4_item2/tag_metadata_features_audit.json)
- **純食材**整體 NDCG@10 較低，但在 129 道訓練未見食譜的驗證題上達到 HR@10 0.2868、NDCG@10 0.1209。此為歷史探索，程式選項已撤回，保留結果檔。
- **MostPop** 在同一份 19,347 題上，按 LightFM 的同分規則將正例排在同分候選之後，得到 HR@10 **0.5330**、NDCG@10 **0.3677**。64 維 ID＋tags 分別高 **0.0160** 和 **0.0062**，這是單次 validation 的差距。[對齊後的 MostPop](outputs/mostpop_valid_item2_aligned/metrics.json) · [先前依食譜索引排序的結果](outputs/mostpop_valid_item2/metrics.json)

原始 64 維實驗見[組員的三組比較](linda_exp_setting/experiment_results.md)，對應的 100 維二元權重結果在 [100 維原始三組輸出](outputs/lightfm_three_item2_dim100/)。

### LightFM 混合熱門度

食譜端用 **64 維 ID＋tags（Group-wise α = 1）**，使用者端用 user ID，訓練使用完整的 662,241 筆正向互動。對每道驗證題的 101 個候選，分別將 LightFM 分數和 `log(1 + 食譜在 train 的正向互動數)` 做 z-score 標準化。最終分數為 `(1 - w) × 標準化 LightFM 分數 + w × 標準化熱門度`，其中 `w` 是熱門度權重。分數同分時沿用正例排在同分候選之後的規則。

| 方法 | Learning rate | 熱門度權重 | 選定 epoch | HR@10 | NDCG@10 | Coverage@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [MostPop（對齊同分規則）](outputs/mostpop_valid_item2_aligned/metrics.json) | — | — | — | 0.5330 | 0.3677 | — |
| [純 LightFM](outputs/lightfm_tags_item2_dim64/processed_sec4_item2_tags.json) | 0.05 | 0 | 10 | 0.5490 | 0.3739 | **0.4481** |
| [LightFM＋熱門度](outputs/lightfm_tags_item2_dim64_popularity/processed_sec4_item2_tags_pop0.1.json) | 0.05 | 0.1 | 10 | 0.5632 | 0.3858 | 0.4033 |
| [LightFM＋熱門度](outputs/lightfm_tags_item2_dim64_popularity/processed_sec4_item2_tags_pop0.25.json) | 0.05 | 0.25 | 10 | 0.5741 | 0.3953 | 0.3353 |
| [LightFM＋熱門度](outputs/lightfm_tags_item2_dim64_popularity/processed_sec4_item2_tags_pop0.5.json) | 0.05 | 0.5 | 10 | 0.5779 | 0.3962 | 0.2347 |
| [LightFM＋熱門度](outputs/lightfm_tags_lr/item2_tags_dim64_lr0.025_pop0.1.json) | 0.025 | 0.1 | 30 | 0.5783 | 0.3973 | 0.3705 |
| [LightFM＋熱門度](outputs/lightfm_tags_lr/item2_tags_dim64_lr0.025_pop0.25.json) | 0.025 | 0.25 | 35 | **0.5862** | **0.4026** | 0.3257 |

- **LR 0.05** 的混合實驗固定使用原本由純 LightFM 驗證 NDCG@10 選出的第 10 個 epoch。權重 0.5 比 0.25 高 0.0009 NDCG@10，配對 bootstrap 95% 信賴區間為 [−0.0008, 0.0026]，覆蓋率低 10.06 個百分點。
- **LR 0.025** 的兩組都跑滿 35 個 epochs，每 5 個 epochs 評估一次，以混合後的 validation NDCG@10 選 epoch。相同 LR 和訓練上限下，0.25 比 0.1 高 0.0052 NDCG@10，95% 信賴區間為 [0.0039, 0.0066]，覆蓋率低 4.48 個百分點。權重 0.1 在第 30 和 35 個 epoch 的 NDCG@10 四捨五入後同為 0.3973，程式保留較早的一個。
- **依 validation 選定的主模型為 LR 0.025、熱門度權重 0.25。** 在同一份 19,347 題 validation 上，NDCG@10 比 MostPop 高 **0.0348**，配對 bootstrap 95% 信賴區間為 **[0.0320, 0.0377]**。每組只跑 seed 42。不同 LR 的實驗使用不同訓練上限與 epoch 選擇規則，分數差異反映整套設定。[正式 test 結果](#正式-test-結果)

### 使用者端的歷史 tags

兩組食譜端都固定為 **64 維 ID＋tags（Group-wise α = 1）**。每位使用者的 train 互動按日期及食譜 ID 排序，前半的 325,920 筆互動作為建檔歷史，後半的 **336,321 筆**作為兩組共同的 WARP 訓練正例。實驗組的 user ID 權重為 1，歷史 tags 按其出現次數分配總權重 1。建檔只用前半段，validation 與 test 均排除在外。

| 使用者特徵 | HR@10 | NDCG@10 | 短歷史 HR@10 | 短歷史 NDCG@10 | Coverage@10 | 訓練時間 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [僅 user ID](outputs/lightfm_tags_user_profile_item2/processed_sec4_item2_tags_users_id_only.json) | 0.5125 | 0.3484 | 0.5035 | 0.3449 | **0.4012** | 82.8 秒 |
| [user ID＋歷史 tags](outputs/lightfm_tags_user_profile_item2/processed_sec4_item2_tags_users_history_tags.json) | **0.5407** | **0.3664** | **0.5301** | **0.3631** | 0.3760 | 394.6 秒 |

同一份 19,347 題 validation 上，歷史 tags 讓整體 NDCG@10 提升 **0.0180**。建檔歷史只有 1–2 道食譜的 **6,578 位使用者**，NDCG@10 提升 **0.0182**。加入 tags 後覆蓋率降了 2.52 個百分點，訓練約慢 4.8 倍。兩組皆用 seed 42，最佳 epoch 均為 5。

這組實驗的對照基準是用同一批後半段互動訓練的 **0.3484**。Validation 表中的 64 維食譜 ID＋tags 的 **0.3739** 使用完整的 662,241 筆訓練互動，代表另一種訓練設定。

### 正式 test 結果

四組共用完整的 662,241 筆訓練互動、19,347 題 test 候選集，並採用同分時正例排在最後的規則。LightFM 都使用 64 維、WARP 和 seed 42。僅 ID 的 baseline 固定使用先前以 validation 選出的第 5 個 epoch。主模型以混合後的 validation NDCG@10 選出第 35 個 epoch，再用同一個 checkpoint 評估有無熱門度混合的兩種排序。

| 角色 | 方法 | HR@10 | NDCG@10 | Coverage@10 |
| --- | --- | ---: | ---: | ---: |
| Baseline 1 | [MostPop](outputs/test_item2/mostpop/metrics.json) | 0.5192 | 0.3567 | — |
| Baseline 2 | [LightFM 僅 ID，LR 0.05，epoch 5](outputs/test_item2/lightfm/item2_id_only_dim64_lr0.05.json) | 0.5111 | 0.3449 | 0.3250 |
| 消融 | [LightFM 食譜 ID＋tags，熱門度權重 0](outputs/test_item2/lightfm/item2_tags_dim64_lr0.025_pop0.25.json) | 0.5486 | 0.3728 | **0.4229** |
| 主模型 | [LightFM 食譜 ID＋tags，熱門度權重 0.25](outputs/test_item2/lightfm/item2_tags_dim64_lr0.025_pop0.25.json) | **0.5646** | **0.3880** | 0.3266 |

**主模型在 test 也超過 MostPop。** HR@10 高 **4.54 個百分點**，NDCG@10 高 **0.0313**（95% CI **[0.0284, 0.0341]**），超過事先設定的 0.01 目標。相較於僅 ID，主模型的 NDCG@10 高 **0.0431**（95% CI **[0.0401, 0.0462]**）。信賴區間以相同使用者的逐題 NDCG@10 差值做 2,000 次配對 bootstrap（重抽樣 seed 42），反映這次單一模型 seed 的 test 使用者差異。

**熱門度混合提高整體排名，代價是推薦更集中。** 同一個 checkpoint 混入熱門度後，NDCG@10 增加 **0.0152**（95% CI **[0.0134, 0.0170]**），Coverage@10 從 **0.4229** 降到 **0.3266**。正例在 train 只有 0–5 筆互動時，NDCG@10 從 **0.0453** 降到 **0.0247**（6,243 題）。在 6–20 筆的分組，主模型的 **0.2447** 高於 MostPop 的 **0.1445**（5,175 題）。在 21 筆以上的分組，MostPop 的 **0.7761** 略高於主模型的 **0.7676**（7,929 題）。

較早的 64 維食材實驗與其 test 長尾分析見[組員的權重比較](linda_exp_setting/feature_weight_results.md)。上表的僅 ID 數字使用這次同腳本重跑的結果。

## Long-tail Analysis（長尾分析）

長尾分析用來比較各模型能否把使用者喜歡、但在訓練資料中較少出現的食譜排進前十名。分組比較可以看出整體指標的變化來自哪些熱門度區間。本節的全域時間分層表使用 seed 42 的逐題排名。以這一輪的全域時間 test 為例，同一模型加入熱門度權重 0.25 後，整體 NDCG@10 從 **0.3800** 升到 **0.4100**，長尾 NDCG@10 從 **0.0602** 降到 **0.0354**。

表頭的 **「筆」** 是正例食譜在對應 `train.csv` 中收到的正向互動數（評分 ≥ 4），**「題」** 是落在該分組的 validation 或 test 評估題數。例如，全域時間 validation 的 **1–2 筆（573 題）**表示有 573 題的正例食譜各有 1 或 2 筆訓練互動。同一道食譜可能是多位使用者的正例，每次都各算一題。每題包含 1 道正例與 100 道抽樣候選，分組只看正例食譜。

本文沿用實驗的熱門度區間 **0、1–2、3–5、6–20、21+**，將 **5 筆以下**定義為長尾，並把 train 中未出現的食譜（0 筆）另列。全域時間切分只評估訓練期目錄內食譜，因此 **0 筆（0 題）**表示沒有正例落在該組。使用者歷史 tags 的兩組以完整的逐使用者 train 統一分層，兩組仍只用原實驗的後半段互動訓練 WARP。

下表的長尾互動占比以訓練互動總數為分母。各模型表的儲存格依序呈現 **HR@10 / NDCG@10**，以該層內所有題目為分母，未進前十名計為零。模型名稱連到逐題正例名次。這些檔案可評估長尾正例的命中和排名，計算 Top-10 中的長尾曝光或長尾目錄覆蓋率則需要完整推薦清單。

| 資料切分 | 目錄食譜數 | 長尾食譜數（占目錄） | 長尾互動占 train | 長尾正例占 validation | 長尾正例占 test |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全域時間 | 81,450 | 60,539（74.33%） | 35.91% | 25.14% | 26.16% |
| 逐使用者 | 110,021 | 81,352（73.94%） | 34.37% | 31.29% | 32.27% |

### 全域時間切分 · Validation

| 方法 | 0 筆（0 題） | 1–2 筆（573 題） | 3–5 筆（1,018 題） | 6–20 筆（1,902 題） | 21+ 筆（2,836 題） |
| --- | ---: | ---: | ---: | ---: | ---: |
| [MostPop](outputs/temporal_item2_valid/mostpop/ranks.csv) | — | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.4211 / 0.1519 | **1.0000** / **0.7794** |
| [僅 ID](outputs/temporal_item2_valid/lightfm/temporal_item2_id_only_dim64_lr0.05_valid_ranks.csv) | — | 0.0175 / 0.0078 | 0.0363 / 0.0147 | 0.4259 / 0.1748 | 0.9517 / 0.7161 |
| [ID＋tags，w = 0](outputs/temporal_item2_valid/lightfm/temporal_item2_tags_dim64_lr0.025_pop0.25_valid_lightfm_only_ranks.csv) | — | **0.0733** / **0.0290** | **0.1483** / **0.0608** | 0.4800 / 0.2331 | 0.8984 / 0.6894 |
| [ID＋tags，w = 0.25](outputs/temporal_item2_valid/lightfm/temporal_item2_tags_dim64_lr0.025_pop0.25_valid_ranks.csv) | — | 0.0279 / 0.0103 | 0.0953 / 0.0357 | **0.5368** / **0.2419** | 0.9573 / 0.7505 |

### 全域時間切分 · Test

| 方法 | 0 筆（0 題） | 1–2 筆（288 題） | 3–5 筆（537 題） | 6–20 筆（910 題） | 21+ 筆（1,419 題） |
| --- | ---: | ---: | ---: | ---: | ---: |
| [MostPop](outputs/temporal_item2_test/mostpop/ranks.csv) | — | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.4242 / 0.1536 | **1.0000** / **0.7621** |
| [僅 ID](outputs/temporal_item2_test/lightfm/temporal_item2_id_only_dim64_lr0.05_test_ranks.csv) | — | 0.0104 / 0.0062 | 0.0540 / 0.0219 | 0.4220 / 0.1673 | 0.9401 / 0.6950 |
| [ID＋tags，w = 0](outputs/temporal_item2_test/lightfm/temporal_item2_tags_dim64_lr0.025_pop0.25_test_lightfm_only_ranks.csv) | — | **0.0486** / **0.0188** | **0.1937** / **0.0824** | 0.5011 / 0.2388 | 0.8732 / 0.6565 |
| [ID＋tags，w = 0.25](outputs/temporal_item2_test/lightfm/temporal_item2_tags_dim64_lr0.025_pop0.25_test_ranks.csv) | — | 0.0139 / 0.0054 | 0.1359 / 0.0515 | **0.5560** / **0.2464** | 0.9549 / 0.7327 |

### 逐使用者切分 · Validation 食譜特徵

| 方法 | 0 筆（129 題） | 1–2 筆（3,240 題） | 3–5 筆（2,684 題） | 6–20 筆（5,145 題） | 21+ 筆（8,149 題） |
| --- | ---: | ---: | ---: | ---: | ---: |
| [MostPop](outputs/mostpop_valid_item2_aligned/ranks.csv) | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.4208 / 0.1499 | 0.9998 / 0.7784 |
| [MostPop（舊版，依食譜索引處理同分）](outputs/mostpop_valid_item2/ranks.csv) | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.4519 / 0.1624 | **0.9999** / **0.7812** |
| [64 維僅 ID](outputs/lightfm_three_item2/item2_id_only_seed42_valid_ranks.csv) | 0.0000 / 0.0000 | 0.0111 / 0.0051 | 0.0537 / 0.0222 | 0.4575 / 0.1861 | 0.9481 / 0.7272 |
| [64 維原始食材＋ID（二元）](outputs/lightfm_three_item2/item2_raw_seed42_valid_ranks.csv) | 0.0388 / 0.0158 | 0.0552 / 0.0230 | 0.1554 / 0.0686 | 0.3650 / 0.1861 | 0.8119 / 0.5869 |
| [64 維標準化食材＋ID（二元）](outputs/lightfm_three_item2/item2_standardized_seed42_valid_ranks.csv) | 0.0000 / 0.0000 | 0.0664 / 0.0274 | 0.1591 / 0.0687 | 0.3681 / 0.1878 | 0.8232 / 0.6013 |
| [64 維原始食材＋ID（L1）](outputs/lightfm_three_item2_l1/item2_raw_seed42_valid_ranks.csv) | 0.1395 / 0.0726 | 0.1370 / 0.0597 | 0.2381 / 0.1101 | 0.4785 / **0.2502** | 0.8449 / 0.6420 |
| [64 維標準化食材＋ID（L1）](outputs/lightfm_three_item2_l1/item2_standardized_seed42_valid_ranks.csv) | 0.1008 / 0.0505 | 0.1330 / 0.0570 | 0.2388 / 0.1096 | 0.4735 / 0.2488 | 0.8342 / 0.6306 |
| [64 維原始食材＋ID（Group-wise）](outputs/lightfm_three_item2_group_alpha1.0/item2_raw_seed42_valid_ranks.csv) | 0.0000 / 0.0000 | 0.0451 / 0.0183 | 0.1747 / 0.0741 | 0.4943 / 0.2426 | 0.9077 / 0.6945 |
| [64 維標準化食材＋ID（Group-wise）](outputs/lightfm_three_item2_group_alpha1.0/item2_standardized_seed42_valid_ranks.csv) | 0.0000 / 0.0000 | 0.0407 / 0.0157 | 0.1762 / 0.0742 | 0.4906 / 0.2448 | 0.9015 / 0.6928 |
| [64 維 ID＋tags](outputs/lightfm_tags_item2_dim64/processed_sec4_item2_tags_valid_ranks.csv) | 0.0000 / 0.0000 | 0.0414 / 0.0158 | 0.1699 / 0.0708 | **0.5003** / 0.2422 | 0.9151 / 0.7051 |
| [64 維純標準化食材](outputs/lightfm_ingredients_only_item2/processed_sec4_item2_standardized_ingredients_only_valid_ranks.csv) | **0.2868** / **0.1209** | **0.2299** / **0.1159** | **0.2459** / **0.1196** | 0.2910 / 0.1458 | 0.4023 / 0.2219 |
| [100 維僅 ID](outputs/lightfm_three_item2_dim100/processed_sec4_item2_id_only_valid_ranks.csv) | 0.0000 / 0.0000 | 0.0145 / 0.0072 | 0.0674 / 0.0290 | 0.4383 / 0.1828 | 0.9353 / 0.7141 |
| [100 維原始食材＋ID（二元）](outputs/lightfm_three_item2_dim100/processed_sec4_item2_raw_valid_ranks.csv) | 0.0388 / 0.0146 | 0.0682 / 0.0286 | 0.1494 / 0.0710 | 0.3442 / 0.1729 | 0.7768 / 0.5517 |
| [100 維標準化食材＋ID（二元）](outputs/lightfm_three_item2_dim100/processed_sec4_item2_standardized_valid_ranks.csv) | 0.0310 / 0.0096 | 0.0735 / 0.0306 | 0.1539 / 0.0694 | 0.3489 / 0.1810 | 0.7878 / 0.5632 |
| [100 維 ID＋tags](outputs/lightfm_tags_item2_dim100/processed_sec4_item2_tags_valid_ranks.csv) | 0.0000 / 0.0000 | 0.0389 / 0.0153 | 0.1613 / 0.0684 | 0.4945 / 0.2381 | 0.9108 / 0.6968 |
| [100 維 ID＋tags＋數值欄位](outputs/lightfm_tags_metadata_item2_dim100/processed_sec4_item2_tags_metadata_valid_ranks.csv) | 0.0000 / 0.0000 | 0.0364 / 0.0145 | 0.1542 / 0.0686 | 0.5001 / 0.2407 | 0.9096 / 0.6957 |

### 逐使用者切分 · Validation 熱門度混合

| 方法 | 0 筆（129 題） | 1–2 筆（3,240 題） | 3–5 筆（2,684 題） | 6–20 筆（5,145 題） | 21+ 筆（8,149 題） |
| --- | ---: | ---: | ---: | ---: | ---: |
| [LR 0.05，w = 0](outputs/lightfm_tags_item2_dim64/processed_sec4_item2_tags_valid_ranks.csv) | 0.0000 / 0.0000 | **0.0414** / **0.0158** | **0.1699** / **0.0708** | 0.5003 / 0.2422 | 0.9151 / 0.7051 |
| [LR 0.05，w = 0.1](outputs/lightfm_tags_item2_dim64_popularity/processed_sec4_item2_tags_pop0.1_valid_ranks.csv) | 0.0000 / 0.0000 | 0.0259 / 0.0095 | 0.1475 / 0.0591 | 0.5277 / 0.2462 | 0.9451 / 0.7371 |
| [LR 0.05，w = 0.25](outputs/lightfm_tags_item2_dim64_popularity/processed_sec4_item2_tags_pop0.25_valid_ranks.csv) | 0.0000 / 0.0000 | 0.0099 / 0.0034 | 0.1043 / 0.0389 | 0.5590 / 0.2467 | 0.9719 / 0.7686 |
| [LR 0.05，w = 0.5](outputs/lightfm_tags_item2_dim64_popularity/processed_sec4_item2_tags_pop0.5_valid_ranks.csv) | 0.0000 / 0.0000 | 0.0003 / 0.0001 | 0.0279 / 0.0093 | 0.5841 / 0.2327 | **0.9939** / **0.7906** |
| [LR 0.025，w = 0.1](outputs/lightfm_tags_lr/item2_tags_dim64_lr0.025_pop0.1_valid_ranks.csv) | 0.0000 / 0.0000 | 0.0275 / 0.0109 | 0.1505 / 0.0608 | 0.5720 / **0.2674** | 0.9514 / 0.7500 |
| [LR 0.025，w = 0.25](outputs/lightfm_tags_lr/item2_tags_dim64_lr0.025_pop0.25_valid_ranks.csv) | 0.0000 / 0.0000 | 0.0133 / 0.0053 | 0.1215 / 0.0459 | **0.5940** / 0.2654 | 0.9715 / 0.7709 |

### 逐使用者切分 · Validation 使用者歷史 tags

| 方法 | 0 筆（129 題） | 1–2 筆（3,240 題） | 3–5 筆（2,684 題） | 6–20 筆（5,145 題） | 21+ 筆（8,149 題） |
| --- | ---: | ---: | ---: | ---: | ---: |
| [僅 user ID](outputs/lightfm_tags_user_profile_item2/processed_sec4_item2_tags_users_id_only_valid_ranks.csv) | 0.0000 / 0.0000 | **0.0410** / **0.0151** | **0.1472** / **0.0645** | 0.4259 / 0.2035 | 0.8832 / 0.6714 |
| [user ID＋歷史 tags](outputs/lightfm_tags_user_profile_item2/processed_sec4_item2_tags_users_history_tags_valid_ranks.csv) | **0.0078** / **0.0022** | 0.0367 / 0.0144 | 0.1449 / 0.0601 | **0.4688** / **0.2212** | **0.9253** / **0.7048** |

### 逐使用者切分 · Test

| 方法 | 0 筆（152 題） | 1–2 筆（3,268 題） | 3–5 筆（2,823 題） | 6–20 筆（5,175 題） | 21+ 筆（7,929 題） |
| --- | ---: | ---: | ---: | ---: | ---: |
| [MostPop](outputs/test_item2/mostpop/ranks.csv) | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.4089 / 0.1445 | **1.0000** / **0.7761** |
| [僅 ID](outputs/test_item2/lightfm/item2_id_only_dim64_lr0.05_test_ranks.csv) | 0.0000 / 0.0000 | 0.0129 / 0.0068 | 0.0496 / 0.0192 | 0.4267 / 0.1734 | 0.9458 / 0.7187 |
| [ID＋tags，w = 0](outputs/test_item2/lightfm/item2_tags_dim64_lr0.025_pop0.25_test_lightfm_only_ranks.csv) | 0.0000 / 0.0000 | **0.0444** / **0.0188** | **0.1892** / **0.0783** | 0.5020 / 0.2427 | 0.9253 / 0.7155 |
| [ID＋tags，w = 0.25](outputs/test_item2/lightfm/item2_tags_dim64_lr0.025_pop0.25_test_ranks.csv) | 0.0000 / 0.0000 | 0.0156 / 0.0061 | 0.1254 / 0.0475 | **0.5459** / **0.2447** | 0.9704 / 0.7676 |

### 長尾結果摘要

- **熱門度混合提高整體排序，但降低長尾正例排名。** 同一 checkpoint 的熱門度權重從 0 提高到 0.25 時，全域時間 test 的長尾 HR@10 從 **0.1430** 降到 **0.0933**，NDCG@10 從 **0.0602** 降到 **0.0354**（825 題）。逐使用者 test 的長尾 HR@10 從 **0.1088** 降到 **0.0649**，NDCG@10 從 **0.0453** 降到 **0.0247**（6,243 題）。兩種切分的整體 NDCG@10 都上升，其中 21+ 筆組的增幅最大。
- **使用食材特徵的部分設定更容易命中冷門食譜。** 逐使用者 validation 的長尾 NDCG@10，純標準化食材為 **0.1177**、64 維 ID＋原始食材（L1）為 **0.0823**、64 維 ID＋tags 為 **0.0398**。純標準化食材在 129 題 0 筆正例上的 NDCG@10 為 **0.1209**，整體 NDCG@10 則是 **0.1690**。
- **使用者歷史 tags 的整體提升主要出現在 6 筆以上的食譜。** 加入歷史 tags 後，6–20 筆組的 NDCG@10 從 **0.2035** 升到 **0.2212**，21+ 筆組從 **0.6714** 升到 **0.7048**。長尾合併後的 NDCG@10 從 **0.0367** 降到 **0.0344**。
- **MostPop 的長尾分數取決於候選組成和同分規則。** 採正例同分排最後的 MostPop，在兩種切分的 validation 與 test 中，長尾正例都未進入前十。這些結果來自固定抽樣候選上的離線評估。

## 重跑

在 repo 根目錄執行。環境用 Python 3.11 與 `uv.lock`。Git LFS 資料若仍是指標檔，先執行 `git lfs pull`。

```bash
uv sync --locked

# MostPop（與 LightFM 共用同分規則）
uv run --locked evaluate.py --data-dir data/processed_sec4_item2 \
  --tie-break positive-last --out-dir outputs/mostpop_valid_item2_aligned

# 建立標籤與數值特徵矩陣
uv run --locked linda_exp_setting/build_ingredient_features.py --tags-only --min-tag-freq 5
uv run --locked linda_exp_setting/build_ingredient_features.py --tags-with-metadata --min-tag-freq 5

# ID＋tags，64 維與 100 維
for dim in 64 100; do
  uv run --locked linda_exp_setting/train_lightfm_three.py \
    --data-dir data/processed_sec4_item2 --variant tags --group-alpha 1 \
    --no-components "$dim" --threads 1 --seed 42 \
    --out-dir "outputs/lightfm_tags_item2_dim${dim}"
done

# ID＋tags＋數值欄位，100 維
uv run --locked linda_exp_setting/train_lightfm_three.py \
  --data-dir data/processed_sec4_item2 --variant tags_metadata --group-alpha 1 \
  --no-components 100 --threads 1 --seed 42 \
  --out-dir outputs/lightfm_tags_metadata_item2_dim100

# 原始三組，100 維、二元權重
for variant in id_only raw standardized; do
  uv run --locked linda_exp_setting/train_lightfm_three.py \
    --data-dir data/processed_sec4_item2 --variant "$variant" \
    --no-components 100 --threads 1 --seed 42 \
    --out-dir outputs/lightfm_three_item2_dim100
done

# 使用者歷史 tags 對照，食譜端固定為 64 維 ID＋tags
for profile in id_only history_tags; do
  uv run --locked linda_exp_setting/train_lightfm_three.py \
    --data-dir data/processed_sec4_item2 --variant tags --user-profile "$profile" \
    --group-alpha 1 --no-components 64 --threads 1 --seed 42 \
    --out-dir outputs/lightfm_tags_user_profile_item2
done

# 混入熱門度，LR 0.05，固定使用原本選出的第 10 個 epoch
for weight in 0.1 0.25 0.5; do
  uv run --locked linda_exp_setting/train_lightfm_three.py \
    --data-dir data/processed_sec4_item2 --variant tags --group-alpha 1 \
    --no-components 64 --threads 1 --seed 42 --learning-rate 0.05 --max-epochs 10 \
    --popularity-weight "$weight" --out-dir outputs/lightfm_tags_item2_dim64_popularity
done

# 混入熱門度，LR 0.025，跑滿 35 個 epochs 並按混合後的 NDCG@10 選 epoch
for weight in 0.1 0.25; do
  uv run --locked linda_exp_setting/train_lightfm_three.py \
    --data-dir data/processed_sec4_item2 --variant tags --group-alpha 1 \
    --no-components 64 --threads 1 --seed 42 --learning-rate 0.025 \
    --max-epochs 35 --eval-every 5 --patience 8 --select-on-blend \
    --popularity-weight "$weight" --tag "item2_tags_dim64_lr0.025_pop${weight}" \
    --out-dir outputs/lightfm_tags_lr
done
```

LightFM 的 JSON 保存設定、各 epoch 成績與人氣分層結果。`*_valid_ranks.csv` 保存每一題的正例名次，可用於配對比較與案例分析。

## Held-out test 評估

在 repo 根目錄執行 `bash run_test.sh`。腳本先評估 MostPop，再重跑已選定第 5 個 epoch 的僅 ID baseline，最後訓練主模型 35 個 epochs，並以 validation 的混合 NDCG@10 選 epoch。主模型設定固定為 64 維、LR 0.025、熱門度權重 0.25 和 seed 42。

- `outputs/test_item2/mostpop/` 包含 MostPop 的 HR@10、NDCG@10 和逐題正例名次。
- `outputs/test_item2/lightfm/` 包含僅 ID 的指標與逐題 test 名次，以及混合模型與同一個 checkpoint 去除熱門度後的指標與逐題 test 名次。混合模型的 JSON 也包含食譜熱門度分層結果。
