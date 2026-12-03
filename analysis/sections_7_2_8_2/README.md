# HW3 G02 — Sections 7.2 and 8.2 supplementary analysis

Base snapshot: `30cd00951852e2b3b236b52d8e977ec64c8f7c17` (`main`). Target branch: `analysis/case-study-error-analysis`. This analysis is supplementary and post-hoc; the test outcomes have already been viewed. Do not tune on these results or call them an independent confirmation. No changes to original experiment code or outputs are required.

## Colab execution
Open `HW3_sections_7_2_8_2.ipynb` in Colab. Execute the setup and rank-only cells, then the LFS/metadata cells, and optionally the matched factorial run. The notebook embeds `analyze.py`. No GPU is required; LightFM uses CPU, one thread for reproducibility. The full factorial trains six models (two feature settings × three seeds, 35 epochs each) and scores each checkpoint twice. It can take substantially longer than rank-only analysis. The notebook does not push automatically; review all generated outputs first.

## Outputs
- `existing/metrics.csv`, `per_seed.csv`: HR/NDCG at K=1,5,10,20; MRR; seed SD and user-bootstrap CIs.
- `existing/paired_bootstrap.csv`: absolute effects against each comparator; 10,000 paired user resamples conditional on observed seeds; all subgroup CIs exploratory and unadjusted for multiple comparisons.
- `existing/transitions.csv`: paired rescue/regression/shared-hit/shared-miss counts at seed 42, across-seed average and all-seed stable counts; exact per-seed McNemar tests (exploratory).
- `existing/joined_ranks.csv`: all methods and all seeds, with training-only slices if metadata enabled.
- `existing/case_candidates.csv`: stable cases selected near median absolute rank differences, up to three per category and contrast. `case_candidates_with_history.csv` adds real recipe names, tags and full training history. Reason, evidence and proposed improvement fields are blank for manual adjudication. Do not treat tag overlap as proof of cause.
- `factorial/`: same analyses for fixed LR .025, 35 epochs, 64 dimensions, WARP, single thread, seeds 42–44, tags on/off × popularity w=0/.25, same candidates. `interaction.json` is the NDCG difference-in-differences. Candidate score NPZ and top-10 CSVs enable mechanism verification; `exposure.csv` reports long-tail slot share, catalog coverage and mean popularity; `popularity_displacement.csv` identifies competitors crossing the target after reranking; review their size before committing.
- `manifest.json`: input rank hashes, source commit, seeds and software versions.

## Case adjudication protocol
For each stable candidate, check target recipe and user training history; use actual tags, ingredient/recipe details and ranks. For popularity effects, consult factorial candidate scores and compare the target to candidates crossing it after reranking, or rerun the original selected checkpoint to obtain exact original scores. A rank decrease alone does not prove a semantic mismatch. Classify the case using observed evidence (popularity displacement, personalization rescue, semantic mismatch, shared failure, or unknown). Report counts over a prespecified audited sample, including unknowns. Prefer cases matching quantitative slices and report all methods' ranks. Only assign R1/R2/R3 after inspecting evidence. The three required case types are help, hurt and a meaningful difference; choose distinct examples. For a future improvement, e.g. adaptive popularity weighting, tune on validation only and seek fresh holdout evidence; do not tune on these test cases.

## Scope and limitations
Existing results use fixed 101-candidate warm-start tests. No cold-start claims are supported. Stored positive ranks cannot recover actual Top-10 exposure or recommendation-level coverage; the factorial produces actual Top-10 lists. Recipe snapshots are not historical tag versions. The original ID baseline uses a different learning rate and epoch than the tag model; the factorial isolates feature availability and reranking at a fixed inherited budget, but cannot establish optimality of either model. Case mechanisms are hypotheses until manually verified. The notebook is prepared for Colab but has not been executed against LFS data in this environment.


## Extended Analysis and Reproduction

### Environment

- Python 3.11
- Dependencies pinned by uv.lock
- Git LFS for dataset retrieval
- Agg Matplotlib backend for headless execution

### Environment Setup

```bash
uv python install 3.11
uv sync --locked --python 3.11

git lfs install --local
git lfs pull --include='data/processed_temporal_item2/train.csv,data/processed_temporal_item2/recipes_clean.csv,data/processed_temporal_item2/test.csv,data/RAW_interactions.csv' --exclude=''
```

### Experimental Commands

```bash
# Job A: Matched factorial experiment
uv run --locked python -u analysis/sections_7_2_8_2/analyze.py --factorial

# Job B: Advanced statistical and semantic analysis
uv run --locked python -u analysis/sections_7_2_8_2/hw3_followup.py --job ranks

# Job C: Mechanistic analysis and candidate robustness
uv run --locked python -u analysis/sections_7_2_8_2/hw3_followup.py --job replay --raw-candidates

# Job D: Semantic randomization controls
uv run --locked python -u analysis/sections_7_2_8_2/hw3_followup.py --job controls --shuffle-reps 2
```

### Result Directories

| Directory | Description |
|---|---|
| results/existing/ | Original statistical and subgroup analysis |
| results/factorial/ | Controlled 2x2 component ablation |
| results/followup/ranks/ | Semantic and statistical heterogeneity |
| results/followup/replay/ | Mechanistic analysis and robustness |
| results/followup/controls/ | Semantic randomization controls |

### Methodological Considerations

- All comparisons use shared candidates within each evaluation protocol.
- Training seeds are 42, 43, and 44.
- User-bootstrap confidence intervals are conditional on observed model seeds.
- Extended test-set analyses are retrospective and exploratory.
- Test outcomes must not be used for subsequent model selection.
- Reconstructed scores must be checked against replay parity results before being attributed to the original models.
- Case-level causal explanations require supporting evidence.
- The original evaluation is restricted to warm-start recommendation.
- Large candidate-score matrices may be preserved separately from GitHub.

### Assignment Coverage

Section 7.2: Method Comparison - Does Data Processing Help?

Section 8.2: Case Study and Error Analysis


## Final Population-Level Research Audit

The final audit reuses the committed factorial ranks,
randomized semantic controls, reconstructed candidate
scores, and training-only preference profiles.

No additional model fitting is performed.

### Reproduction

```bash
uv run --locked python -u analysis/sections_7_2_8_2/hw3_final_audit.py
```

### Outputs

All final audit outputs are stored under:

results/final_audit/

The audit includes:

- Population-level candidate displacement.
- Ranking-regression severity and persistent failures.
- Matched semantic and popularity heterogeneity.
- Validation-derived semantic-alignment thresholds.
- Recipe-category subgroup comparisons.
- Paired user and target-item-clustered bootstrap intervals.
- Multiple-comparison sensitivity.
- Evidence-backed computational error taxonomy.
- Report-ready case evidence, tables, and figures.

### Interpretation limitations

All analyses are retrospective and exploratory.
No test-driven model selection is performed.

Automatically verified ranking mechanisms must be
distinguished from human interpretations of semantic
relevance or user preferences.

Human annotation fields remain available for review.
