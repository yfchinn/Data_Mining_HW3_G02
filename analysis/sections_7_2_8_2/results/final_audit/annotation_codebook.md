# Evidence codebook
- R1: semantic representation helps. Matched real-vs-random evidence supports aggregate attribution; positive feature scores and history similarity support a case interpretation, not necessity.
- R2: popularity displacement. Verify rank deterioration and net crossings at the same checkpoint. Lower TF-IDF similarity is a proxy, not a negative relevance label.
- R3: popularity recovery. Verify rank improvement and net crossings at the same checkpoint.
- U: unknown or mixed semantic cause. No unsupported inference about user intent, irrelevant competitors, or why a trained tag representation failed.

`annotation_evidence.csv` contains 100 seed-42 stratified examples and automatically verified computational outcomes. Human fields are deliberately blank. Independently review histories and competitor evidence; allow multiple reason IDs. Do not treat these auto-labels as independent human annotation or report inter-rater agreement without two reviewers. `verified_error_taxonomy.csv` gives exact population counts of rank mechanisms for seed 42.
