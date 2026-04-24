# Task I — LLM-Based Neuron Interpretation

## Agent Role
You are an analysis agent. Your job is to generate LLM-based natural language
interpretations for SAE neurons — particularly those classified as "diffuse"
by the programmatic approach — and to compare LLM vs. programmatic interpretations
on clean neurons as a methodological validation.

## Objective
1. For "diffuse" neurons: generate richer LLM-based hypotheses that may
   capture complex interactions missed by the z-score approach
2. For a sample of "clean" neurons: compare LLM and programmatic hypotheses
   to measure agreement and validate both approaches

## Inputs
- `results/task_e/neuron_hypotheses.csv` (from Task E)
- `results/task_d/top_activations/neuron_{i}.json` (from Task D)
- `data/openml/{dataset_id}.parquet` (from Task A)
- Config: `configs/task_i.yaml`

## Config (`configs/task_i.yaml`)
```yaml
top_activations_dir: results/task_d/top_activations
neuron_hypotheses_path: results/task_e/neuron_hypotheses.csv
parquet_dir: data/openml
output_dir: results/task_i
openai_model: gpt-4o-mini          # Use mini to control costs
n_diffuse_neurons_to_interpret: 200
n_clean_neurons_for_comparison: 100
n_top_rows_for_prompt: 10
n_random_rows_for_prompt: 10
max_tokens_per_response: 100
temperature: 0.0
request_rate_limit: 50             # Requests per minute
```

## Prompt Template

```python
SYSTEM_PROMPT = """You are analyzing rows from a tabular dataset to identify
what pattern a feature detector has learned. You will be shown rows that
strongly activate the detector and rows that do not. Identify what the
activating rows have in common.

Respond with a single sentence describing the pattern. Focus on:
- Which feature(s) stand out (use column names if given)
- Whether values are unusually high, low, or variable
- Any interactions between features

Be specific and concise. Do not say "the activating rows tend to" — just
state the pattern directly."""

USER_PROMPT_TEMPLATE = """
Feature columns: {feature_names}

ACTIVATING rows (z-scores relative to column mean):
{activating_rows_table}

NON-ACTIVATING rows (z-scores relative to column mean):
{nonactivating_rows_table}

What pattern do the activating rows share?
"""
```

### Formatting the row tables
For each row, show: feature index, z-score (2 decimal places), and a
"HIGH"/"LOW"/"~" indicator if |z| > 1.5.
Limit to the top 8 features by |z-score| to keep the prompt short.

### Feature names
If the dataset has meaningful column names (non-generic), use them.
Otherwise use "feat_N". To check: load the original OpenML dataset
metadata to get column names.

## Output Files
```
results/task_i/
├── llm_hypotheses.csv          # LLM-generated hypothesis per neuron
├── comparison_results.csv      # Agreement analysis on clean neurons
└── task_i_report.md            # Cost, agreement rates, examples
```

### `llm_hypotheses.csv` columns
```
neuron_id, programmatic_hypothesis, llm_hypothesis, neuron_quality,
  model_used, prompt_tokens, completion_tokens
```

### `comparison_results.csv` columns (clean neurons only)
```
neuron_id, programmatic_hypothesis, llm_hypothesis,
  same_top_feature, same_direction, semantic_agreement_human_score
  (leave semantic_agreement_human_score blank — filled in by human later)
```

### `task_i_report.md` content
- Total API cost estimate
- For diffuse neurons: distribution of LLM hypothesis types generated
- For clean neurons: rate of same_top_feature, same_direction agreement
- 10 examples where LLM added meaningful information vs. programmatic
- 10 examples where programmatic and LLM agreed exactly

## Acceptance Criteria (checked by `validate.py --task I`)
- [ ] llm_hypotheses.csv has >= n_diffuse_neurons_to_interpret +
      n_clean_neurons_for_comparison rows
- [ ] No null llm_hypothesis values
- [ ] comparison_results.csv has >= n_clean_neurons_for_comparison rows
- [ ] For clean neurons: same_top_feature rate >= 0.60
      (LLM and programmatic agree on which feature matters >= 60% of time)
- [ ] task_i_report.md exists

## Cost Management
- Use gpt-4o-mini to minimize cost (~$0.15/1M tokens)
- Estimated cost: 300 neurons × ~300 tokens/prompt = 90K tokens input
  + 300 × 50 tokens output = 15K tokens → ~$0.02 total. Acceptable.
- Implement retry with exponential backoff for rate limit errors
- Cache all responses to disk so reruns don't re-query

---
---
---

# Task J — TableShift Real Distribution Shift Experiment

## Agent Role
You are an experimental evaluation agent. Your job is to test the masking
pipeline on real tabular datasets with documented distribution shifts,
comparing against baseline TabPFN and Drift-Resilient TabPFN.

## Objective
Apply the SAE masking pipeline to TableShift benchmark datasets. Measure
whether masking spurious neurons improves OOD accuracy on real distribution
shifts, and compare to published baselines.

## Inputs
- TableShift datasets (download instructions below)
- `models/sae/best.pt` + `models/sae/corpus_normalization.json` (Task D)
- `results/task_e/neuron_hypotheses.csv` (Task E)
- `results/task_g/per_dataset_neuron_freq.h5` (Task G)
- Config: `configs/task_j.yaml`

## Config (`configs/task_j.yaml`)
```yaml
tableshift_dir: data/tableshift
output_dir: results/task_j
masking_threshold: 1.5    # Use best threshold from Task G
representations_layer: 11
sae_checkpoint: models/sae/best.pt
normalization_path: models/sae/corpus_normalization.json
```

## TableShift Dataset Download
```bash
pip install tableshift
python -c "
from tableshift import get_dataset
datasets = ['anes', 'diabetes_readmission', 'nhanes_lead',
            'college_scorecard', 'heloc', 'acsincome']
for name in datasets:
    ds = get_dataset(name)
    ds.to_csv(f'data/tableshift/{name}')
"
```

If TableShift is unavailable or any datasets fail to download, use the
following fallback datasets from OpenML that have documented temporal or
geographic distribution shifts:
- Dataset ID 40981 (eeg): temporal shift
- Dataset ID 1590 (adult income): income threshold shift
- Dataset ID 43898 (give_me_some_credit): financial crisis shift

Document in the report which datasets were used and why.

## Pipeline Per Dataset

For each TableShift dataset:

### Step 1 — Load train and test splits
TableShift provides explicit ID train and OOD test splits.
Also use the ID test split for measuring in-distribution accuracy.

### Step 2 — Extract representations and compute SAE activations
Same as Task G Step 1–2, but now using TableShift data.

### Step 3 — Compute spuriousness scores and mask
Use the per-dataset neuron frequencies from Task G to compute
cross-dataset inconsistency scores (already computed).
Apply masking at `masking_threshold` from config.

### Step 4 — Measure accuracy
Report:
- TabPFN baseline (no masking): ID accuracy and OOD accuracy
- TabPFN + masking: ID accuracy and OOD accuracy
- Literature baselines from TableShift paper (copy from paper, do not rerun)

## Output Files
```
results/task_j/
├── dataset_results.csv         # Per-dataset accuracy results
└── task_j_report.md            # Main report with comparison table
```

### `dataset_results.csv` columns
```
dataset_name, id_accuracy_tabpfn_baseline, ood_accuracy_tabpfn_baseline,
  id_accuracy_masked, ood_accuracy_masked, ood_improvement,
  id_degradation, n_neurons_masked, n_train, n_test_id, n_test_ood
```

### `task_j_report.md` content
- Comparison table: TabPFN baseline vs. TabPFN + masking vs. published methods
- Note: published baseline numbers are from TableShift paper / Drift-Resilient
  TabPFN paper — cite explicitly, do not claim to have run them
- Discussion of cases where masking helped vs. hurt

## Acceptance Criteria (checked by `validate.py --task J`)
- [ ] dataset_results.csv has >= 4 rows (at least 4 datasets evaluated)
- [ ] All accuracy values are in [0, 1]
- [ ] task_j_report.md exists and contains the comparison table
- [ ] OOD accuracy improvement is positive for at least 2/4 datasets
      (weaker criterion than synthetic — real data is harder)
- [ ] The report distinguishes clearly between re-run numbers
      and numbers copied from published papers
