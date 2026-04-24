# Task F — Hypothesis Accuracy on Known-DGP Datasets

## Agent Role
You are an experimental evaluation agent. Your job is to test whether the
SAE's Lasso-selected neurons correctly identify the causal features of
synthetic datasets where ground truth is known.

## Objective
For each synthetic benchmark instance, run the full hypothesis generation
pipeline and measure how accurately the selected neurons recover the
known causal features vs. spurious vs. noise features.

## Inputs
- `models/sae/best.pt` + `models/sae/corpus_normalization.json` (Task D)
- `data/synthetic/` — all instances (Task C)
- `results/task_e/neuron_hypotheses.csv` (Task E)
- Config: `configs/task_f.yaml`

## Config (`configs/task_f.yaml`)
```yaml
synthetic_dir: data/synthetic
sae_checkpoint: models/sae/best.pt
normalization_path: models/sae/corpus_normalization.json
neuron_hypotheses_path: results/task_e/neuron_hypotheses.csv
output_dir: results/task_f
representations_layer: 11
lasso_alphas: [0.001, 0.01, 0.1]   # Grid search for best alpha
lasso_cv_folds: 5
n_instances_to_run: 200             # Use all instances
```

## Pipeline Per Instance

For each instance `c_id` in `benchmark_manifest.csv`:

### Step 1 — Extract TabPFN representations on synthetic data
Run TabPFN forward pass on the instance's train split (support set) and
test split (query set), extract layer_11 representations.
Apply corpus normalization from `corpus_normalization.json`.

### Step 2 — Compute SAE activations
Pass representations through the SAE encoder: `z = sae.encode(reps)`
Shape: (n_test_rows, sae_hidden_dim)

### Step 3 — Lasso feature selection
```python
from sklearn.linear_model import LassoCV
lasso = LassoCV(alphas=lasso_alphas, cv=lasso_cv_folds)
lasso.fit(z_train, y_train)   # z_train from train split representations
selected_neurons = np.where(lasso.coef_ != 0)[0]
```

### Step 4 — Map selected neurons to feature hypotheses
For each selected neuron:
- Look up `top_feature_idx` in `neuron_hypotheses.csv`
- The top_feature_idx gives the feature column in the normalized input
- Map back to the synthetic instance's feature columns
- Classify as: "causal", "spurious", or "noise" based on meta.json

### Step 5 — Compute precision and recall
```
precision = |selected ∩ causal| / |selected|
recall    = |selected ∩ causal| / |causal|
```
Where "selected" means the set of input features pointed to by selected
neurons (via top_feature_idx), and "causal" means ground-truth causal features.

Also compute:
- spurious_selection_rate = |selected ∩ spurious| / |spurious|
- noise_selection_rate    = |selected ∩ noise| / |noise|

## Output Files
```
results/task_f/
├── instance_results.csv        # Per-instance metrics
├── summary_by_config.csv       # Metrics averaged by DGP configuration
└── task_f_report.md            # Human-readable summary
```

### `instance_results.csv` columns
```
instance_id, n_causal, n_spurious, n_noise, spurious_correlation,
  n_train, noise_level, precision, recall, f1,
  spurious_selection_rate, noise_selection_rate,
  n_selected_neurons, best_lasso_alpha
```

### `task_f_report.md` content
- Mean precision/recall/F1 overall and stratified by spurious_correlation
- Table: how does precision change as spurious_correlation increases?
- How often is the spurious feature selected alongside causal features?

## Acceptance Criteria (checked by `validate.py --task F`)
- [ ] instance_results.csv has >= 190 rows (>= 95% of instances completed)
- [ ] Mean precision across all instances >= 0.50
- [ ] Mean recall across all instances >= 0.40
- [ ] spurious_selection_rate is measurably lower than causal recall
      (mean spurious_selection_rate < mean recall)
- [ ] task_f_report.md exists and references the main numeric results

---
---
---

# Task G — Spurious Neuron Masking OOD Experiment

## Agent Role
You are an experimental evaluation agent. Your job is to test whether
masking SAE neurons identified as spurious improves OOD accuracy on the
synthetic benchmark, while measuring the ID accuracy trade-off.

## Objective
For each synthetic benchmark instance:
1. Identify the neuron(s) most likely to encode the spurious feature
2. Mask those neurons (zero their activations)
3. Re-run prediction with the masked representations
4. Measure OOD accuracy with and without masking

This is the **primary result** of the paper.

## Inputs
- Same as Task F plus `results/task_e/neuron_hypotheses.csv`
- Config: `configs/task_g.yaml`

## Config (`configs/task_g.yaml`)
```yaml
synthetic_dir: data/synthetic
sae_checkpoint: models/sae/best.pt
normalization_path: models/sae/corpus_normalization.json
neuron_hypotheses_path: results/task_e/neuron_hypotheses.csv
output_dir: results/task_g
representations_layer: 11

# Masking thresholds to sweep
masking_thresholds: [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
  # Mask neurons with cross-dataset inconsistency score > threshold

# Spuriousness scoring method
spuriousness_method: cross_dataset_inconsistency
  # Options: cross_dataset_inconsistency, lasso_ablation, combined
```

## Spuriousness Score: Cross-Dataset Inconsistency

For each SAE neuron, its cross-dataset inconsistency score measures how
concentrated its activations are on a small number of datasets (suggesting
it encodes a dataset-specific artifact rather than a universal pattern).

```python
def cross_dataset_inconsistency(neuron_id, neuron_stats_df):
    """
    Higher score = more concentrated on few datasets = more likely spurious.
    Uses normalized entropy: 0 = uniform across datasets, 1 = fires in 1 dataset.
    """
    # Load per-dataset activation frequencies for this neuron
    # (computed during Task D from neuron_stats.csv)
    freq_by_dataset = get_per_dataset_freq(neuron_id)
    freq_array = np.array(list(freq_by_dataset.values()))
    freq_array = freq_array / (freq_array.sum() + 1e-10)  # normalize

    n_datasets = len(freq_array)
    entropy = -np.sum(freq_array * np.log(freq_array + 1e-10))
    max_entropy = np.log(n_datasets)
    normalized_entropy = entropy / max_entropy

    # Inconsistency = 1 - normalized_entropy
    return 1.0 - normalized_entropy
```

**Note:** Task D's neuron_stats.csv only has aggregate stats. You will need
to additionally compute per-dataset activation frequencies during this task.
Specifically, for each neuron and each dataset, compute the fraction of
test rows where the neuron activates. Save this to
`results/task_g/per_dataset_neuron_freq.h5` for reuse.

## Masking Pipeline

For each instance and each masking_threshold:

### Step 1 — Score all neurons by spuriousness
Compute `cross_dataset_inconsistency_score` for all neurons.
Neurons with score > masking_threshold are candidates for masking.

### Step 2 — Select neurons to mask for this instance
From candidate neurons, further filter to those whose `top_feature_idx`
(from neuron_hypotheses.csv) corresponds to a feature with high activation
in this specific instance's test representations. This instance-specific
filtering prevents masking neurons that don't fire at all on this data.

```python
# For this instance, compute mean activation per neuron
instance_mean_activation = z_test.mean(axis=0)  # shape: (sae_hidden_dim,)

# Neurons to mask: high inconsistency AND firing on this data
neurons_to_mask = [
    n for n in candidate_neurons
    if instance_mean_activation[n] > 0.1  # actually fires here
]
```

### Step 3 — Mask and predict
```python
# Baseline prediction (no masking)
z_test_unmasked = sae.encode(reps_test)
x_hat_unmasked  = sae.decode(z_test_unmasked)
y_pred_baseline = tabpfn_classify(x_hat_unmasked, support)

# Masked prediction
z_test_masked = z_test_unmasked.clone()
z_test_masked[:, neurons_to_mask] = 0.0
x_hat_masked  = sae.decode(z_test_masked)
y_pred_masked = tabpfn_classify(x_hat_masked, support)
```

**Important design note:** After masking neurons and decoding, you need to
re-run TabPFN classification using the decoded (masked) representations as
a replacement for the original representations. The cleanest implementation
patches the representations at the hook point and runs the remaining forward
pass. If this is architecturally awkward, an alternative is to train a
simple logistic regression on the SAE activations (masked vs. unmasked)
as a proxy classifier. Document which approach you use.

### Step 4 — Measure accuracy
```
id_accuracy_baseline  = accuracy on in-distribution test rows
                        (test rows where spurious correlation holds)
ood_accuracy_baseline = accuracy on OOD test rows
                        (test rows where spurious correlation is broken)
id_accuracy_masked    = same after masking
ood_accuracy_masked   = same after masking
```

For the synthetic benchmark, the full test set has broken spurious
correlation (by design from Task C). So:
- OOD test = the full Task C test split
- ID test = a synthetic "in-distribution" test where you re-introduce
  the same spurious correlation as in train (generate this within Task G)

## Output Files
```
results/task_g/
├── per_dataset_neuron_freq.h5     # Per-dataset activation frequencies
├── instance_results.csv           # Per-instance, per-threshold results
├── aggregate_curves.csv           # Mean ID/OOD accuracy by threshold
├── oracle_results.csv             # Upper bound: mask only true spurious neuron
└── task_g_report.md               # Main results report
```

### `instance_results.csv` columns
```
instance_id, masking_threshold, n_neurons_masked,
  id_accuracy_baseline, ood_accuracy_baseline,
  id_accuracy_masked, ood_accuracy_masked,
  ood_improvement, id_degradation,
  true_spurious_neuron_in_masked  # Boolean: did we mask the right neuron?
```

### Oracle results
Also compute an oracle condition: mask ONLY the neuron whose `top_feature_idx`
matches the ground-truth spurious feature column. This gives the upper bound
on OOD improvement and validates that masking the right neuron helps.

### `task_g_report.md` content
- Primary result table: mean OOD accuracy improvement at each threshold
- ID/OOD trade-off curve (describe figure to generate)
- Fraction of instances where true spurious neuron was masked
- Oracle vs. method comparison
- Cases where masking hurt: how many, why?

## Acceptance Criteria (checked by `validate.py --task G`)
- [ ] instance_results.csv has >= 190 rows × len(masking_thresholds) entries
- [ ] At the best threshold: mean OOD improvement > 0.02 (2 percentage points)
- [ ] At the best threshold: mean ID degradation < 0.05 (< 5 percentage points)
- [ ] Oracle OOD improvement > method OOD improvement (sanity check)
- [ ] oracle_results.csv exists with meaningful oracle improvement > 0.05
- [ ] task_g_report.md exists with the primary results table

---
---
---

# Task H — Cross-Dataset Neuron Universality Analysis

## Agent Role
You are an analysis agent. Your job is to identify SAE neurons that
activate consistently across many datasets and domains, providing evidence
that TabPFN's representations encode universal tabular concepts.

## Objective
Characterize which neurons are "universal" (fire across many diverse datasets)
vs. "specialized" (fire mainly on specific datasets or domains). Produce a
visualization and a ranked list of universal neurons with their hypothesis strings.

## Inputs
- `results/task_g/per_dataset_neuron_freq.h5` (from Task G, or recompute)
- `results/task_e/neuron_hypotheses.csv` (from Task E)
- `data/openml/manifest.csv` (from Task A)
- Config: `configs/task_h.yaml`

## Config (`configs/task_h.yaml`)
```yaml
per_dataset_freq_path: results/task_g/per_dataset_neuron_freq.h5
neuron_hypotheses_path: results/task_e/neuron_hypotheses.csv
manifest_path: data/openml/manifest.csv
output_dir: results/task_h
universality_threshold: 0.40   # Neuron fires in > 40% of datasets → universal
```

## Analysis Steps

### Step 1 — Compute universality score per neuron
```python
# universality_score = fraction of datasets where neuron fires at all
# (activation_frequency_in_dataset > 0.01, i.e., fires on at least 1% of rows)
universality_score[neuron] = mean(
    freq_in_dataset > 0.01 for dataset in all_datasets
)
```

### Step 2 — Domain-level activation heatmap
- Build a matrix: rows = neurons (top 100 by universality), columns = domain tags
- Cell value = mean activation frequency within that domain
- Normalize each column to [0, 1] for visual clarity
- Save as `results/task_h/universality_heatmap.png`

### Step 3 — Rank and describe universal neurons
Top 20 most universal neurons, each with:
- Neuron ID
- Universality score
- Hypothesis string (from Task E)
- Domains where it fires most strongly
- Domains where it fires least

### Step 4 — Neuron type categorization
Attempt to categorize the top-50 universal neurons into types based on
their hypothesis strings:
- "outlier_high": "feature X is Nσ above its column mean"
- "outlier_low":  "feature X is Nσ below its column mean"
- "magnitude":    "feature X deviates Nσ from mean (direction mixed)"
- "interaction":  mentions two features
- "diffuse":      diffuse pattern

Report the distribution of types among universal neurons.

## Output Files
```
results/task_h/
├── neuron_universality.csv     # Per-neuron universality score
├── universal_neurons.csv       # Top-50 universal neurons with descriptions
├── universality_heatmap.png    # Domain × neuron activation heatmap
└── task_h_report.md            # Summary report
```

### `universal_neurons.csv` columns
```
rank, neuron_id, universality_score, hypothesis_string, quality,
  top_domains, neuron_type_category
```

## Acceptance Criteria (checked by `validate.py --task H`)
- [ ] neuron_universality.csv has exactly hidden_dim rows
- [ ] At least 10 neurons have universality_score > universality_threshold
- [ ] universal_neurons.csv has >= 20 rows
- [ ] universality_heatmap.png exists and is >= 50KB
- [ ] At least 3 different neuron_type_categories represented
- [ ] task_h_report.md exists and references the universality counts
