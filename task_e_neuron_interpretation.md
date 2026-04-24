# Task E — Programmatic Neuron Interpretation

## Agent Role
You are an analysis agent. Your job is to automatically generate a
natural language hypothesis string for each SAE neuron by analyzing
which input features most reliably distinguish the neuron's top-activating
rows from random rows. You will also classify each neuron as "clean"
(good candidate for hypothesis) or "diffuse" (unclear pattern, needs LLM).

## Objective
For each SAE neuron, produce:
1. A structured characterization (top feature, directionality, z-score)
2. A natural language hypothesis string
3. A quality classification (clean / diffuse / dead)
4. A monosemanticity score

These outputs are the primary deliverable reviewed at Human Gate 1.

## Inputs
- `models/sae/best.pt` (from Task D)
- `results/task_d/top_activations/neuron_{i}.json` (from Task D)
- `data/openml/manifest.csv` (from Task A)
- `data/openml/{dataset_id}.parquet` (from Task A)
- Config: `configs/task_e.yaml`

## Config Specification (`configs/task_e.yaml`)
```yaml
top_activations_dir: results/task_d/top_activations
output_dir: results/task_e
manifest_path: data/openml/manifest.csv
parquet_dir: data/openml

n_top_rows: 20         # Use top-20 activating rows per neuron
n_random_rows: 20      # Compare to 20 random non-activating rows
min_zscore_clean: 1.5  # Min mean |z-score| for "clean" classification
dead_neuron_max_freq: 0.001  # Neurons firing in < 0.1% of rows are dead

# Monosemanticity scoring
top_feature_dominance_threshold: 0.6  # Top feature accounts for >60% of
                                        # total |z-score| signal → monosemantic
```

## Algorithm: Per-Neuron Characterization

For each neuron `i`:

### Step 1 — Load top-activating rows
Load `neuron_i.json`. Each row entry has `dataset_id`, `row_idx`,
`activation_value`, `feature_values`, `feature_zscores`.

Also load 20 random rows from the same datasets (not in the top-20)
as a contrast set.

### Step 2 — Compute feature-level signal
For each feature `j` in the top-activating rows:
```
mean_abs_zscore[j] = mean(|z_score[j]|) across top-20 rows
mean_zscore[j]     = mean(z_score[j]) across top-20 rows  (signed)
std_zscore[j]      = std(z_score[j]) across top-20 rows
contrast_zscore[j] = mean_abs_zscore[j] - mean(|z_score[j]|) in random rows
```

Rank features by `contrast_zscore[j]` (descending).

### Step 3 — Determine directionality of top feature
```
top_feature = argmax(contrast_zscore)
top_mean_z  = mean_zscore[top_feature]
top_std_z   = std_zscore[top_feature]

if top_mean_z > 0.5:   direction = "above_mean"
elif top_mean_z < -0.5: direction = "below_mean"
else:                   direction = "mixed"

# Sign consistency: what fraction of top rows have z > 0?
sign_consistency = mean(z_score[top_feature] > 0 for row in top_rows)
```

### Step 4 — Compute monosemanticity score
```
total_signal = sum(contrast_zscore[j] for all j)
top_feature_share = contrast_zscore[top_feature] / max(total_signal, 1e-8)

monosemanticity_score = top_feature_share  # In [0, 1]
```

### Step 5 — Classify neuron quality
```
if activation_frequency < dead_neuron_max_freq:
    quality = "dead"
elif mean_abs_zscore[top_feature] < min_zscore_clean:
    quality = "diffuse"
elif monosemanticity_score < top_feature_dominance_threshold:
    quality = "diffuse"
else:
    quality = "clean"
```

### Step 6 — Generate hypothesis string
Use the following template logic:

```python
def generate_hypothesis(top_feature, direction, mean_abs_z, second_feature=None,
                         second_direction=None, interaction_score=None):
    feat_name = f"feature_{top_feature}"

    # Univariate hypothesis
    if direction == "above_mean":
        h = f"{feat_name} is {mean_abs_z:.1f}σ above its column mean"
    elif direction == "below_mean":
        h = f"{feat_name} is {mean_abs_z:.1f}σ below its column mean"
    else:
        h = f"{feat_name} deviates {mean_abs_z:.1f}σ from its column mean (direction mixed)"

    # Add interaction if second feature also has strong signal
    if second_feature is not None and interaction_score > 0.3:
        second_name = f"feature_{second_feature}"
        if second_direction == "above_mean":
            h += f", and {second_name} is also elevated"
        elif second_direction == "below_mean":
            h += f", while {second_name} is unusually low"

    return h

# For diffuse neurons, generate a different string:
# "Multiple features deviate from their means simultaneously (diffuse pattern)"

# For dead neurons:
# "Neuron did not activate on any training examples"
```

## Output Files
```
results/task_e/
├── neuron_hypotheses.csv         # One row per neuron (main output)
├── gate1_neuron_review.html      # Visual review report for Human Gate 1
└── quality_summary.json          # Counts by quality class
```

### `neuron_hypotheses.csv` columns
```
neuron_id, hypothesis_string, quality, monosemanticity_score,
  top_feature_idx, top_feature_direction, top_feature_mean_abs_z,
  top_feature_contrast_z, top_feature_sign_consistency,
  second_feature_idx, second_feature_direction,
  activation_frequency, mean_activation_when_active
```

### `gate1_neuron_review.html` — Human review report
Generate an HTML report with:
1. Summary stats (total neurons, counts by quality class, mean monosemanticity)
2. A random sample of 50 neurons (stratified: 20 clean, 20 diffuse, 10 dead)
3. For each sampled neuron:
   - Neuron ID and hypothesis string
   - Quality classification and monosemanticity score
   - A mini table showing top-5 activating rows with their feature z-scores
     (highlight the top feature column)
   - A bar chart of mean |z-score| by feature (top 10 features shown)

The report should be self-contained HTML (inline CSS, base64 images).
Reviewers should be able to open it in a browser and see everything
without additional dependencies.

Use matplotlib to generate the bar charts, save as base64 PNG, embed inline.

## Acceptance Criteria (checked by `validate.py --task E`)
- [ ] neuron_hypotheses.csv exists with exactly hidden_dim rows
- [ ] No null values in: neuron_id, hypothesis_string, quality,
      monosemanticity_score, top_feature_idx
- [ ] quality column contains only: "clean", "diffuse", "dead"
- [ ] monosemanticity_score is in [0, 1] for all neurons
- [ ] At least 20% of neurons are classified as "clean"
- [ ] At most 10% of neurons are classified as "dead"
- [ ] gate1_neuron_review.html exists, is >= 50KB (non-trivial content),
      and contains exactly 50 neuron entries

## Notes for Agent
- The HTML report is reviewed by a human before Phase 3 begins. Make it
  genuinely readable — not just data dumps. The reviewer is checking whether
  hypothesis strings are accurate descriptions of what the neuron detects.
- "Mixed direction" neurons are not failures — they may detect outlier-ness
  regardless of direction. Don't over-penalize them.
- Feature indices in hypotheses refer to the position in the normalized
  feature vector, not the original dataset columns. This is expected —
  interpretation is cross-dataset.
- If fewer than 20% of neurons are "clean", do not try to fix it here.
  Flag it prominently in the HTML report for the human to decide.
