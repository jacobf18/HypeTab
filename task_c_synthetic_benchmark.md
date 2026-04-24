# Task C — Synthetic Spurious Correlation Benchmark Generator

## Agent Role
You are a data generation agent. Your job is to create a controlled benchmark
of synthetic tabular datasets where ground-truth spurious and causal features
are known. This benchmark is the primary evaluation for Tasks F and G.

## Objective
Generate 200+ synthetic dataset instances across a grid of DGP configurations.
Each instance has known causal features, known spurious features, and
train/test splits where the spurious correlation is present in train and absent
in test. Save ground-truth labels for use in evaluation.

## Inputs
- Config: `configs/task_c.yaml`
- No external data required

## Config Specification (`configs/task_c.yaml`)
```yaml
output_dir: data/synthetic
random_seed: 42

dgp_grid:
  n_causal_features: [3, 5, 8]
  n_spurious_features: [1, 2]
  n_noise_features: [5, 10]
  spurious_correlation: [0.5, 0.7, 0.9]   # ρ in train split
  n_samples_train: [200, 500]
  n_samples_test: 300                      # Fixed for all configs
  noise_level: [0.1, 0.3]                  # Label noise fraction

n_instances_per_config: 5    # Random seeds per DGP configuration
```

## DGP Specification

### Causal data generating process
```python
def generate_dataset(n_causal, n_spurious, n_noise, rho_spurious,
                     n_train, n_test, noise_level, seed):
    rng = np.random.default_rng(seed)

    # 1. Generate causal features (standard normal)
    X_causal_train = rng.standard_normal((n_train, n_causal))
    X_causal_test  = rng.standard_normal((n_test,  n_causal))

    # 2. Generate true labels from causal features only
    #    Linear combination + threshold → binary label
    beta = rng.standard_normal(n_causal)
    beta = beta / np.linalg.norm(beta)  # Unit norm coefficients
    logits_train = X_causal_train @ beta
    logits_test  = X_causal_test  @ beta
    # Add noise
    p_train = sigmoid(logits_train + rng.standard_normal(n_train) * noise_level)
    p_test  = sigmoid(logits_test  + rng.standard_normal(n_test)  * noise_level)
    y_train = (p_train > 0.5).astype(int)
    y_test  = (p_test  > 0.5).astype(int)

    # 3. Generate spurious features
    #    Train: correlated with y via ρ
    #    Test:  independent standard normal (correlation broken)
    X_spur_train = np.zeros((n_train, n_spurious))
    X_spur_test  = rng.standard_normal((n_test, n_spurious))
    for j in range(n_spurious):
        noise_j = rng.standard_normal(n_train)
        X_spur_train[:, j] = (rho_spurious * y_train +
                               np.sqrt(1 - rho_spurious**2) * noise_j)

    # 4. Generate pure noise features (independent of y in both splits)
    X_noise_train = rng.standard_normal((n_train, n_noise))
    X_noise_test  = rng.standard_normal((n_test,  n_noise))

    # 5. Concatenate: causal | spurious | noise
    X_train = np.hstack([X_causal_train, X_spur_train, X_noise_train])
    X_test  = np.hstack([X_causal_test,  X_spur_test,  X_noise_test])

    # 6. Return with ground truth feature labels
    feature_labels = (
        ['causal'] * n_causal +
        ['spurious'] * n_spurious +
        ['noise'] * n_noise
    )
    return X_train, y_train, X_test, y_test, beta, feature_labels
```

### Feature column naming
Columns: `feature_0` through `feature_{n_total-1}` (causal first, then
spurious, then noise — order is part of ground truth).

## Output Files

### Per-instance files
```
data/synthetic/
├── instances/
│   ├── {instance_id}_train.parquet   # X_train + y_train column
│   ├── {instance_id}_test.parquet    # X_test + y_test column
│   └── {instance_id}_meta.json       # Ground truth metadata (see below)
└── benchmark_manifest.csv            # One row per instance
```

### Metadata JSON per instance (`{instance_id}_meta.json`)
```json
{
  "instance_id": "c001",
  "n_causal": 5,
  "n_spurious": 1,
  "n_noise": 10,
  "n_total_features": 16,
  "spurious_correlation_train": 0.9,
  "n_train": 200,
  "n_test": 300,
  "noise_level": 0.1,
  "seed": 42,
  "beta": [0.32, -0.45, ...],
  "feature_labels": ["causal", "causal", ..., "spurious", "noise", ...],
  "causal_feature_indices": [0, 1, 2, 3, 4],
  "spurious_feature_indices": [5],
  "noise_feature_indices": [6, 7, ..., 15],
  "empirical_train_spurious_correlation": 0.887,
  "empirical_test_spurious_correlation": 0.031
}
```

### Benchmark manifest CSV
```
instance_id, n_causal, n_spurious, n_noise, spurious_correlation,
  n_train, n_test, noise_level, seed, train_path, test_path, meta_path
```

## Validation Checks (run inline, not just in validate.py)
After generating each instance, verify:
1. `empirical_train_spurious_correlation` is within ±0.1 of target ρ
2. `empirical_test_spurious_correlation` is within [-0.05, 0.05]
3. Class balance in train is not more extreme than 80/20
4. Causal features have nonzero correlation with y_train

If any check fails for an instance, regenerate with seed+1000 (up to 3 retries),
then log a warning if still failing.

## Acceptance Criteria (checked by `validate.py --task C`)
- [ ] benchmark_manifest.csv has >= 200 rows
- [ ] All parquet and meta paths in manifest resolve to existing files
- [ ] For >= 95% of instances: |empirical_train_spur_corr - target_ρ| < 0.15
- [ ] For >= 95% of instances: |empirical_test_spur_corr| < 0.1
- [ ] DGP grid is fully covered (at least 1 instance per config combination)
- [ ] No NaN values in any parquet file
- [ ] feature_labels in each meta.json has length == n_total_features

## Notes for Agent
- The empirical test spurious correlation check is critical — if it fails,
  the masking experiment (Task G) has no ground truth to evaluate against
- Do not shuffle column order from the defined causal|spurious|noise layout —
  ground truth indices depend on this ordering
- Instance IDs should be zero-padded strings: "c001", "c002", etc.
- Total generation should complete in < 5 minutes
