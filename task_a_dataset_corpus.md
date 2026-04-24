# Task A — Dataset Corpus Builder

## Agent Role
You are a data engineering agent. Your job is to download, clean, and
standardize a large corpus of tabular classification datasets from OpenML
for use in downstream representation extraction and SAE training.

## Objective
Download 400–600 tabular binary and multiclass classification datasets from
OpenML. Standardize them into a consistent format. Save metadata for each
dataset. Produce a final manifest CSV listing all valid datasets.

## Inputs
- OpenML API (no key required for public datasets)
- Config: `configs/task_a.yaml`

## Config Specification (`configs/task_a.yaml`)
```yaml
output_dir: data/openml
manifest_path: data/openml/manifest.csv
min_samples: 100
max_samples: 10000
min_features: 4
max_features: 200
max_missing_fraction: 0.5
task_types: [binary, multiclass]
target_n_datasets: 500
random_seed: 42
openml_suite_ids: [99, 269, 337]  # OpenML-CC18, AutoML, TabZilla
```

## Implementation Steps

### Step 1 — Fetch candidate datasets
```python
import openml
# Query OpenML for datasets matching size constraints
# Use openml.datasets.list_datasets() with filters
# Also pull from benchmark suites via openml.study.get_suite()
```

### Step 2 — Download and validate each dataset
For each candidate dataset:
1. Download via `openml.datasets.get_dataset(did).get_data()`
2. Extract features X and target y
3. Apply inclusion filters (see Filters section)
4. Encode categoricals with OrdinalEncoder
5. Fill missing values with column median (float) or mode (categorical)
6. Normalize features to zero mean, unit variance (StandardScaler)
   — save scaler parameters in metadata for later recovery
7. Save to `data/openml/{dataset_id}.parquet` with columns:
   - feature_0, feature_1, ..., feature_N (float32)
   - target (int, 0-indexed class labels)
   - split (int: 0=train, 1=test, based on 80/20 stratified split)

### Step 3 — Record metadata
For each valid dataset, record in `manifest.csv`:
```
dataset_id, name, n_samples, n_features, n_classes, domain_tag,
  openml_task_id, missing_fraction_original, n_train, n_test,
  class_balance (entropy of class proportions), parquet_path
```

Domain tag inference rules (based on dataset name/description keywords):
- "medical" / "health" / "diabetes" / "heart" / "cancer" → "healthcare"
- "credit" / "bank" / "loan" / "finance" → "finance"
- "iris" / "wine" / "soil" / "plant" → "biology"
- "spam" / "email" → "nlp"
- else → "other"

### Step 4 — Train/test split consistency
Use `sklearn.model_selection.StratifiedShuffleSplit(test_size=0.2, random_state=42)`.
Store split assignment in the parquet `split` column.

## Filters (Exclude if Any Are True)
- n_samples < 100 or n_samples > 10,000
- n_features < 4 or n_features > 200
- n_classes > 10
- missing fraction in original data > 0.5
- target is not categorical (regression tasks)
- dataset is a duplicate of another (same name, different version — keep latest)
- after encoding, any feature has zero variance across the full dataset

## Output Files
```
data/openml/
├── manifest.csv              # One row per valid dataset
├── {dataset_id}.parquet      # One file per dataset
└── download_log.txt          # Errors, skipped datasets, reasons
```

## Acceptance Criteria (checked by `validate.py --task A`)
- [ ] manifest.csv exists and has >= 400 rows
- [ ] Every parquet path in manifest.csv resolves to an existing file
- [ ] Every parquet file has columns: feature_*, target, split
- [ ] All feature columns are float32
- [ ] No NaN values in any parquet file
- [ ] target column contains only integers in range [0, n_classes-1]
- [ ] split column contains only 0 or 1
- [ ] n_train / (n_train + n_test) is in range [0.75, 0.85] for every dataset
- [ ] At least 3 domain tags represented with >= 20 datasets each
- [ ] download_log.txt exists (may be empty if no errors)

## Error Handling
- If OpenML API is unavailable, retry 3 times with exponential backoff
- If a dataset fails to download, log to download_log.txt and continue
- Never crash the entire pipeline on a single dataset failure
- If fewer than 400 datasets pass filters, log a warning and continue anyway

## Notes for Agent
- Do NOT store raw (unnormalized) features — normalized is required for SAE
- The parquet files will be loaded by Task B, so column naming must be exact
- Run the validator before declaring the task complete
- Estimated runtime: 30–90 minutes depending on API speed
