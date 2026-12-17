# Preparing Datasets

Agentomics-ML uses folder-based dataset splits. Each split has an `input/`
folder with the data files and a `labels.csv` file with labels.

## Quick Setup

Create a folder in `datasets/` with your data:

```text
datasets/my_dataset/
├── train/
│   ├── input/              # Required: data files
│   └── labels.csv          # Required: id,label
├── validation/             # Optional
│   ├── input/
│   └── labels.csv
├── test/                   # Optional; held out from the agent
│   ├── input/
│   └── labels.csv
├── supplementary/          # Optional: dataset-level source materials
├── metadata.json           # Optional if --task-type is provided
└── dataset_description.md  # Optional domain context
```

The optional `test/` split is stored with the dataset, but is excluded from the
agent worker's mounts and agent-facing prepared data. After model development,
Agentomics mounts it read-only in a separate evaluation container and evaluates
only the best iteration against it.
Additional top-level directories whose names start with `test` are handled the
same way and evaluated separately.

## Split Requirements

### input/

The `input/` folder can contain any files in any format — the agent's generated
training and inference scripts interpret the contents. The system does not
enforce a specific mapping between IDs and input data; the agent figures out
how to load data for each ID based on the format it finds.

Common patterns:

- **Tabular data**: `input/` contains a CSV or parquet file. IDs are row
  identifiers within that file (e.g. a patient ID column).
  ```text
  train/input/data.csv       # all samples in one file
  ```
- **Per-sample files** (images, audio, etc.): `input/` contains a subdirectory
  with one file per sample. IDs are typically filename stems.
  ```text
  train/input/images/img_001.png, img_002.png, ...
  ```

Make the relationship between IDs and data obvious so the agent can infer it.
For example, use filename stems as IDs for file datasets, or include an ID
column in tabular files that matches `labels.csv`.

### labels.csv

Every labeled split must include `labels.csv` with exactly these columns:

```csv
id,label
sample-1,cancer
sample-2,no_cancer
```

Requirements:

- `id` is required, non-empty, and unique within the split
- `label` is required and non-empty
- Extra columns are not supported
- Train and validation IDs must not overlap
- Classification labels may be friendly strings; preparation maps them to integer class IDs
- Regression labels must be numeric values

### supplementary/ Optional

Supporting/supplementary materials (PDFs, papers, helper scripts, foundation model docs or weights, ...) can be placed in a `supplementary/` folder inside the dataset directory (as a sibling to the train folder). The supplementary folder is made available to the agent as a read-only folder and the agent can copy any files into its working directory.

You can describe what the supplementary folder contains and how it relates to
the task in `supplementary/README.md` to help the agent use it effectively.
Documents meant to be read (papers, notes, method descriptions) work best as text files or as PDFs under 5 MB. Data files can be any size.

#### Using existing / foundation models

To make models available to the agent, copy the models or their docs
into the dataset's `supplementary/` folder before starting the run.
If you put model weights or other large files in the supplementary/ folder, the agent might copy them multiple times during the run and their full copies might be present multiple times in the exported runs. To reduce disk use, it is recommended to provide code snippets that will download the models on-demand into `~/.cache` (e.g. using huggingface).
Agentomics ships documentation for a set of foundation models, covering protein
(ESM-2), DNA (DNABERT-2, HyenaDNA, Nucleotide Transformer, Nucleotide
Transformer v2), RNA (RiNALMo), and molecule (ChemBERTa, MoLFormer-XL). Use
`agentomics-add-supplementary` to attach one model or the full catalog to a
dataset:

```bash
# Attach one model
agentomics-add-supplementary --model ESM-2 --dataset-dir datasets/<your_dataset>

# Attach all bundled models
agentomics-add-supplementary --all --dataset-dir datasets/<your_dataset>
```

This writes the selected model documentation and the foundation model README into
`datasets/<your_dataset>/supplementary/foundation_models/`, leaving the rest of
the dataset's `supplementary/` folder untouched. The `--model` and `--all`
options are mutually exclusive. Model names are case-insensitive;
`agentomics-add-supplementary --help` lists the available ones.

#### Note on using supplementary + forking

Forked runs use the dataset referenced by the source run config. If you change
dataset files after a run, start a fresh run when you need that changed data to
be part of the experiment.

### input/ structure

The top-level entries in `train/input/` are recorded at dataset preparation
time and define the split interface. All splits must have matching top-level
`input/` files and folders: `validation/input/` and `test/input/` are validated
against `train/input/` during preparation, and the agent cannot add, remove, or
rename top-level `input/` entries during the split step. Files inside matching
top-level folders may differ between splits, which supports datasets where each
split contains different sample files.

For per-sample file datasets (images, audio, etc.), place files inside a
subdirectory rather than directly under `input/`:

```text
# Correct — subdirectory contents may differ between splits
train/input/images/cat_01.png, cat_02.png
validation/input/images/cat_03.png

# Wrong — top-level files must match exactly across splits
train/input/cat_01.png, cat_02.png
validation/input/cat_03.png          # fails: different top-level files
```

### validation/ Optional

If `validation/` is not provided, the agent creates train and validation split
folders from `train/` during the run.

### test/ Optional

The hidden test split is used only for final evaluation. Keep it under
`datasets/<dataset>/test/`. The run excludes it from the agent-facing prepared
dataset, then automatically evaluates the best iteration on it after training.

### metadata.json Optional

Agentomics does not infer task type from generic input files. If you do not
provide `metadata.json`, pass `--task-type classification` or
`--task-type regression` to `agentomics-run` (generation datasets
always need `metadata.json`, see below), or select the task type when
prompted in an interactive run. For classification datasets, Agentomics derives
class IDs from `labels.csv`.

Example:

```json
{
  "task_type": "classification",
  "positive_class": "cancer",
  "negative_class": "no_cancer"
}
```

### dataset_description.md Optional

Any domain information can help the agent understand your data. You may include how IDs in
`labels.csv` relate to data in `input/` (e.g., row identifiers in a CSV, or
filename stems). The agent discovers this during exploration, but providing it
can be helpful.

```markdown
# Gene Expression Dataset

This dataset contains RNA-seq expression levels from tumor samples.

## Features
- Input files contain log2 TPM expression values
- Samples are from breast cancer patients

## Target
- `label`: tumor subtype (Basal, Her2, LumA, LumB, Normal)

## Data format
`input/` contains a single CSV with a `patient_id` column and expression value columns.
Each ID in `labels.csv` matches the `patient_id` column in the input CSV.

## Notes
- Data is already normalized
- Consider models that handle high-dimensional data
```

## Generation Datasets

In a generation dataset, the model generates one or more outputs
for each request, such as the answer to a question. Each split
holds the requests in `input/requests.jsonl` and the expected outputs in
`references.jsonl`, next to `input/`:

```text
datasets/cogs/
├── train/
│   ├── input/
│   │   └── requests.jsonl
│   └── references.jsonl
├── validation/
├── test/
├── metadata.json           # Required
└── dataset_description.md
```

Each line in `input/requests.jsonl` has a unique string `id`. An optional
`output_count` overrides the dataset default for that request. Supply an
`input` to transform a starting sample, a `condition` to guide generation,
both, or neither for unconditional generation. Each supplied field contains
exactly one inline JSON `value` or file `path` relative to `input/`.
Requests cannot have a top-level `value` or `path`.

```jsonl
{"id": "q1", "output_count": 3}
{"id": "q2", "condition": {"value": "watercolor"}}
{"id": "q3", "input": {"path": "images/q3.png"}}
{"id": "q4", "input": {"path": "images/q4.png"}, "condition": {"value": "watercolor"}}
```

Each line in `references.jsonl` has its own `id`, a `request_id` and a
top-level `value` or `path`. Reference files must stay inside the split
directory and outside `input/`.

```jsonl
{"id": "ref-4", "request_id": "q4", "path": "targets/q4.png"}
```

When Agentomics writes a split, it copies only the files referenced by its
selected requests and references. The model writes `predictions.jsonl` in the
same form as the references, with one record for each output. Both
`exact_match` and `output_schema` require inline prediction values.

For inline text outputs, `metadata.json` can select the `exact_match` scorer as follows.

```json
{
  "task_type": "generation",
  "task_metadata": {
    "scorer": "exact_match",
    "output_schema": {"type": "string"}
  }
}
```

- `scorer` selects how predictions are scored. `exact_match` scores a request
  as the fraction of its outputs that equal one of its references. `distribution`
  evaluates generated 1D numeric vectors (inline JSON arrays or `.npy` files)
  against the reference distribution per request and macro-averages across
  requests; it requires at least 2 references and `output_count >= 2` per request.
- `split_mode` (optional) selects the split unit: `by_request` holds out entire
  requests across train and validation, while `by_sample` partitions reference
  samples across train and validation while sharing requests with identical
  inputs and conditions. When omitted, Agentomics infers `by_sample` if a
  provided `validation/` split shares any request IDs with `train/` (and
  `by_request` otherwise), or lets the split agent choose one mode consistently
  across all split folders when creating the split.
- `distribution_scale` (for `distribution` scorer) sets the positive RBF kernel
  bandwidth scale for `MMD`. When a `validation/` split is provided, Agentomics
  calibrates it automatically from within-request distances in `train/` if omitted;
  when no `validation/` split is provided, set it explicitly.
- `output_format` (optional, defaults to `inline`) controls how predictions
  store their payloads. Use `inline` for JSON values, `file` for paths, or
  `either` to allow both forms. The selected scorer must support the format.
- `output_schema` (optional) is a JSON Schema that every inline output value
  must satisfy. It requires `output_format: "inline"`. References to other
  schemas must resolve within the schema.
- `output_count` (optional, default 1) is the number of outputs per request.

`agentomics-download-dataset --dataset cogs` downloads the COGS semantic parsing
benchmark in this layout.

## Flat CSV Files

If your data is in flat CSV files with features and labels in one table, you can
place them directly in the dataset directories. Agentomics converts them inside
the run workspace when the run starts; your source CSV files are not modified.

```text
datasets/my_dataset/
├── train.csv
├── validation.csv          # optional
├── test.csv                # optional, held out from the agent
├── metadata.json
└── dataset_description.md  # optional
```

Only these CSV names are auto-detected: `train.csv`, optional `validation.csv`,
and `test.csv` for hidden test data. Multiple hidden test sets use the
folder-based format described above.

For CSV datasets, `metadata.json` should identify the label column and task type:

```json
{
  "task_type": "classification",
  "label_column": "target",
  "id_column": "sample_id"
}
```

`id_column` is optional. If it is absent, Agentomics generates sample IDs. In
interactive runs, Agentomics can ask for the dataset `label_column`; in
non-interactive runs, add it to `metadata.json`.

The label column in the source CSV can have any name. During conversion it is
written as `label` in `labels.csv`, which is the required column name for the
folder-based format.

## Prepared Dataset Structure

Your source `datasets/<name>/` folder is mounted read-only and is never
modified. When a run starts, Agentomics prepares the public `train` and
`validation` splits into the run workspace, converting labels to
`id,numeric_label`:

```text
outputs/<agent_id>/run/shared/splits/split_0/
├── train/
│   ├── input/
│   └── labels.csv          # id,numeric_label
└── validation/
    ├── input/
    └── labels.csv          # id,numeric_label
```

For classification tasks, the run config's `task_metadata` field contains
`label_to_scalar`, the mapping from original labels to class IDs. The held-out `test/` split
is excluded from the agent's mounts and prepared separately in a temporary
directory for the post-run evaluation.

## Example Datasets

List available example datasets:

```bash
agentomics-download-dataset --list
```

Download one example dataset:

```bash
agentomics-download-dataset --dataset digits_images
```

Download all registered examples:

```bash
agentomics-download-dataset --all
```

Useful small examples are available for different input types:

- `breast_cancer` - tabular CSV input generated from scikit-learn
- `digits_images` - PNG image files generated from scikit-learn digits
- `spoken_digits` - WAV audio files from the Free Spoken Digit Dataset

The files inside `input/` can use different formats. Agentomics asks the agent
to inspect `input/` and generate loading code that maps each `labels.csv` `id`
to its sample data.

### Tabular Example

Use one table with an ID column:

```text
train/
├── input/
│   └── data.csv
└── labels.csv
```

`labels.csv.id` should match the `id` column in `input/data.csv`.

### Image Example

Use one file per sample inside an image subdirectory:

```text
train/
├── input/
│   └── images/
│       ├── img_001.png
│       └── img_002.png
└── labels.csv
```

`labels.csv.id` should match the image filename stem, for example `img_001`
maps to `input/images/img_001.png`.

### Audio Example

Use one file per sample inside an audio subdirectory:

```text
train/
├── input/
│   └── audio/
│       ├── sample_001.wav
│       └── sample_002.wav
└── labels.csv
```

`labels.csv.id` should match the audio filename stem, for example `sample_001`
maps to `input/audio/sample_001.wav`.

## Validate Before a Run (Optional)

Check that a dataset satisfies the format contract without launching a run.
`agentomics-check-dataset` runs the same preparation and validation the agent
would, on the host and without Docker, then reports the result. Your dataset is
never modified.

```bash
agentomics-check-dataset --dataset-dir path/to/my_dataset
```

## Common Issues

### "Required split folder is missing or incomplete"

Check that `train/input/` exists and that `train/labels.csv` is present.

### "labels.csv is invalid"

Check that `labels.csv` has `id` and `label` columns, no duplicate or empty
IDs, and non-empty labels.

### "metadata.json is required"

Pass `--task-type classification` or `--task-type regression`, or add a
`metadata.json` file with `task_type`.

## Next Steps

- [Running the Agent](running-agent.md) - Use your dataset
- [Understanding Outputs](outputs.md) - See what the agent produces
