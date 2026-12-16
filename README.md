# Agentomics

[![Paper](https://img.shields.io/badge/Paper-Bioinformatics%202026-2f5bd3?logo=googlescholar&logoColor=white&labelColor=1c1f24)](https://doi.org/10.1093/bioinformatics/btag250)
[![Release](https://img.shields.io/github/v/release/BioGeMT/agentomics-ml?label=Release&logo=github&logoColor=white&color=2f5bd3&labelColor=1c1f24)](https://github.com/BioGeMT/agentomics-ml/releases/latest)
[![PyPI](https://img.shields.io/pypi/v/agentomics?label=PyPI&logo=pypi&logoColor=white&color=2f5bd3&labelColor=1c1f24)](https://pypi.org/project/agentomics/)
[![Docker](https://img.shields.io/docker/v/biogemt/agentomics?sort=semver&label=Docker&logo=docker&logoColor=white&color=2f5bd3&labelColor=1c1f24)](https://hub.docker.com/r/biogemt/agentomics)
[![Docs](https://img.shields.io/badge/Docs-agentomics--ml-2f5bd3?logo=materialformkdocs&logoColor=white&labelColor=1c1f24)](https://biogemt.github.io/agentomics-ml/)
[![License: MIT](https://img.shields.io/badge/License-MIT-555555?labelColor=1c1f24)](LICENSE)

Agentomics is an autonomous agent for developing supervised machine learning models on biomedical datasets. Given a folder-based dataset and an optional task description, it explores the data, iterates on representations and model architectures inside Docker, and saves a trained model, standalone training and inference scripts, and Markdown and PDF reports.

**Published in *Bioinformatics* (ISMB 2026, Washington, DC).** See [Martinek *et al.* (2026)](https://doi.org/10.1093/bioinformatics/btag250) for results on protein engineering, drug discovery, and regulatory genomics benchmarks, including comparisons with human-developed models. Project site at [agentomicsml.com](https://agentomicsml.com/) and documentation at [biogemt.github.io/agentomics-ml](https://biogemt.github.io/agentomics-ml/).

## Desktop App

[![Download for macOS (.dmg)](https://img.shields.io/badge/macOS-.dmg-2f5bd3?style=for-the-badge&logo=apple&logoColor=white&labelColor=1c1f24)](https://github.com/BioGeMT/agentomics-ml/releases/latest/download/Agentomics-mac-arm64.dmg)
[![Download for Windows (.exe)](https://img.shields.io/badge/Windows-.exe-2f5bd3?style=for-the-badge&logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0id2hpdGUiPjxwYXRoIGQ9Ik0wIDBoNy40djcuNEgwem04LjYgMEgxNnY3LjRIOC42ek0wIDguNmg3LjRWMTZIMHptOC42IDBIMTZWMTZIOC42eiIvPjwvc3ZnPg%3D%3D&labelColor=1c1f24)](https://github.com/BioGeMT/agentomics-ml/releases/latest/download/Agentomics-windows-x64.exe)
[![Download for Linux (AppImage)](https://img.shields.io/badge/Linux-AppImage-2f5bd3?style=for-the-badge&logo=linux&logoColor=white&labelColor=1c1f24)](https://github.com/BioGeMT/agentomics-ml/releases/latest/download/Agentomics-linux-x86_64.AppImage)
[![Download for Linux (.deb)](https://img.shields.io/badge/Linux-.deb-2f5bd3?style=for-the-badge&logo=debian&logoColor=white&labelColor=1c1f24)](https://github.com/BioGeMT/agentomics-ml/releases/latest/download/Agentomics-linux-amd64.deb)

Installers target macOS (Apple Silicon), Windows (x64), and Linux (x64 / amd64). See [Releases](https://github.com/BioGeMT/agentomics-ml/releases) for version notes and the [desktop app guide](https://biogemt.github.io/agentomics-ml/developer/desktop-app/) for signing details.

The desktop app bundles the CLI, so a separate Python installation is not needed. [Docker](https://docs.docker.com/get-docker/) must be installed and running (Docker Desktop with Linux containers on Windows), and the first run downloads the `biogemt/agentomics` image.

1. Open **Settings** and connect ChatGPT (Codex) or add an OpenRouter API key.
2. Select **New Run** to try the built-in breast cancer example or pick a [prepared dataset folder](https://biogemt.github.io/agentomics-ml/user-guide/datasets/).
3. Choose the number of iterations and start the run.

## How It Works

<p align="center">
  <img src="https://raw.githubusercontent.com/BioGeMT/agentomics-ml/main/docs/assets/agentomics-overview.png" alt="Overview of the Agentomics model development workflow" width="65%">
</p>

1. Provide a folder-based training split (tabular data, images, or sequences), optional validation and test splits, and an optional task description or [supplementary materials](https://biogemt.github.io/agentomics-ml/user-guide/datasets/#supplementary-optional) such as dataset papers, helper scripts, or foundation-model notes.
2. Agentomics runs inside a Docker container with read-only dataset mounts, exploring the data, building representations, and iteratively training and evaluating models for classification or regression.
3. Each run outputs the best trained model, training and inference scripts, the conda environment, and Markdown and PDF reports. When a test split is provided, it stays hidden from the agent during development and is evaluated in a separate container afterward.

## Command-Line Interface

Install [Docker](https://docs.docker.com/get-docker/) and Python 3.12 or newer, then install the package:

```bash
pip install agentomics
```

Set a provider API key in your shell (or sign in locally with `codex login`):

```bash
export OPENROUTER_API_KEY="your-api-key"   # PowerShell: $env:OPENROUTER_API_KEY="your-api-key"
```

Download an example dataset and start an interactive run:

```bash
agentomics-download-dataset --dataset breast_cancer
agentomics-run --dataset breast_cancer
```

Use `agentomics-download-dataset --list` for other example datasets, `agentomics-run --list-models` to list models, and `--cpu-only` to run without a GPU. The CLI supports local Codex sign-in (`codex login`), provider API keys (OpenRouter, OpenAI, Anthropic, and OpenAI-compatible endpoints), and local models through Ollama. See [Installation](https://biogemt.github.io/agentomics-ml/getting-started/installation/), [LLM Providers](https://biogemt.github.io/agentomics-ml/configuration/providers/), [CLI Options](https://biogemt.github.io/agentomics-ml/configuration/cli-options/), and [Running Inference](https://biogemt.github.io/agentomics-ml/user-guide/inference/).

## Run Output Structure

Each completed run is written to `outputs/<agent_id>/`:

```text
outputs/<agent_id>/
├── best_iteration_snapshot/
│   ├── model_training/
│   │   ├── train.py
│   │   └── training_artifacts/
│   ├── model_inference/
│   │   └── inference.py
│   └── runtime_info/
│       └── environment.yml
├── run/
│   ├── shared/
│   │   ├── config.json
│   │   └── splits/
│   └── iteration_*/
└── reports/
    ├── all_iterations.md
    ├── all_iterations.pdf
    ├── best_iteration.md
    ├── best_iteration.pdf
    ├── markdown/
    │   └── iteration_N.md
    └── pdf/
        ├── iteration_N.pdf
        └── plots/
            └── all_iterations_metrics.png
```

Use `best_iteration_snapshot/` for inference or re-training. `run/` keeps the full iterative workspace, and `reports/` contains the all-iteration summary and per-iteration reports.

## Roadmap

Agentomics is in active development. Report bugs or suggest features in [GitHub Issues](https://github.com/BioGeMT/agentomics-ml/issues), read [CONTRIBUTING.md](CONTRIBUTING.md) to contribute, or [email us](mailto:martinekvlastimil95@gmail.com).

Planned work includes:

- Better local model support and configuration
- Remote GPU support for GCP

## Citation

If you use Agentomics in your work, please cite:

Martinek *et al.* (2026). *Agentomics: An Agentic System that Autonomously Develops Novel State-of-the-Art Solutions for Biomedical Machine Learning Tasks*. *Bioinformatics*. https://doi.org/10.1093/bioinformatics/btag250

## License

MIT. See [LICENSE](LICENSE).
