# Environment Variables

Configure Agentomics-ML using environment variables or a `.env` file.

## Setting Variables

### Option 1: Export in Shell

```bash
export OPENROUTER_API_KEY="your-key-here"
agentomics-run
```

### Option 2: .env File

Create a `.env` file in the project root:

```bash
cp .env.example .env
# Edit .env with your values
```

The Python launcher forwards exported provider variables and automatically
passes a `.env` file from the current directory to Docker.

## LLM Provider Keys

At least one API key is required:

| Variable | Provider | Get Key |
|----------|----------|---------|
| `OPENROUTER_API_KEY` | OpenRouter | [openrouter.ai](https://openrouter.ai/) |
| `TRUSTEDROUTER_API_KEY` | TrustedRouter | [trustedrouter.com](https://trustedrouter.com/) |
| `OPENAI_API_KEY` | OpenAI | [platform.openai.com](https://platform.openai.com/) |
| `ANTHROPIC_API_KEY` | Anthropic | [console.anthropic.com](https://console.anthropic.com/) |

The Codex provider uses `codex login` and reads `~/.codex/auth.json`. Ollama does not use an API key, but set `OLLAMA_BASE_URL` so the provider is selectable.

### Provisioning Key (Optional)

If you use `--use-provisioning-key`, set:

| Variable | Description |
|----------|-------------|
| `PROVISIONING_OPENROUTER_API_KEY` | OpenRouter provisioning key used to mint temporary keys |

### Example

```bash
# .env file
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxx
```

## Paper Fetching

To enable paper fetching, set all three variables below. Export them in your
shell or add them to `.env`; `agentomics-run` forwards them into Docker.
If any value is missing or blank, the tool is not offered to the agent.

| Variable | Purpose |
|----------|---------|
| `ASTA_API_KEY` | Authenticate Asta MCP search requests. This is separate from the Semantic Scholar key. |
| `S2_API_KEY` | Authenticate Semantic Scholar batch requests for paper identifiers and PDF metadata. |
| `UNPAYWALL_EMAIL` | Contact email sent with Unpaywall DOI lookups. |

Crossref and the repository resolvers do not require additional credentials.

```bash
# Set all three to enable paper fetching
# ASTA_API_KEY=your_asta_key
# S2_API_KEY=your_semantic_scholar_key
# UNPAYWALL_EMAIL=you@your-institution.org
```

See [Fetching Scientific Papers](../user-guide/running-agent.md#fetching-scientific-papers)
for the retrieval flow and its limitations.

## Weights & Biases (W&B)

Enable experiment tracking and logging:

| Variable | Description |
|----------|-------------|
| `WANDB_API_KEY` | Your W&B API key |
| `WANDB_PROJECT_NAME` | Project name for runs |
| `WANDB_ENTITY` | Team or username |
| `WANDB_RUN_GROUP` | Optional group for runs |
| `WANDB_JOB_TYPE` | Optional job type for runs |
| `WANDB_NAME` | Optional run name (default: the agent ID) |

### Example

```bash
# .env file
WANDB_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxx
WANDB_PROJECT_NAME=agentomics-experiments
WANDB_ENTITY=my-team
```

Get your W&B API key at [wandb.ai/authorize](https://wandb.ai/authorize).

## Proxy Settings

For corporate networks or firewalls:

| Variable | Description |
|----------|-------------|
| `HTTP_PROXY` | HTTP proxy URL |
| `HTTPS_PROXY` | HTTPS proxy URL |
| `NO_PROXY` | Hosts to bypass proxy |

### Example

```bash
# .env file
HTTP_PROXY=http://proxy.company.com:8080
HTTPS_PROXY=http://proxy.company.com:8080
NO_PROXY=localhost,127.0.0.1
```

See [Proxy Settings](../developer/proxy-settings.md) for Docker proxy configuration.

## Ollama Configuration

Set `OLLAMA_BASE_URL` to make the Ollama provider selectable (e.g.
`http://localhost:11434/v1`). The actual server URL is read from the `Ollama`
entry's `base_url` in `src/agentomics/utils/providers/configured_providers.yaml` — if your
Ollama server is not at the default `http://localhost:11434/v1`, edit that entry
to match.

## GPU Configuration

| Variable | Description |
|----------|-------------|
| `CUDA_VISIBLE_DEVICES` | Specify which GPUs to use |

### Example

```bash
# Use only GPU 0
export CUDA_VISIBLE_DEVICES=0

# Use GPUs 0 and 1
export CUDA_VISIBLE_DEVICES=0,1
```

## Complete .env Example

```bash
# LLM Provider (choose one or more)
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxx
# TRUSTEDROUTER_API_KEY=your_trustedrouter_key
# OPENAI_API_KEY=sk-xxxxxxxxxxxx
# ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxx

# Paper fetching (optional)
# ASTA_API_KEY=your_asta_key
# S2_API_KEY=your_semantic_scholar_key
# UNPAYWALL_EMAIL=you@your-institution.org

# Weights & Biases (optional)
WANDB_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxx
WANDB_PROJECT_NAME=agentomics
WANDB_ENTITY=my-team

# Proxy (optional)
# HTTP_PROXY=http://proxy.company.com:8080
# HTTPS_PROXY=http://proxy.company.com:8080
# NO_PROXY=localhost,127.0.0.1

# Ollama (optional) — enables the Ollama provider; set the server URL in
# src/agentomics/utils/providers/configured_providers.yaml if it differs from the default
# OLLAMA_BASE_URL=http://localhost:11434/v1
```

## Security Notes

!!! warning "Keep Keys Secret"
    - Never commit `.env` to version control
    - `.env` is already in `.gitignore`
    - Use environment-specific keys for production

## Variable Precedence

1. Command-line arguments (highest)
2. Environment variables
3. `.env` file
4. Default values (lowest)
