# Paper fetch benchmark

This benchmark compares four retrieval variants on the same query set:

- `asta_top10`: current Asta search depth.
- `asta_top30`: larger Asta candidate pool.
- `asta_top30_openaire_recovery`: the same Asta pool, with OpenAIRE DOI lookup for additional full-text URLs.
- `openaire_top30`: OpenAIRE Graph discovery.

Every variant gets a fresh PDF directory, a limit of 10 readable papers, and the same per-variant time budget. OpenAIRE is experimental here; it is not enabled in the Agentomics paper-fetch tool.

## Run

Use the existing `agentomics:dev` image with the branch mounted into `/repository`. Export the credentials needed by Asta and the existing resolvers (`ASTA_API_KEY`, `S2_API_KEY`, and `UNPAYWALL_EMAIL`) in your shell. OpenAIRE Graph requests do not need a key.

Run one smoke query first:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD:/repository" -w /repository -e PYTHONPATH=/repository/src \
  -e ASTA_API_KEY -e S2_API_KEY -e UNPAYWALL_EMAIL \
  --entrypoint /opt/conda/envs/agentomics-env/bin/python agentomics:dev \
  -m scripts.benchmark_paper_fetch \
  --queries scripts/paper_fetch_queries.toml \
  --query-id general_mirna_graph_models \
  --output outputs/paper-fetch-smoke
```

Run the full query set twice in a new output directory:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD:/repository" -w /repository -e PYTHONPATH=/repository/src \
  -e ASTA_API_KEY -e S2_API_KEY -e UNPAYWALL_EMAIL \
  --entrypoint /opt/conda/envs/agentomics-env/bin/python agentomics:dev \
  -m scripts.benchmark_paper_fetch \
  --queries scripts/paper_fetch_queries.toml \
  --repeats 2 \
  --output outputs/paper-fetch-full
```

The benchmark refuses to overwrite a non-empty output directory. Keep the output directory with the PR so results can be reviewed and reproduced. Do not commit provider credentials.

## Review results

The output contains `plan.json`, `results.csv`, `candidate_outcomes.csv`, `judgments.csv`, `summary.md`, and downloaded PDFs. Candidate outcomes record the source, whether metadata was found, identifiers, PDF attempts, failure reasons, and readability. URLs are saved without query parameters so temporary access tokens are not recorded.

Review `judgments.csv` without using the `variants` column. Fill `relevant` with `1` or `0` for each paper based on that query's criteria. Known papers are matched by DOI or PMCID first, then normalized title. Rebuild the summary without making provider calls:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD:/repository" -w /repository -e PYTHONPATH=/repository/src \
  --entrypoint /opt/conda/envs/agentomics-env/bin/python agentomics:dev \
  -m scripts.benchmark_paper_fetch --report-only outputs/paper-fetch-full
```

Use relevant papers in the top 10 for discovery coverage and relevant readable papers per query for end-to-end yield. Also report zero-readable queries, latency, request counts, and per-query results. The fixed known-paper list is a spot check, not complete relevance ground truth.
