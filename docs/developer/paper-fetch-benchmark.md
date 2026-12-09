# Paper fetch benchmark

This benchmark compares four retrieval variants on the same query set:

- `asta_top10`: current Asta search depth.
- `asta_top30`: larger Asta candidate pool.
- `asta_top30_openaire_recovery`: the same Asta pool, with OpenAIRE DOI lookup for additional full-text URLs.
- `openaire_top30`: OpenAIRE Graph discovery.

Every variant gets a fresh PDF directory, a limit of 10 readable papers, and the same per-variant time budget. The budget covers discovery, metadata lookup, and PDF resolution/download. OpenAIRE is experimental here; it is not enabled in the Agentomics paper-fetch tool.

## Run

Use the existing `agentomics:dev` image. Pass credentials as options, use already-exported values, or omit missing options to be prompted securely. If proxy variables are set in the shell, the script forwards them into Docker. OpenAIRE Graph requests do not need a key. The script runs the smoke query first, checks that all four variants produced results without variant-level errors, then runs the full 29-query set twice:

```bash
bash scripts/run_paper_fetch_benchmark.sh run \
  --asta-api-key 'YOUR_ASTA_API_KEY' \
  --s2-api-key 'YOUR_S2_API_KEY' \
  --unpaywall-email 'YOUR_EMAIL' \
  --output-root outputs/paper-fetch-run
```

Replace the example credential values before running. `--timeout` sets the per-request timeout in seconds and defaults to 120, matching the production paper-fetch timeout. Literal values in command arguments may be saved in shell history and visible in process listings; the secure prompts avoid that exposure. The script creates a timestamped output directory under `outputs/` if `--output-root` is omitted. Keep the output directory with the PR so results can be reviewed and reproduced. Do not commit provider credentials.

## Review results

The output contains `plan.json`, `results.csv`, `candidate_outcomes.csv`, `judgments.csv`, `summary.md`, and downloaded PDFs. `judgments.csv` records which variants found each paper. `results.csv` reports per-query, per-variant durations for discovery, metadata lookup, OpenAIRE DOI recovery, PDF processing, and the total run; it also reports readable PDF counts. PDF processing includes URL resolution, downloads, and readability checks. `candidate_outcomes.csv` links each candidate and downloaded file to its variant. URLs are saved without query parameters so temporary access tokens are not recorded.

When assigning relevance, hide the `variants` column and fill `relevant` with `1` or `0` based on that query's criteria. After labeling, use `variants` to see which approaches found each relevant paper. The regenerated summary compares relevant papers in the top 10 and relevant readable PDFs per approach, alongside total readable PDFs. Known papers are matched by DOI or PMCID first, then normalized title. Rebuild the summary without making provider calls:

```bash
bash scripts/run_paper_fetch_benchmark.sh report outputs/paper-fetch-run/full
```

Use relevant papers in the top 10 for discovery coverage and relevant readable papers per query for end-to-end yield. Also report zero-readable queries, latency, request counts, and per-query results. The fixed known-paper list is a spot check, not complete relevance ground truth.
