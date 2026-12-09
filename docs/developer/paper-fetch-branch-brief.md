# Paper fetching: current state and test plan

## What main does today

Agentomics makes paper fetching available when `ASTA_API_KEY`, `S2_API_KEY`, and `UNPAYWALL_EMAIL` are set. During a run, the agent can choose to call `paper_fetch`; it is not called on a fixed schedule. Each call sends one query to Asta and asks for up to 10 papers by default. Agentomics then uses Semantic Scholar and existing open-access resolvers to look for PDFs.

Only PDFs that download successfully are returned to the agent. The normal tool does not report why other candidates failed, and it does not return their abstracts as a fallback. There is no separate per-run limit on the number of `paper_fetch` calls; the general agent request limit applies.

## Gaps we found

- **The search pool may be too small.** Asta returns at most 10 candidates per call by default, and there is no automatic second query or backfill after failed downloads.
- **Papers can be found but lost at download.** Existing tests reproduce a publisher `403` and an HTML verification page returned with `200`; both are dropped because they are not PDFs.
- **Failures are hard to diagnose.** The normal tool returns successful downloads but not the failed candidates, attempted URLs, or failure reasons.
- **The earlier benchmark measured download yield, not search recall.** PR #163 recorded 47 PDFs from 120 candidates with Unpaywall enabled and 39 without. It did not determine how many relevant papers Asta missed.

## What this branch will test

Run the same 29 queries: three for each of the eight execution stages (data exploration, data splitting, data representation, model architecture, model training, model inference, validation and evaluation, and prediction exploration), plus five general queries. Compare four variants:

1. Asta, up to 10 candidates.
2. Asta, up to 30 candidates.
3. Asta, up to 30 candidates, with OpenAIRE DOI lookup for additional full-text URLs.
4. OpenAIRE discovery, up to 30 candidates.

Each variant gets a fresh download directory, the same time budget, and a target of up to 10 readable PDFs. OpenAIRE is experimental in this branch; it is not enabled in the normal Agentomics paper-fetch tool.

## How we will compare them

The benchmark records candidates, identifiers, whether metadata was found, PDF attempts, failure reasons, readability, requests, and elapsed time. Mark relevance in `judgments.csv` while hiding its `variants` column, then use that column to see which approaches found each relevant paper. Use the generated report to compare:

- relevant papers among each variant's top 10 results;
- relevant, readable PDFs per query;
- queries with no readable PDFs;
- latency, request counts, and failure reasons.

Start with the `general_mirna_graph_models` smoke query. If the four variants run successfully, run the full 29-query set twice. These are retrieval benchmarks; they do not measure downstream model performance.

## Decision after the benchmark

If the larger Asta pool improves readable yield, consider increasing the production candidate limit. If OpenAIRE recovers Asta candidates, prioritize full-text resolution. If OpenAIRE discovery finds relevant papers missing from Asta, consider a second discovery source. Keep any selected production change separate from this measurement branch.
