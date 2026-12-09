from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
import re
import statistics
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
import pypdfium2 as pdfium
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from agentomics.tools.openaire_client import (
    OpenAIREPaper,
    find_openaire_papers_by_doi,
    normalize_doi,
    normalize_pmcid,
    search_openaire_papers,
)
from agentomics.tools.paper_fetch_tool import (
    AstaPaperSearchResult,
    PaperDownloadResult,
    _get_semantic_scholar_metadata,
    download_papers_detailed,
    search_asta_papers,
)


ASTA_TOP10 = "asta_top10"
ASTA_TOP30 = "asta_top30"
ASTA_OPENAIRE_RECOVERY = "asta_top30_openaire_recovery"
OPENAIRE_DISCOVERY = "openaire_top30"
VARIANT_NAMES = (ASTA_TOP10, ASTA_TOP30, ASTA_OPENAIRE_RECOVERY, OPENAIRE_DISCOVERY)
DEFAULT_QUERY_FILE = Path(__file__).with_name("paper_fetch_queries.toml")
DEFAULT_CANDIDATE_LIMIT = 30
DEFAULT_TARGET_READABLE_PAPERS = 10
DEFAULT_TIMEOUT_SECONDS = 120
DEFAULT_TIME_BUDGET_SECONDS = 120


@dataclass(frozen=True)
class PaperFetchQuery:
    query_id: str
    category: str
    keywords: str
    relevance_criteria: str
    known_papers: tuple[dict[str, str], ...]


class RequestCounter:
    def __init__(self) -> None:
        self.count = 0

    async def __call__(self, _request: httpx.Request) -> None:
        self.count += 1


def load_queries(path: Path) -> list[PaperFetchQuery]:
    with path.open("rb") as query_file:
        payload = tomllib.load(query_file)
    queries = []
    seen_ids = set()
    for row in payload.get("queries", []):
        query_id = str(row.get("id", "")).strip()
        if not query_id or query_id in seen_ids:
            raise ValueError(f"Query IDs must be present and unique: {query_id!r}")
        seen_ids.add(query_id)
        keywords = str(row.get("keywords", "")).strip()
        criteria = str(row.get("relevance_criteria", "")).strip()
        if not keywords or not criteria:
            raise ValueError(f"Query {query_id!r} needs keywords and relevance criteria")
        known_papers = tuple(
            {
                key: str(value).strip()
                for key, value in paper.items()
                if key in {"title", "doi", "pmcid"} and value
            }
            for paper in row.get("known_papers", [])
        )
        queries.append(
            PaperFetchQuery(
                query_id=query_id,
                category=str(row.get("category", "uncategorized")),
                keywords=keywords,
                relevance_criteria=criteria,
                known_papers=known_papers,
            )
        )
    if not queries:
        raise ValueError(f"No queries found in {path}")
    return queries


async def run_benchmark(
    queries: list[PaperFetchQuery],
    output_dir: Path,
    *,
    repeats: int,
    timeout: float,
    time_budget: float,
) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pdfs").mkdir()
    _write_plan(output_dir / "plan.json", queries, repeats, timeout, time_budget)

    summary_rows = []
    candidate_rows = []
    total_runs = len(queries) * repeats * len(VARIANT_NAMES)
    completed_runs = 0
    print(
        f"Starting benchmark: {len(queries)} queries, {repeats} repeats, "
        f"{len(VARIANT_NAMES)} variants ({total_runs} runs)",
        flush=True,
    )
    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": "Agentomics paper-fetch benchmark/1.0"},
        event_hooks={"request": []},
    ) as client:
        for query in queries:
            for repeat in range(1, repeats + 1):
                for variant in VARIANT_NAMES:
                    run_number = completed_runs + 1
                    print(
                        f"[{run_number}/{total_runs}] Starting {query.query_id} "
                        f"repeat {repeat}/{repeats}: {variant}",
                        flush=True,
                    )
                    result_row, rows = await _run_variant(
                        client,
                        query,
                        variant,
                        repeat,
                        output_dir / "pdfs" / query.query_id / f"repeat_{repeat}" / variant,
                        timeout=timeout,
                        time_budget=time_budget,
                    )
                    summary_rows.append(result_row)
                    candidate_rows.extend(rows)
                    completed_runs += 1
                    print(
                        f"[{completed_runs}/{total_runs}] Finished {query.query_id} "
                        f"repeat {repeat}/{repeats}: {variant}; "
                        f"candidates={result_row['candidate_count']}, "
                        f"readable_pdfs={result_row['readable_count']}, "
                        f"elapsed={result_row['elapsed_seconds']:.1f}s, "
                        f"failures={result_row['failure_reasons']}",
                        flush=True,
                    )

    _canonicalize_identities(candidate_rows)
    _write_rows(output_dir / "results.csv", summary_rows)
    _write_rows(output_dir / "candidate_outcomes.csv", candidate_rows)
    _write_judgments(output_dir / "judgments.csv", queries, candidate_rows)
    write_summary(output_dir)


async def _run_variant(
    client: httpx.AsyncClient,
    query: PaperFetchQuery,
    variant: str,
    repeat: int,
    output_dir: Path,
    *,
    timeout: float,
    time_budget: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    counter = RequestCounter()
    started = time.monotonic()
    deadline = started + time_budget
    search_calls = 0
    source = "asta" if variant in {ASTA_TOP10, ASTA_TOP30, ASTA_OPENAIRE_RECOVERY} else "openaire"
    papers: list[AstaPaperSearchResult] = []
    metadata: dict[str, dict[str, Any]] = {}
    identifiers: dict[str, dict[str, str]] = {}
    additional_urls: dict[str, list[str]] = {}
    stage_seconds = {
        "discovery_seconds": 0.0,
        "metadata_seconds": 0.0,
        "openaire_recovery_seconds": 0.0,
        "pdf_processing_seconds": 0.0,
    }
    client_hooks = client.event_hooks["request"]
    client_hooks.append(counter)

    try:
        if variant in {ASTA_TOP10, ASTA_TOP30, ASTA_OPENAIRE_RECOVERY}:
            limit = 10 if variant == ASTA_TOP10 else DEFAULT_CANDIDATE_LIMIT
            search_calls += 1
            stage_started = time.monotonic()
            try:
                papers = await asyncio.wait_for(
                    search_asta_papers(query.keywords, limit=limit, timeout=timeout),
                    timeout=_remaining_budget(deadline),
                )
            finally:
                stage_seconds["discovery_seconds"] = round(time.monotonic() - stage_started, 3)
            stage_started = time.monotonic()
            try:
                metadata = await asyncio.wait_for(
                    _get_semantic_scholar_metadata(client, [paper.paper_id for paper in papers]),
                    timeout=_remaining_budget(deadline),
                )
            finally:
                stage_seconds["metadata_seconds"] = round(time.monotonic() - stage_started, 3)
            extra_urls: dict[str, list[str]] = {}
            if variant == ASTA_OPENAIRE_RECOVERY:
                stage_started = time.monotonic()
                try:
                    doi_to_records = await asyncio.wait_for(
                        find_openaire_papers_by_doi(
                            client,
                            [str((metadata.get(paper.paper_id, {}).get("externalIds") or {}).get("DOI", ""))
                             for paper in papers],
                        ),
                        timeout=_remaining_budget(deadline),
                    )
                finally:
                    stage_seconds["openaire_recovery_seconds"] = round(time.monotonic() - stage_started, 3)
                for paper in papers:
                    doi = normalize_doi(
                        str((metadata.get(paper.paper_id, {}).get("externalIds") or {}).get("DOI", ""))
                    )
                    if doi:
                        extra_urls[paper.paper_id] = _unique_urls(
                            url for record in doi_to_records.get(doi, []) for url in record.urls
                        )
            identifiers = {
                paper.paper_id: _metadata_identifiers(metadata.get(paper.paper_id, {}))
                for paper in papers
            }
            additional_urls = extra_urls
        else:
            search_calls += 1
            stage_started = time.monotonic()
            try:
                records = await asyncio.wait_for(
                    search_openaire_papers(client, query.keywords, DEFAULT_CANDIDATE_LIMIT),
                    timeout=_remaining_budget(deadline),
                )
            finally:
                stage_seconds["discovery_seconds"] = round(time.monotonic() - stage_started, 3)
            papers = [_paper_from_openaire(record) for record in records]
            metadata = {
                record.record_id: _metadata_from_openaire(record)
                for record in records
            }
            identifiers = {
                record.record_id: {"doi": record.dois[0] if record.dois else "", "pmcid": record.pmcids[0] if record.pmcids else ""}
                for record in records
            }
            additional_urls = {record.record_id: list(record.urls) for record in records}

        if source == "asta":
            # Asta uses the MCP client outside this HTTPX client; count its search call explicitly.
            counter.count += search_calls
        stage_started = time.monotonic()
        try:
            result = await download_papers_detailed(
                papers,
                destination=output_dir,
                timeout=timeout,
                metadata_by_paper_id=metadata,
                additional_urls_by_paper_id=additional_urls,
                target_readable_papers=DEFAULT_TARGET_READABLE_PAPERS,
                deadline=deadline,
                pdf_is_readable=_pdf_is_readable,
                request_hook=counter,
            )
        finally:
            stage_seconds["pdf_processing_seconds"] = round(time.monotonic() - stage_started, 3)
    except Exception as error:
        if source == "asta":
            counter.count += search_calls
        elapsed = time.monotonic() - started
        if isinstance(error, asyncio.TimeoutError):
            failure = "time_budget"
        else:
            failure = f"variant_error:{type(error).__name__}"
        error_detail = _sanitize_error_detail(_exception_chain(error))
        failed_outcomes = [
            PaperDownloadResult(paper=paper, file_path=None, failure_reason=failure)
            for paper in papers
        ]
        rows = [
            _candidate_row(
                query, variant, repeat, source, rank, outcome,
                identifiers.get(outcome.paper.paper_id, {}),
                bool(metadata.get(outcome.paper.paper_id)),
            )
            for rank, outcome in enumerate(failed_outcomes, start=1)
        ]
        return ({
            "query_id": query.query_id,
            "repeat": repeat,
            "variant": variant,
            "source": source,
            "candidate_count": len(papers),
            "readable_count": 0,
            "zero_readable": 1,
            "elapsed_seconds": round(elapsed, 3),
            "http_requests": counter.count,
            "search_calls": search_calls,
            "failure_reasons": json.dumps({failure: 1}),
            "error_detail": error_detail,
            **stage_seconds,
        }, rows)
    finally:
        client_hooks.remove(counter)
    elapsed = time.monotonic() - started
    outcomes = [
        _candidate_row(
            query, variant, repeat, source, rank, outcome,
            identifiers.get(outcome.paper.paper_id, {}),
            bool(metadata.get(outcome.paper.paper_id)),
        )
        for rank, outcome in enumerate(result, start=1)
    ]
    readable_count = sum(row["readable"] == 1 for row in outcomes)
    return (
        {
            "query_id": query.query_id,
            "repeat": repeat,
            "variant": variant,
            "source": source,
            "candidate_count": len(papers),
            "readable_count": readable_count,
            "zero_readable": int(readable_count == 0),
            "elapsed_seconds": round(elapsed, 3),
            "http_requests": counter.count,
            "search_calls": search_calls,
            "failure_reasons": _failure_counts(outcomes),
            "error_detail": "",
            **stage_seconds,
        },
        outcomes,
    )


def _candidate_row(
    query: PaperFetchQuery,
    variant: str,
    repeat: int,
    source: str,
    rank: int,
    outcome: PaperDownloadResult,
    identifiers: dict[str, str],
    metadata_found: bool,
) -> dict[str, Any]:
    return {
        "query_id": query.query_id,
        "repeat": repeat,
        "variant": variant,
        "source": source,
        "rank": rank,
        "source_id": outcome.paper.paper_id,
        "title": outcome.paper.title,
        "year": outcome.paper.year or "",
        "doi": identifiers.get("doi", ""),
        "pmcid": identifiers.get("pmcid", ""),
        "metadata_found": int(metadata_found),
        "identity": _identity(identifiers.get("doi", ""), identifiers.get("pmcid", ""), outcome.paper.title),
        "readable": int(outcome.downloaded),
        "file_path": str(outcome.file_path) if outcome.file_path else "",
        "failure_reason": outcome.failure_reason or "",
        "attempt_results": "|".join(attempt.result for attempt in outcome.attempts),
        "attempt_urls": "|".join(_redact_url(attempt.url) for attempt in outcome.attempts),
    }


def _metadata_identifiers(metadata: dict[str, Any]) -> dict[str, str]:
    external_ids = metadata.get("externalIds") or {}
    return {
        "doi": normalize_doi(str(external_ids.get("DOI", ""))) or "",
        "pmcid": normalize_pmcid(str(external_ids.get("PubMedCentral", ""))) or "",
    }


def _remaining_budget(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise asyncio.TimeoutError
    return remaining


def _sanitize_error_detail(message: str) -> str:
    message = " ".join(message.split())
    for name in ("ASTA_API_KEY", "S2_API_KEY", "UNPAYWALL_EMAIL"):
        if value := os.getenv(name):
            message = message.replace(value, "[REDACTED]")
    message = re.sub(r"(https?://[^\s?]+)\?[^\s]+", r"\1?[REDACTED]", message)
    return message[:500]


def _exception_chain(error: BaseException) -> str:
    details = []
    seen = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(current).strip()
        details.append(f"{type(current).__name__}: {message}" if message else type(current).__name__)
        current = current.__cause__ or current.__context__
    return " <- ".join(details)


def _metadata_from_openaire(record: OpenAIREPaper) -> dict[str, Any]:
    external_ids = {}
    if record.dois:
        external_ids["DOI"] = record.dois[0]
    if record.pmcids:
        external_ids["PubMedCentral"] = record.pmcids[0]
    return {
        "paperId": record.record_id,
        "externalIds": external_ids,
        "openAccessPdf": {"url": record.urls[0]} if record.urls else {},
    }


def _paper_from_openaire(record: OpenAIREPaper) -> AstaPaperSearchResult:
    return AstaPaperSearchResult(
        paper_id=record.record_id,
        title=record.title,
        year=record.year,
    )


def _pdf_is_readable(path: Path) -> bool:
    try:
        with pdfium.PdfDocument(path) as document:
            if len(document) == 0:
                return False
        reader = PdfReader(path)
        return bool(reader.pages)
    except (OSError, pdfium.PdfiumError, PyPdfError, ValueError):
        return False


def _write_plan(path: Path, queries: list[PaperFetchQuery], repeats: int, timeout: float, budget: float) -> None:
    payload = {
        "purpose": "Compare paper discovery and full-text recovery approaches on paired queries.",
        "variants": list(VARIANT_NAMES),
        "repeats": repeats,
        "candidate_limit": DEFAULT_CANDIDATE_LIMIT,
        "target_readable_papers": DEFAULT_TARGET_READABLE_PAPERS,
        "request_timeout_seconds": timeout,
        "time_budget_seconds_per_variant": budget,
        "relevance_instructions": "Judge relevance using each query's criteria without looking at the variant column.",
        "queries": [
            {
                "id": query.query_id,
                "category": query.category,
                "keywords": query.keywords,
                "relevance_criteria": query.relevance_criteria,
                "known_papers": list(query.known_papers),
            }
            for query in queries
        ],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def _write_judgments(path: Path, queries: list[PaperFetchQuery], candidates: list[dict[str, Any]]) -> None:
    query_by_id = {query.query_id: query for query in queries}
    grouped = {}
    for row in candidates:
        key = (row["query_id"], row["identity"])
        existing = grouped.get(key)
        if existing is None:
            query = query_by_id[row["query_id"]]
            existing = {
                "query_id": row["query_id"],
                "category": query.category,
                "relevance_criteria": query.relevance_criteria,
                "identity": row["identity"],
                "title": row["title"],
                "doi": row["doi"],
                "pmcid": row["pmcid"],
                "variants": set(),
                "known": int(_matches_known_paper(row, query.known_papers)),
                "relevant": "",
            }
            grouped[key] = existing
        existing["variants"].add(row["variant"])

    rows = [
        {**row, "variants": "|".join(sorted(row["variants"]))}
        for row in grouped.values()
    ]
    rows.sort(key=lambda row: (row["query_id"], row["title"].casefold()))
    _write_rows(path, rows)


def _canonicalize_identities(candidates: list[dict[str, Any]]) -> None:
    """Use any DOI/PMCID observed for a title to merge cross-source duplicates."""
    identity_by_title: dict[tuple[str, str], tuple[int, str]] = {}
    for row in candidates:
        title_key = (row["query_id"], _normalize_title(row["title"]))
        priority = 2 if row["identity"].startswith("doi:") else 1 if row["identity"].startswith("pmcid:") else 0
        current = identity_by_title.get(title_key)
        if current is None or priority > current[0]:
            identity_by_title[title_key] = (priority, row["identity"])
    for row in candidates:
        key = (row["query_id"], _normalize_title(row["title"]))
        row["identity"] = identity_by_title[key][1]


def write_summary(output_dir: Path) -> None:
    with (output_dir / "plan.json").open(encoding="utf-8") as plan_file:
        plan = json.load(plan_file)
    with (output_dir / "results.csv").open(encoding="utf-8", newline="") as results_file:
        results = list(csv.DictReader(results_file))
    with (output_dir / "candidate_outcomes.csv").open(encoding="utf-8", newline="") as candidates_file:
        candidates = list(csv.DictReader(candidates_file))
    with (output_dir / "judgments.csv").open(encoding="utf-8", newline="") as judgments_file:
        judgments = list(csv.DictReader(judgments_file))

    judgment_by_identity = {
        (row["query_id"], row["identity"]): row
        for row in judgments
    }
    lines = [
        "# Paper Fetch Results",
        "",
        "We compared four search and download approaches using the same search phrases. Each approach had a fresh download folder and the same time limit.",
        "",
        "A readable PDF is one that opens in Agentomics' PDF readers. Before using the relevance numbers, mark each paper in `judgments.csv` as relevant (`1`) or not relevant (`0`). Hide the `variants` column while judging. Then run with `--report-only` to update this report.",
        "",
        "## Results by search",
        "",
        "| Search | Approach | Papers found | Relevant in top 10 | PDFs that opened | Relevant PDFs | Known papers found | No readable PDFs | Discovery (s) | Metadata (s) | OpenAIRE recovery (s) | PDF processing (s) | Total (s) | Requests | Searches | Download problems |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for result in results:
        matching = [
            row for row in candidates
            if row["query_id"] == result["query_id"]
            and row["variant"] == result["variant"]
            and row["repeat"] == result["repeat"]
        ]
        relevant_readable = sum(
            row["readable"] == "1"
            and judgment_by_identity.get((row["query_id"], row["identity"]), {}).get("relevant") == "1"
            for row in matching
        )
        relevant_top10 = sum(
            int(row["rank"]) <= 10
            and judgment_by_identity.get((row["query_id"], row["identity"]), {}).get("relevant") == "1"
            for row in matching
        )
        known_found = sum(
            judgment_by_identity.get((row["query_id"], row["identity"]), {}).get("known") == "1"
            for row in matching
        )
        failures = _parse_failure_counts(result.get("failure_reasons", "{}"))
        failure_text = ", ".join(f"{name}={count}" for name, count in sorted(failures.items())) or "—"
        lines.append(
            f"| {result['query_id']} (r{result['repeat']}) | {result['variant']} | "
            f"{result['candidate_count']} | {relevant_top10} | {result['readable_count']} | "
            f"{relevant_readable} | {known_found} | "
            f"{result['zero_readable']} | {float(result.get('discovery_seconds', 0)):.1f} | "
            f"{float(result.get('metadata_seconds', 0)):.1f} | "
            f"{float(result.get('openaire_recovery_seconds', 0)):.1f} | "
            f"{float(result.get('pdf_processing_seconds', 0)):.1f} | "
            f"{float(result['elapsed_seconds']):.1f} | "
            f"{result['http_requests']} | {result['search_calls']} | {failure_text} |"
        )

    lines.extend(["", "## Overall comparison", "", "| Approach | Relevant in top 10 per search | PDFs that opened per search | Relevant PDFs per search | Searches with no PDFs | Discovery (s) | Metadata (s) | OpenAIRE recovery (s) | PDF processing (s) | Median total (s) | 95th percentile total (s) | Requests per search |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for variant in plan["variants"]:
        rows = [row for row in results if row["variant"] == variant]
        if not rows:
            continue
        latencies = [float(row["elapsed_seconds"]) for row in rows]
        relevant = []
        relevant_top10_counts = []
        for row in rows:
            matching = [
                candidate for candidate in candidates
                if candidate["query_id"] == row["query_id"]
                and candidate["repeat"] == row["repeat"]
                and candidate["variant"] == variant
                and candidate["readable"] == "1"
            ]
            relevant.append(sum(
                judgment_by_identity.get((candidate["query_id"], candidate["identity"]), {}).get("relevant") == "1"
                for candidate in matching
            ))
            discovered = [
                candidate for candidate in candidates
                if candidate["query_id"] == row["query_id"]
                and candidate["repeat"] == row["repeat"]
                and candidate["variant"] == variant
                and int(candidate["rank"]) <= 10
            ]
            relevant_top10_counts.append(sum(
                judgment_by_identity.get((candidate["query_id"], candidate["identity"]), {}).get("relevant") == "1"
                for candidate in discovered
            ))
        lines.append(
            f"| {variant} | {_mean(relevant_top10_counts):.2f} | "
            f"{_mean(float(row['readable_count']) for row in rows):.2f} | "
            f"{_mean(relevant):.2f} | {sum(int(row['zero_readable']) for row in rows)} | "
            f"{_mean(float(row.get('discovery_seconds', 0)) for row in rows):.1f} | "
            f"{_mean(float(row.get('metadata_seconds', 0)) for row in rows):.1f} | "
            f"{_mean(float(row.get('openaire_recovery_seconds', 0)) for row in rows):.1f} | "
            f"{_mean(float(row.get('pdf_processing_seconds', 0)) for row in rows):.1f} | "
            f"{statistics.median(latencies):.1f} | {_percentile(latencies, 0.95):.1f} | "
            f"{_mean(float(row['http_requests']) for row in rows):.1f} |"
        )
    lines.extend(["", "## Search phrases used", "", "The searches cover all eight Agentomics workflow stages, plus five general searches.", "", "| Workflow stage | Search phrase | What counts as relevant |", "| :--- | :--- | :--- |"])
    for query in plan["queries"]:
        lines.append(
            f"| {query['category']} | {query['keywords']} | {query['relevance_criteria']} |"
        )
    lines.append("")
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _matches_known_paper(row: dict[str, Any], known_papers: tuple[dict[str, str], ...]) -> bool:
    doi = normalize_doi(str(row.get("doi", "")))
    pmcid = normalize_pmcid(str(row.get("pmcid", "")))
    title = _normalize_title(str(row.get("title", "")))
    for known in known_papers:
        known_doi = normalize_doi(known.get("doi", ""))
        known_pmcid = normalize_pmcid(known.get("pmcid", ""))
        if known_doi and doi == known_doi:
            return True
        if known_pmcid and pmcid == known_pmcid:
            return True
        if known.get("title") and title == _normalize_title(known["title"]):
            return True
    return False


def _normalize_title(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _identity(doi: str, pmcid: str, title: str) -> str:
    if normalized_doi := normalize_doi(doi):
        return f"doi:{normalized_doi}"
    if normalized_pmcid := normalize_pmcid(pmcid):
        return f"pmcid:{normalized_pmcid}"
    normalized_title = _normalize_title(title)
    return f"title:{normalized_title}" if normalized_title else f"title_hash:{hashlib.sha256(title.encode()).hexdigest()}"


def _redact_url(value: str) -> str:
    parts = urlsplit(value)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _unique_urls(values) -> list[str]:
    return list(dict.fromkeys(value for value in values if isinstance(value, str) and value))


def _failure_counts(rows: list[dict[str, Any]]) -> str:
    counts = {}
    for row in rows:
        reasons = [
            reason for reason in row["attempt_results"].split("|")
            if reason and reason != "downloaded"
        ]
        if not reasons and row["failure_reason"]:
            reasons = [row["failure_reason"]]
        for reason in set(reasons):
            counts[reason] = counts.get(reason, 0) + 1
    return json.dumps(counts, sort_keys=True)


def _parse_failure_counts(value: str) -> dict[str, int]:
    try:
        parsed = json.loads(value or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _mean(values) -> float:
    numbers = list(values)
    return statistics.fmean(numbers) if numbers else 0.0


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * percentile)))
    return ordered[index]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare paper discovery and download-yield variants.")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERY_FILE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--query-id", action="append", default=[])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--time-budget-seconds", type=float, default=DEFAULT_TIME_BUDGET_SECONDS)
    parser.add_argument("--report-only", type=Path, metavar="OUTPUT_DIR")
    return parser.parse_args()


async def _async_main(arguments: argparse.Namespace) -> int:
    if arguments.report_only:
        write_summary(arguments.report_only)
        return 0
    if arguments.output is None:
        raise ValueError("--output is required unless --report-only is used")
    if arguments.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    queries = load_queries(arguments.queries)
    if arguments.query_id:
        selected = set(arguments.query_id)
        queries = [query for query in queries if query.query_id in selected]
        missing = selected - {query.query_id for query in queries}
        if missing:
            raise ValueError(f"Unknown query IDs: {', '.join(sorted(missing))}")
    await run_benchmark(
        queries,
        arguments.output,
        repeats=arguments.repeats,
        timeout=arguments.timeout,
        time_budget=arguments.time_budget_seconds,
    )
    return 0


def main() -> int:
    return asyncio.run(_async_main(_parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
