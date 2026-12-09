from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel
from pydantic_ai import Tool
from pydantic_ai.mcp import MCPToolset

from agentomics.utils.config import Config


class RetrievedPaper(BaseModel):
    title: str
    year: int | None
    file_path: str

@dataclass(frozen=True)
class AstaPaperSearchResult:
    paper_id: str
    title: str
    year: int | None


@dataclass(frozen=True)
class PaperDownloadAttempt:
    url: str
    result: str


@dataclass(frozen=True)
class PaperDownloadResult:
    paper: AstaPaperSearchResult
    file_path: Path | None
    attempts: tuple[PaperDownloadAttempt, ...] = field(default_factory=tuple)
    failure_reason: str | None = None

    @property
    def downloaded(self) -> bool:
        return self.file_path is not None

def create_paper_fetch_tool(config: Config) -> Tool[Any]:
    async def paper_fetch(keywords: str) -> list[RetrievedPaper]:
        """
        Find and download open-access scientific papers relevant to a research question.
        Save available PDFs. Each result includes the paper's title,
        publication year, and local file_path.

        Args:
            keywords: Concise scientific search terms in one space-separated
                string, e.g. "microRNA target prediction graph neural networks".
                Use keywords rather than instructions or a full question.
        """
        search_results = await search_asta_papers(
            keywords=keywords,
            limit=config.paper_fetch_max_results,
            timeout=config.paper_fetch_timeout,
        )
        return await download_papers(
            papers=search_results,
            destination=config.fetched_papers_dir,
            timeout=config.paper_fetch_timeout,
        )

    return Tool(paper_fetch, name="paper_fetch")

async def search_asta_papers(
    keywords: str, limit: int, timeout: float
) -> list[AstaPaperSearchResult]:
    headers = {}
    # An optional Asta key enables higher rate limits.
    if api_key := os.getenv("ASTA_API_KEY"):
        headers["x-api-key"] = api_key

    asta_mcp = MCPToolset(
        "https://asta-tools.allen.ai/mcp/v1",
        headers=headers,
        init_timeout=timeout,
        read_timeout=timeout,
    )
    result = await asta_mcp.direct_call_tool(
        "search_papers_by_relevance",
        {
            "keyword": keywords,
            "fields": "title,year",
            "limit": limit,
        },
    )
    if isinstance(result, str):
        result = json.loads(result)
    return [
        AstaPaperSearchResult(
            paper_id=paper["paperId"],
            title=paper["title"],
            year=paper.get("year"),
        )
        for paper in result
    ]

async def download_papers(
    papers: list[AstaPaperSearchResult], destination: Path, timeout: float
) -> list[RetrievedPaper]:
    results = await download_papers_detailed(
        papers=papers,
        destination=destination,
        timeout=timeout,
    )
    return [
        RetrievedPaper(
            title=result.paper.title,
            year=result.paper.year,
            file_path=str(result.file_path),
        )
        for result in results
        if result.file_path is not None
    ]


async def download_papers_detailed(
    papers: list[AstaPaperSearchResult],
    destination: Path,
    timeout: float,
    *,
    metadata_by_paper_id: Mapping[str, dict[str, Any]] | None = None,
    additional_urls_by_paper_id: Mapping[str, list[str]] | None = None,
    target_readable_papers: int | None = None,
    deadline: float | None = None,
    pdf_is_readable: Callable[[Path], bool] | None = None,
    request_hook: Callable[[httpx.Request], Awaitable[None]] | None = None,
) -> list[PaperDownloadResult]:
    destination.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=True,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; Agentomics/1.0; scientific paper retrieval)",
        },
        event_hooks={"request": [request_hook]} if request_hook is not None else None,
    ) as client:
        cached_results = {}
        papers_to_download = []
        for paper in papers:
            pdf_path = _paper_pdf_path(destination, paper.paper_id)
            if _is_pdf_file(pdf_path):
                cached_results[paper.paper_id] = PaperDownloadResult(
                    paper=paper,
                    file_path=pdf_path,
                )
                continue

            papers_to_download.append((paper, pdf_path))

        supplied_metadata = dict(metadata_by_paper_id or {})
        missing_metadata_ids = [
            paper.paper_id
            for paper, _ in papers_to_download
            if paper.paper_id not in supplied_metadata
        ]
        if deadline is None:
            fetched_metadata = await _get_semantic_scholar_metadata(client, missing_metadata_ids)
        elif missing_metadata_ids and time.monotonic() < deadline:
            try:
                fetched_metadata = await asyncio.wait_for(
                    _get_semantic_scholar_metadata(client, missing_metadata_ids),
                    timeout=_remaining_timeout(timeout, deadline),
                )
            except asyncio.TimeoutError:
                fetched_metadata = {}
        else:
            fetched_metadata = {}
        resolved_metadata = {**fetched_metadata, **supplied_metadata}

        results_by_paper_id = dict(cached_results)
        readable_count = len(cached_results)
        for paper, pdf_path in papers_to_download:
            if target_readable_papers is not None and readable_count >= target_readable_papers:
                results_by_paper_id[paper.paper_id] = PaperDownloadResult(
                    paper=paper,
                    file_path=None,
                    failure_reason="target_reached",
                )
                continue
            if deadline is not None and time.monotonic() >= deadline:
                results_by_paper_id[paper.paper_id] = PaperDownloadResult(
                    paper=paper,
                    file_path=None,
                    failure_reason="time_budget",
                )
                continue

            metadata = resolved_metadata.get(paper.paper_id, {})
            try:
                resolve_timeout = _remaining_timeout(timeout, deadline)
                candidates = await asyncio.wait_for(
                    resolve_pdf_url_candidates(client, paper, metadata),
                    timeout=resolve_timeout,
                )
            except asyncio.TimeoutError:
                results_by_paper_id[paper.paper_id] = PaperDownloadResult(
                    paper=paper,
                    file_path=None,
                    failure_reason="time_budget",
                )
                continue

            candidates.extend((additional_urls_by_paper_id or {}).get(paper.paper_id, []))
            attempts = []
            for candidate in candidates:
                if deadline is not None and time.monotonic() >= deadline:
                    attempts.append(PaperDownloadAttempt(url=candidate, result="time_budget"))
                    break
                try:
                    response = await asyncio.wait_for(
                        client.get(candidate),
                        timeout=_remaining_timeout(timeout, deadline),
                    )
                    response.raise_for_status()
                    if not response.content.startswith(b"%PDF-"):
                        attempts.append(PaperDownloadAttempt(url=candidate, result="not_pdf"))
                        continue
                    pdf_path.write_bytes(response.content)
                    if pdf_is_readable is not None and not pdf_is_readable(pdf_path):
                        pdf_path.unlink(missing_ok=True)
                        attempts.append(PaperDownloadAttempt(url=candidate, result="unreadable_pdf"))
                        continue
                except asyncio.TimeoutError:
                    attempts.append(PaperDownloadAttempt(url=candidate, result="time_budget"))
                    break
                except httpx.HTTPStatusError as error:
                    attempts.append(
                        PaperDownloadAttempt(url=candidate, result=f"http_{error.response.status_code}")
                    )
                    continue
                except httpx.TimeoutException:
                    attempts.append(PaperDownloadAttempt(url=candidate, result="request_timeout"))
                    continue
                except httpx.HTTPError:
                    attempts.append(PaperDownloadAttempt(url=candidate, result="request_error"))
                    continue
                except OSError:
                    pdf_path.unlink(missing_ok=True)
                    attempts.append(PaperDownloadAttempt(url=candidate, result="file_error"))
                    continue

                attempts.append(PaperDownloadAttempt(url=candidate, result="downloaded"))
                results_by_paper_id[paper.paper_id] = PaperDownloadResult(
                    paper=paper,
                    file_path=pdf_path,
                    attempts=tuple(attempts),
                )
                readable_count += 1
                break
            if paper.paper_id not in results_by_paper_id:
                if attempts and attempts[-1].result == "time_budget":
                    failure_reason = "time_budget"
                elif not candidates:
                    failure_reason = "no_pdf_url"
                else:
                    failure_reason = _summarize_attempts(attempts)
                results_by_paper_id[paper.paper_id] = PaperDownloadResult(
                    paper=paper,
                    file_path=None,
                    attempts=tuple(attempts),
                    failure_reason=failure_reason,
                )

        return [results_by_paper_id[paper.paper_id] for paper in papers]


def _paper_pdf_path(destination: Path, paper_id: str) -> Path:
    safe_id = quote(paper_id, safe="-_.")
    return destination / f"{safe_id}.pdf"


def _remaining_timeout(timeout: float, deadline: float | None) -> float:
    if deadline is None:
        return timeout
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise asyncio.TimeoutError
    return min(timeout, remaining)


def _summarize_attempts(attempts: list[PaperDownloadAttempt]) -> str:
    if not attempts:
        return "no_pdf_url"
    return ";".join(sorted({attempt.result for attempt in attempts}))

async def resolve_pdf_url_candidates(
    client: httpx.AsyncClient,
    paper: AstaPaperSearchResult,
    metadata: dict[str, Any],
) -> list[str]:
    candidates: list[str] = []

    external_ids = metadata.get("externalIds") or {}
    metadata_doi = external_ids.get("DOI")
    resolved_doi = metadata_doi
    arxiv_id = external_ids.get("ArXiv") or _arxiv_id_from_doi(metadata_doi)
    pmcid = external_ids.get("PubMedCentral")
    pdf_url = (metadata.get("openAccessPdf") or {}).get("url") or None

    candidates.extend(await _unpaywall_pdf_urls(client, metadata_doi))

    if arxiv_id:
        arxiv_id = quote(arxiv_id, safe="/.")
        candidates.append(f"https://arxiv.org/pdf/{arxiv_id}")

    pmcid = pmcid or await _find_pmcid(client, metadata_doi)
    if pmcid is None:
        europe_pmc_doi, pmcid = await _find_europe_pmc_ids(client, paper.title)
        resolved_doi = metadata_doi or europe_pmc_doi
        # Europe PMC may identify a preprint with a different DOI.
        if metadata_doi and europe_pmc_doi and europe_pmc_doi != metadata_doi:
            candidates.extend(await _biorxiv_pdf_urls(client, europe_pmc_doi))

    if pmcid:
        pmcid = str(pmcid).upper()
        if not pmcid.startswith("PMC"):
            pmcid = f"PMC{pmcid}"
        candidates.extend(
            [
                f"https://europepmc.org/articles/{pmcid}?pdf=render",
                "https://europepmc.org/backend/ptpmcrender.fcgi"
                f"?accid={pmcid}&blobtype=pdf",
            ]
        )

    candidates.extend(await _biorxiv_pdf_urls(client, resolved_doi))

    if pdf_url:
        candidates.append(pdf_url)

    candidates.extend(await _crossref_pdf_urls(client, resolved_doi))

    return list(dict.fromkeys(candidates))

async def _get_semantic_scholar_metadata(
    client: httpx.AsyncClient,
    paper_ids: list[str],
) -> dict[str, dict[str, Any]]:
    if not paper_ids:
        return {}

    headers = {"Accept": "application/json"}
    if api_key := os.getenv("S2_API_KEY"):
        headers["x-api-key"] = api_key

    for attempt in range(3):
        try:
            response = await client.post(
                "https://api.semanticscholar.org/graph/v1/paper/batch",
                params={"fields": "externalIds,openAccessPdf"},
                headers=headers,
                json={"ids": paper_ids},
            )
            if response.status_code != 429:
                response.raise_for_status()
                metadata = response.json()
                break
        except (httpx.HTTPError, ValueError):
            return {}

        if attempt == 2:
            return {}
        await asyncio.sleep(3)

    return {
        paper["paperId"]: paper
        for paper in metadata
        if paper and paper.get("paperId")
    }

async def _unpaywall_pdf_urls(
    client: httpx.AsyncClient,
    doi: str | None,
) -> list[str]:
    email = os.getenv("UNPAYWALL_EMAIL")
    if not doi or not email:
        return []

    try:
        response = await client.get(
            f"https://api.unpaywall.org/v2/{quote(doi, safe='/')}",
            params={"email": email},
            headers={"Accept": "application/json"},
        )
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError):
        return []

    locations = [data.get("best_oa_location"), *(data.get("oa_locations") or [])]
    return [
        location["url_for_pdf"]
        for location in locations
        if location and location.get("url_for_pdf")
    ]

def _arxiv_id_from_doi(doi: str | None) -> str | None:
    prefix = "10.48550/arxiv."
    if doi and doi.lower().startswith(prefix.lower()):
        return doi[len(prefix):]
    return None

async def _find_pmcid(client: httpx.AsyncClient, doi: str | None) -> str | None:
    if doi is None:
        return None

    params = {
        "ids": doi,
        "idtype": "doi",
        "format": "json",
        "tool": "agentomics",
    }

    try:
        response = await client.get(
            "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/",
            params=params,
            headers={"Accept": "application/json"},
        )
        response.raise_for_status()
        records = response.json().get("records") or []
    except (httpx.HTTPError, ValueError):
        return None

    return records[0].get("pmcid") if records else None

async def _find_europe_pmc_ids(
    client: httpx.AsyncClient,
    title: str,
) -> tuple[str | None, str | None]:
    try:
        response = await client.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={
                "query": f'TITLE:"{title}"',
                "format": "json",
                "resultType": "lite",
                "pageSize": 1,
            },
            headers={"Accept": "application/json"},
        )
        response.raise_for_status()
        results = response.json().get("resultList", {}).get("result") or []
    except (httpx.HTTPError, ValueError):
        return None, None

    if not results:
        return None, None

    result = results[0]
    returned_title = result.get("title", "").casefold().rstrip(".")
    if returned_title != title.casefold().rstrip("."):
        return None, None

    return result.get("doi"), result.get("pmcid")

async def _biorxiv_pdf_urls(
    client: httpx.AsyncClient,
    doi: str | None,
) -> list[str]:
    if doi is None or not doi.lower().startswith("10.1101/"):
        return []

    encoded_doi = quote(doi, safe="/")
    for server in ("biorxiv", "medrxiv"):
        try:
            response = await client.get(
                f"https://api.biorxiv.org/details/{server}/{encoded_doi}/na/json",
                headers={"Accept": "application/json"},
            )
            response.raise_for_status()
            if response.json().get("collection"):
                return [
                    f"https://www.{server}.org/content/{encoded_doi}.full.pdf",
                ]
        except (httpx.HTTPError, ValueError):
            continue

    return []

async def _crossref_pdf_urls(
    client: httpx.AsyncClient,
    doi: str | None,
) -> list[str]:
    if not doi:
        return []

    try:
        response = await client.get(
            f"https://api.crossref.org/works/{quote(doi, safe='')}",
            headers={"Accept": "application/json"},
        )
        response.raise_for_status()
        metadata = response.json()["message"]
    except (httpx.HTTPError, ValueError, KeyError):
        return []

    return [
        link["URL"]
        for link in metadata.get("link", [])
        if link.get("URL") and link.get("content-type") == "application/pdf"
    ]

def _is_pdf_file(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as pdf_file:
        return pdf_file.read(5) == b"%PDF-"
