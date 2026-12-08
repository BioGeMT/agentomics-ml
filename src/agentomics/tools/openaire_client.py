from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx


OPENAIRE_RESEARCH_PRODUCTS_URL = "https://api.openaire.eu/graph/v4/research-products"
OPENAIRE_FIELDS = "id,mainTitle,publicationDate,pids,originalIds,instances"
DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+$", re.IGNORECASE)
PMCID_PATTERN = re.compile(r"^PMC\d+$", re.IGNORECASE)


@dataclass(frozen=True)
class OpenAIREPaper:
    record_id: str
    title: str
    year: int | None
    dois: tuple[str, ...]
    pmcids: tuple[str, ...]
    urls: tuple[str, ...]


async def search_openaire_papers(
    client: httpx.AsyncClient,
    keywords: str,
    limit: int,
) -> list[OpenAIREPaper]:
    response = await client.get(
        OPENAIRE_RESEARCH_PRODUCTS_URL,
        params={
            "search": keywords,
            "filter": "type:publication",
            "page_size": limit,
            "select": OPENAIRE_FIELDS,
        },
        headers={"Accept": "application/json"},
    )
    response.raise_for_status()
    return parse_openaire_papers(response.json())


async def find_openaire_papers_by_doi(
    client: httpx.AsyncClient,
    dois: list[str],
) -> dict[str, list[OpenAIREPaper]]:
    normalized_dois = list(dict.fromkeys(normalize_doi(doi) for doi in dois if normalize_doi(doi)))
    if not normalized_dois:
        return {}

    response = await client.get(
        OPENAIRE_RESEARCH_PRODUCTS_URL,
        params={
            "filter": f"type:publication,ids.doi:{'|'.join(normalized_dois)}",
            "page_size": min(1000, len(normalized_dois) * 3),
            "select": OPENAIRE_FIELDS,
        },
        headers={"Accept": "application/json"},
    )
    response.raise_for_status()
    records = parse_openaire_papers(response.json())
    matches = {doi: [] for doi in normalized_dois}
    for record in records:
        for doi in record.dois:
            if doi in matches:
                matches[doi].append(record)
    return matches


def parse_openaire_papers(payload: Any) -> list[OpenAIREPaper]:
    if not isinstance(payload, dict):
        return []
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        return []

    papers = []
    for raw in raw_results:
        if not isinstance(raw, dict):
            continue
        record_id = raw.get("id")
        title = raw.get("mainTitle")
        if not isinstance(record_id, str) or not record_id.strip():
            continue
        if not isinstance(title, str) or not title.strip():
            continue
        publication_date = raw.get("publicationDate")
        year = None
        if isinstance(publication_date, str) and publication_date[:4].isdigit():
            year = int(publication_date[:4])
        dois, pmcids, urls = _record_identifiers_and_urls(raw)
        papers.append(
            OpenAIREPaper(
                record_id=record_id,
                title=title.strip(),
                year=year,
                dois=tuple(dois),
                pmcids=tuple(pmcids),
                urls=tuple(urls),
            )
        )
    return papers


def normalize_doi(value: str) -> str | None:
    value = value.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if value.casefold().startswith(prefix):
            value = value[len(prefix):].strip()
            break
    if not DOI_PATTERN.fullmatch(value):
        return None
    return value.casefold()


def normalize_pmcid(value: str) -> str | None:
    value = value.strip()
    if PMCID_PATTERN.fullmatch(value):
        return value.upper()
    return None


def _record_identifiers_and_urls(raw: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    dois: list[str] = []
    pmcids: list[str] = []
    urls: list[str] = []

    _append_identifiers(raw.get("pids"), dois, pmcids)
    _append_raw_identifiers(raw.get("originalIds"), dois, pmcids)
    instances = raw.get("instances") or []
    if isinstance(instances, list):
        for instance in instances:
            if not isinstance(instance, dict):
                continue
            _append_identifiers(instance.get("pids"), dois, pmcids)
            _append_identifiers(instance.get("alternateIdentifiers"), dois, pmcids)
            instance_urls = instance.get("urls")
            if isinstance(instance_urls, list):
                urls.extend(url for url in instance_urls if _is_http_url(url))

    return list(dict.fromkeys(dois)), list(dict.fromkeys(pmcids)), list(dict.fromkeys(urls))


def _append_identifiers(raw: Any, dois: list[str], pmcids: list[str]) -> None:
    if not isinstance(raw, list):
        return
    for identifier in raw:
        if not isinstance(identifier, dict):
            continue
        scheme = str(identifier.get("scheme", "")).casefold()
        value = identifier.get("value")
        if not isinstance(value, str):
            continue
        doi = normalize_doi(value) if scheme == "doi" else None
        pmcid = normalize_pmcid(value) if scheme in {"pmc", "pmcid", "pubmedcentral"} else None
        if doi:
            dois.append(doi)
        if pmcid:
            pmcids.append(pmcid)


def _append_raw_identifiers(raw: Any, dois: list[str], pmcids: list[str]) -> None:
    if not isinstance(raw, list):
        return
    for identifier in raw:
        if not isinstance(identifier, str):
            continue
        doi = normalize_doi(identifier)
        pmcid = normalize_pmcid(identifier)
        if doi:
            dois.append(doi)
        if pmcid:
            pmcids.append(pmcid)


def _is_http_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    return urlparse(value).scheme in {"http", "https"} and bool(urlparse(value).netloc)
