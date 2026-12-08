import asyncio
import csv
from pathlib import Path

import scripts.benchmark_paper_fetch as benchmark
from agentomics.tools.openaire_client import OpenAIREPaper
from agentomics.tools.paper_fetch_tool import AstaPaperSearchResult, PaperDownloadAttempt, PaperDownloadResult
from scripts.benchmark_paper_fetch import ASTA_TOP10, ASTA_TOP30, ASTA_OPENAIRE_RECOVERY, OPENAIRE_DISCOVERY
from scripts.benchmark_paper_fetch import (
    PaperFetchQuery,
    _canonicalize_identities,
    _matches_known_paper,
    _metadata_from_openaire,
    load_queries,
)


def test_query_set_has_expected_categories_and_known_papers():
    queries = load_queries(Path("scripts/paper_fetch_queries.toml"))
    assert len(queries) == 29
    pipeline_categories = {
        "data exploration",
        "data splitting",
        "data representation",
        "model architecture",
        "model training",
        "model inference",
        "validation and evaluation",
        "prediction exploration",
    }
    assert {query.category for query in queries} == pipeline_categories | {"general"}
    assert {category: sum(query.category == category for query in queries)
            for category in {query.category for query in queries}} == {
        **{category: 3 for category in pipeline_categories},
        "general": 5,
    }
    mirna = next(query for query in queries if query.query_id == "general_mirna_graph_models")
    assert {paper["doi"] for paper in mirna.known_papers} == {
        "10.1186/s12859-023-05564-x", "10.1093/bioinformatics/btaf233"
    }


def test_known_paper_matching_uses_identifiers_then_title():
    known = ({"title": "Full title", "doi": "10.1234/paper"},)
    assert _matches_known_paper({"doi": "https://doi.org/10.1234/paper", "title": "Different title"}, known)
    assert _matches_known_paper({"doi": "", "pmcid": "", "title": "Full, title!"}, known)


def test_canonicalize_merges_same_title_when_one_source_has_doi():
    rows = [
        {"query_id": "q", "title": "A paper title", "identity": "title:a paper title"},
        {"query_id": "q", "title": "A paper title", "identity": "doi:10.1234/paper"},
    ]
    _canonicalize_identities(rows)
    assert rows[0]["identity"] == rows[1]["identity"] == "doi:10.1234/paper"


def test_openaire_metadata_exposes_first_open_access_url_and_ids():
    metadata = _metadata_from_openaire(OpenAIREPaper(
        record_id="record-1", title="Example", year=2024,
        dois=("10.1234/example",), pmcids=("PMC1234",),
        urls=("https://example.org/fulltext.pdf",),
    ))
    assert metadata == {
        "paperId": "record-1",
        "externalIds": {"DOI": "10.1234/example", "PubMedCentral": "PMC1234"},
        "openAccessPdf": {"url": "https://example.org/fulltext.pdf"},
    }


def test_mocked_benchmark_writes_results_and_report_without_provider_calls(tmp_path, monkeypatch):
    paper = AstaPaperSearchResult("paper-1", "A relevant paper", 2024)
    openaire_paper = OpenAIREPaper(
        record_id="openaire-1", title=paper.title, year=paper.year,
        dois=("10.1234/paper",), pmcids=(), urls=("https://example.org/paper.pdf",),
    )
    limits = []

    async def asta_search(_keywords, *, limit, timeout):
        limits.append(limit)
        return [paper]

    async def metadata(_client, paper_ids):
        return {
            paper_id: {
                "paperId": paper_id,
                "externalIds": {"DOI": "10.1234/paper"},
                "openAccessPdf": {"url": "https://example.org/paper.pdf"},
            }
            for paper_id in paper_ids
        }

    async def doi_lookup(_client, _dois):
        return {"10.1234/paper": [openaire_paper]}

    async def openaire_search(_client, _keywords, _limit):
        return [openaire_paper]

    async def download(papers, destination, timeout, **kwargs):
        return [PaperDownloadResult(
            paper=found,
            file_path=destination / "readable.pdf",
            attempts=(PaperDownloadAttempt("https://example.org/paper.pdf", "downloaded"),),
        ) for found in papers]

    monkeypatch.setattr(benchmark, "search_asta_papers", asta_search)
    monkeypatch.setattr(benchmark, "_get_semantic_scholar_metadata", metadata)
    monkeypatch.setattr(benchmark, "find_openaire_papers_by_doi", doi_lookup)
    monkeypatch.setattr(benchmark, "search_openaire_papers", openaire_search)
    monkeypatch.setattr(benchmark, "download_papers_detailed", download)
    query = PaperFetchQuery("smoke", "test", "a relevant topic", "Papers on the topic.", ())
    output = tmp_path / "benchmark"

    asyncio.run(benchmark.run_benchmark(
        [query], output, repeats=1, timeout=1, time_budget=5,
    ))

    with (output / "results.csv").open(newline="", encoding="utf-8") as results_file:
        results = list(csv.DictReader(results_file))
    assert [row["variant"] for row in results] == [
        ASTA_TOP10, ASTA_TOP30, ASTA_OPENAIRE_RECOVERY, OPENAIRE_DISCOVERY,
    ]
    assert limits == [10, 30, 30]
    for filename in ("plan.json", "results.csv", "candidate_outcomes.csv", "judgments.csv", "summary.md"):
        assert (output / filename).is_file()
    report = (output / "summary.md").read_text(encoding="utf-8")
    assert "Overall comparison" in report
    assert "Search phrases used" in report
    assert "a relevant topic" in report

    benchmark.write_summary(output)
