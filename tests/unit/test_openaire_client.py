import asyncio

import httpx

from agentomics.tools.openaire_client import (
    find_openaire_papers_by_doi,
    normalize_doi,
    normalize_pmcid,
    parse_openaire_papers,
    search_openaire_papers,
)


def test_parse_openaire_records_extracts_identifiers_urls_and_year():
    papers = parse_openaire_papers({
        "results": [{
            "id": "openaire:record-1",
            "mainTitle": "Graph methods for target prediction",
            "publicationDate": "2024-02-01",
            "pids": [{"scheme": "doi", "value": "https://doi.org/10.1234/Example"}],
            "originalIds": ["PMC123456"],
            "instances": [{"urls": ["https://repository.example/paper.pdf", "ftp://example.org/paper"]}],
        }]
    })

    assert len(papers) == 1
    assert papers[0].title == "Graph methods for target prediction"
    assert papers[0].year == 2024
    assert papers[0].dois == ("10.1234/example",)
    assert papers[0].pmcids == ("PMC123456",)
    assert papers[0].urls == ("https://repository.example/paper.pdf",)


def test_parse_openaire_ignores_malformed_records():
    assert parse_openaire_papers({"results": [None, {}, {"id": "no-title"}]}) == []
    assert parse_openaire_papers([]) == []


def test_search_openaire_uses_public_graph_v4_query():
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"results": []})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await search_openaire_papers(client, "graph neural network", 30)

    assert asyncio.run(run()) == []
    assert requests[0].url.params["search"] == "graph neural network"
    assert requests[0].url.params["page_size"] == "30"
    assert requests[0].url.params["filter"] == "type:publication"


def test_doi_lookup_batches_and_maps_records_to_normalized_dois():
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"results": [{
            "id": "record-1",
            "mainTitle": "Paper one",
            "pids": [{"scheme": "doi", "value": "10.1234/one"}],
        }]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await find_openaire_papers_by_doi(
                client,
                ["https://doi.org/10.1234/One", "10.1234/one", "invalid"],
            )

    found = asyncio.run(run())
    assert len(requests) == 1
    assert requests[0].url.params["filter"] == "type:publication,ids.doi:10.1234/one"
    assert [paper.record_id for paper in found["10.1234/one"]] == ["record-1"]


def test_identifier_normalizers():
    assert normalize_doi("doi:10.1234/ABC") == "10.1234/abc"
    assert normalize_doi("https://doi.org/10.1234/ABC") == "10.1234/abc"
    assert normalize_doi("not-a-doi") is None
    assert normalize_pmcid("pmc1234") == "PMC1234"
    assert normalize_pmcid("1234") is None
