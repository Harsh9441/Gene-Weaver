import json
from dataclasses import asdict
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

import fasta
import web_app


GUIDE = "GACGTCTAGCATCGATCGAA"
GENOME = f">chr1\n{'A' * 40}{GUIDE}AGG{'T' * 40}\n"


def test_inspect_tool_returns_genome_quality_report():
    result = web_app.run_tool({"action": "inspect", "genome": GENOME})

    assert result["report"]["n_records"] == 1
    assert result["report"]["total_bp"] == len(GENOME.splitlines()[1])
    assert result["report"]["records"] == [("chr1", len(GENOME.splitlines()[1]))]


def test_chunk_verification_matches_reference_search():
    result = web_app.run_tool({
        "action": "verify",
        "genome": GENOME,
        "guides": f">guide1\n{GUIDE}\n",
        "config": "C2",
        "chunk_size": 30,
    })

    assert result["ok"] is True
    assert result["chunked_hits"] == result["reference_hits"]
    assert result["reference_hits"] >= 1


def test_rank_tool_scores_current_search_hits():
    hit = fasta.Hit("guide1", "chr1", 40, "+", 0, 0, 0, GUIDE + "AGG")
    result = web_app.run_tool({
        "action": "rank",
        "guides": f">guide1\n{GUIDE}\n",
        "config": "C2",
        "hits": [asdict(hit)],
    })

    assert result["model"] == "MIT-like heuristic"
    assert result["hits"][0]["rank"] == 1
    assert result["hits"][0]["score"] == 100.0


def test_mockgenome_tool_returns_downloadable_fasta_and_guides():
    result = web_app.run_tool({
        "action": "mockgenome",
        "scale": 0.000001,
        "n_guides": 1,
        "chroms": "chr21",
        "seed": 12,
    })

    assert result["genome_fasta"].startswith(">chr21\n")
    assert result["guides_tsv"].startswith("g00000\t")
    assert result["planted_sites"] > 0


def test_tool_rejects_unlisted_actions_and_oversized_verification():
    with pytest.raises(ValueError, match="supported browser tool"):
        web_app.run_tool({"action": "shell", "genome": GENOME})

    with pytest.raises(ValueError, match="supported browser tool"):
        web_app.run_tool({"action": []})

    with pytest.raises(ValueError, match="limited to 25,000 bp"):
        web_app.run_tool({
            "action": "verify",
            "genome": f">chr1\n{'A' * 25_001}\n",
            "guides": f">guide1\n{GUIDE}\n",
            "config": "C2",
            "chunk_size": 10_000,
        })


def test_local_http_server_serves_page_and_tool_api():
    server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.GeneWeaverHandler)
    thread = Thread(target=server.serve_forever)
    thread.start()
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        connection.request("GET", "/")
        page = connection.getresponse()
        assert page.status == 200
        assert b"Connected project tools" in page.read()

        payload = json.dumps({"action": "inspect", "genome": GENOME})
        connection.request(
            "POST",
            "/api/tool",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        body = json.loads(response.read())
        assert response.status == 200
        assert body["report"]["n_records"] == 1
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join()
