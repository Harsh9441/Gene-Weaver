import json
from datetime import datetime, timedelta, timezone
from dataclasses import asdict
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import fasta
import web_app
import web_auth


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
    assert result["comparison"] == "chunked packed search vs full packed search"
    assert result["chunked_hits"] == result["reference_hits"]
    assert result["reference_hits"] >= 1


def test_chunk_verification_supports_genomes_larger_than_old_limit():
    genome = f">chr1\n{'A' * 60}{GUIDE}AGG{'T' * 40}{'A' * 30_000}\n"
    result = web_app.run_tool({
        "action": "verify",
        "genome": genome,
        "guides": f">guide1\n{GUIDE}\n",
        "config": "C2",
        "chunk_size": 10_000,
    })

    assert result["ok"] is True
    assert result["chunked_hits"] == result["reference_hits"]
    assert result["reference_hits"] >= 1


def test_chunk_plan_returns_tsv_ready_per_chunk_ranges():
    result = web_app.run_tool({
        "action": "chunks",
        "genome": GENOME,
        "guides": f">guide1\n{GUIDE}\n",
        "config": "C2",
        "chunk_size": 30,
    })

    assert result["chunks"]
    assert result["chunks"][0]["owned_start"] == 0
    assert result["chunks"][-1]["owned_end"] == result["genome_bp"]
    assert all(row["read_start"] <= row["owned_start"] < row["owned_end"] <= row["read_end"] for row in result["chunks"])


def test_mismatch_search_supports_genomes_larger_than_old_limit():
    result = web_app.analyze({
        "genome": f">chr1\n{'A' * 300_000}\n",
        "guides": f">guide1\n{GUIDE}\n",
        "config": "C2",
    })

    assert result["genome_bp"] == 300_000
    assert result["hit_count"] == 0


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
    assert result["planted_truth_tsv"].startswith("guide_id\tchrom\tstart\tstrand")
    assert result["planted_sites"] > 0


def test_tool_rejects_unlisted_actions_and_enforces_verification_limit(monkeypatch):
    with pytest.raises(ValueError, match="supported browser tool"):
        web_app.run_tool({"action": "shell", "genome": GENOME})

    with pytest.raises(ValueError, match="supported browser tool"):
        web_app.run_tool({"action": []})

    monkeypatch.setattr(web_app, "MAX_VERIFY_BP", 25_000)
    with pytest.raises(ValueError, match="limited to 25,000 bp"):
        web_app.run_tool({
            "action": "verify",
            "genome": f">chr1\n{'A' * 25_001}\n",
            "guides": f">guide1\n{GUIDE}\n",
            "config": "C2",
            "chunk_size": 10_000,
        })


def test_auth_configuration_requires_complete_https_production_settings():
    with pytest.raises(web_auth.AuthConfigurationError, match="Production requires"):
        web_auth.load_auth_config({"APP_ENV": "production"})

    with pytest.raises(web_auth.AuthConfigurationError, match="HTTPS"):
        web_auth.load_auth_config({
            "APP_ENV": "production",
            "APP_BASE_URL": "http://geneweaver.example",
            "SUPABASE_URL": "https://project.supabase.co",
            "SUPABASE_ANON_KEY": "publishable-key",
        })


def test_supabase_access_tokens_validate_signature_issuer_audience_and_role():
    secret = "test-only-supabase-signing-secret-at-least-32-bytes"
    config = web_auth.AuthConfig(
        supabase_url="https://project.supabase.co",
        anon_key="publishable-key",
        app_base_url="https://geneweaver.example",
        jwt_secret=secret,
    )
    now = datetime.now(timezone.utc)
    claims = {
        "iss": config.issuer,
        "aud": "authenticated",
        "sub": "user-123",
        "role": "authenticated",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=5)).timestamp()),
    }
    token = jwt.encode(claims, secret, algorithm="HS256")

    assert web_auth.verify_access_token(token, config)["sub"] == "user-123"

    wrong_audience = jwt.encode({**claims, "aud": "anon"}, secret, algorithm="HS256")
    with pytest.raises(web_auth.AuthenticationError, match="Invalid or expired"):
        web_auth.verify_access_token(wrong_audience, config)

    service_role = jwt.encode({**claims, "role": "service_role"}, secret, algorithm="HS256")
    with pytest.raises(web_auth.AuthenticationError, match="authenticated user"):
        web_auth.verify_access_token(service_role, config)


def test_asymmetric_supabase_tokens_use_the_jwks_signing_key(monkeypatch):
    private_key = ec.generate_private_key(ec.SECP256R1())
    config = web_auth.AuthConfig(
        supabase_url="https://project.supabase.co",
        anon_key="publishable-key",
        app_base_url="https://geneweaver.example",
        jwt_secret=None,
    )
    now = datetime.now(timezone.utc)
    claims = {
        "iss": config.issuer,
        "aud": "authenticated",
        "sub": "user-123",
        "role": "authenticated",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=5)).timestamp()),
    }
    token = jwt.encode(claims, private_key, algorithm="ES256", headers={"kid": "test-key"})
    monkeypatch.setattr(
        web_auth,
        "_jwks_client",
        lambda url: SimpleNamespace(
            get_signing_key_from_jwt=lambda _: SimpleNamespace(key=private_key.public_key())
        ),
    )

    assert web_auth.verify_access_token(token, config)["sub"] == "user-123"


def test_configured_server_requires_authenticated_api_requests(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("APP_BASE_URL", "https://geneweaver.example")
    monkeypatch.setenv("SUPABASE_URL", "https://project.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "publishable-key")
    secret = "test-only-supabase-signing-secret-at-least-32-bytes"
    monkeypatch.setenv("SUPABASE_JWT_SECRET", secret)

    server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.GeneWeaverHandler)
    thread = Thread(target=server.serve_forever)
    thread.start()
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        connection.request("GET", "/api/auth/config")
        response = connection.getresponse()
        settings = json.loads(response.read())
        assert response.status == 200
        assert settings["enabled"] is True
        assert settings["anon_key"] == "publishable-key"
        assert secret not in json.dumps(settings)

        connection.request("GET", "/api/project-data?dataset=mock")
        response = connection.getresponse()
        assert response.status == 401
        response.read()

        connection.request("POST", "/api/tool", body=json.dumps({"action": "rules"}), headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == 401
        response.read()

        now = datetime.now(timezone.utc)
        token = jwt.encode({
            "iss": "https://project.supabase.co/auth/v1",
            "aud": "authenticated",
            "sub": "user-123",
            "role": "authenticated",
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=5)).timestamp()),
        }, secret, algorithm="HS256")
        connection.request(
            "POST",
            "/api/tool",
            body=json.dumps({"action": "rules"}),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        )
        response = connection.getresponse()
        result = json.loads(response.read())
        assert response.status == 200
        assert result["action"] == "rules"
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join()


def test_project_inventory_lists_project_owned_data():
    inventory = web_app._project_inventory()

    assert inventory["counts"]["genome"] >= 2
    assert inventory["counts"]["guides"] >= 1
    assert inventory["counts"]["truth"] >= 1
    assert inventory["counts"]["hits"] >= 1
    assert inventory["counts"]["benchmark"] >= 1
    assert any(record["total_hits"] is not None for record in inventory["benchmarks"])


def test_local_http_server_serves_page_and_tool_api():
    server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.GeneWeaverHandler)
    thread = Thread(target=server.serve_forever)
    thread.start()
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        connection.request("GET", "/")
        page = connection.getresponse()
        assert page.status == 200
        page_body = page.read()
        assert b"Connected project tools" in page_body
        assert b"Email address" in page_body
        assert b"Continue with Google" in page_body
        assert b"Continue with LinkedIn" in page_body

        connection.request("GET", "/favicon.ico")
        favicon = connection.getresponse()
        assert favicon.status == 200
        assert favicon.headers["Content-Type"] == "image/svg+xml"
        assert b"<svg" in favicon.read()

        connection.request("GET", "/api/project-inventory")
        inventory_response = connection.getresponse()
        inventory = json.loads(inventory_response.read())
        assert inventory_response.status == 200
        assert inventory["counts"]["genome"] >= 2
        assert inventory["counts"]["benchmark"] >= 1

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
