"""Local web interface for the GeneWeaver FASTA search engine."""
from __future__ import annotations

import json
import logging
import tempfile
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import fasta as engine


ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "web" / "index.html"
MAX_REQUEST_BYTES = 2_000_000
MAX_GUIDES = 100
MAX_MISMATCH_BP = 250_000
MAX_BULGE_BP = 5_000
MAX_BULGE_GUIDES = 5
MAX_RETURNED_HITS = 250


def analyze(payload: dict) -> dict:
    """Validate uploaded sequence text and run the matching GeneWeaver search."""
    genome_text = payload.get("genome", "")
    guides_text = payload.get("guides", "")
    config_name = payload.get("config", "C2")
    if not isinstance(genome_text, str) or not isinstance(guides_text, str):
        raise ValueError("Genome and guide inputs must be text.")
    if not genome_text.strip() or not guides_text.strip():
        raise ValueError("Provide both a genome FASTA and guide FASTA or TSV.")
    if not isinstance(config_name, str) or config_name not in engine.CONFIGS:
        raise ValueError("Choose a supported search configuration.")
    if len(genome_text) + len(guides_text) > MAX_REQUEST_BYTES:
        raise ValueError("Combined sequence input is too large for the local web app.")

    with tempfile.TemporaryDirectory(prefix="geneweaver-web-") as temp_dir:
        genome_path = Path(temp_dir) / "genome.fa"
        guide_suffix = ".fa" if guides_text.lstrip().startswith(">") else ".tsv"
        guides_path = Path(temp_dir) / f"guides{guide_suffix}"
        genome_path.write_text(genome_text, encoding="utf-8")
        guides_path.write_text(guides_text, encoding="utf-8")
        genome = engine.read_genome(str(genome_path), parser="builtin")
        guides = engine.read_guides_any(str(guides_path), parser="builtin")

    genome_bp = sum(map(len, genome.values()))
    if len(guides) > MAX_GUIDES:
        raise ValueError(f"Use no more than {MAX_GUIDES} guides in one browser search.")
    config = engine.CONFIGS[config_name]
    has_bulges = bool(config["db"] or config["rb"])
    bp_limit = MAX_BULGE_BP if has_bulges else MAX_MISMATCH_BP
    if genome_bp > bp_limit:
        if has_bulges:
            raise ValueError(
                f"{config_name} includes bulges and is limited to {bp_limit:,} bp in the web app. "
                "Choose a mismatch-only configuration for larger inputs."
            )
        raise ValueError(f"Genome is {genome_bp:,} bp; browser searches are limited to {bp_limit:,} bp.")
    if has_bulges and len(guides) > MAX_BULGE_GUIDES:
        raise ValueError(f"Bulge searches are limited to {MAX_BULGE_GUIDES} guides.")

    started = time.perf_counter()
    search = engine.oracle_search if has_bulges else engine.packed_search
    hits = search(genome, guides, config)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

    contigs = []
    for name, sequence in genome.items():
        bases = len(sequence)
        gc = sequence.count("G") + sequence.count("C")
        contigs.append({
            "name": name,
            "bp": bases,
            "gc_percent": round(gc * 100 / bases, 1) if bases else 0,
        })

    return {
        "config": config_name,
        "genome_bp": genome_bp,
        "contigs": contigs,
        "guide_count": len(guides),
        "guide_lengths": sorted({len(sequence) for _, sequence in guides}),
        "hit_count": len(hits),
        "elapsed_ms": elapsed_ms,
        "truncated": len(hits) > MAX_RETURNED_HITS,
        "hits": [asdict(hit) for hit in hits[:MAX_RETURNED_HITS]],
    }


class GeneWeaverHandler(BaseHTTPRequestHandler):
    server_version = "GeneWeaverWeb/1.0"

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, data: dict) -> None:
        body = json.dumps(data).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        if route == "/":
            try:
                body = PAGE.read_bytes()
            except OSError:
                self._send_json(500, {"error": "The web page file could not be read."})
                return
            self._send(200, body, "text/html; charset=utf-8")
        elif route == "/api/health":
            self._send_json(200, {"ok": True, "app": "GeneWeaver"})
        elif route == "/api/project-data":
            genome_path = ROOT / "mock_genome" / "genome.fa"
            guides_path = ROOT / "mock_genome" / "guides.tsv"
            try:
                genome_text = genome_path.read_text(encoding="utf-8")
                guides_text = guides_path.read_text(encoding="utf-8")
            except FileNotFoundError:
                self._send_json(404, {"error": "The project mock genome or guides file is missing."})
                return
            except (OSError, UnicodeError):
                self._send_json(500, {"error": "The project sequence files could not be read."})
                return
            if len(genome_text) + len(guides_text) > MAX_REQUEST_BYTES:
                self._send_json(413, {"error": "The project sequence files exceed the web app input limit."})
                return
            self._send_json(200, {"genome": genome_text, "guides": guides_text})
        else:
            self._send_json(404, {"error": "Not found."})

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/search":
            self._send_json(404, {"error": "Not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > MAX_REQUEST_BYTES:
                raise ValueError("Request must contain sequence data and be under 2 MB.")
            if "application/json" not in self.headers.get("Content-Type", ""):
                raise ValueError("Send the search request as JSON.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Search request must be a JSON object.")
            self._send_json(200, analyze(payload))
        except (ValueError, RuntimeError, OSError, UnicodeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception:
            logging.exception("Unexpected GeneWeaver web request failure")
            self._send_json(500, {"error": "Search failed unexpectedly. See the server terminal for details."})

    def log_message(self, format_string: str, *args: object) -> None:
        logging.info("%s - %s", self.address_string(), format_string % args)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    server = ThreadingHTTPServer(("127.0.0.1", 8765), GeneWeaverHandler)
    server.daemon_threads = True
    print("GeneWeaver is running at http://127.0.0.1:8765")
    print("Press Ctrl+C to stop the server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping GeneWeaver.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
