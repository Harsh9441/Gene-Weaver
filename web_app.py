"""Local web interface for the GeneWeaver FASTA search engine."""
from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import time
from contextlib import redirect_stdout
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import fasta as engine
import web_auth
from data_loader import list_project_files


ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "web" / "index.html"
MAX_REQUEST_BYTES = 25_000_000
MAX_GUIDES = 100
MAX_MISMATCH_BP = 250_000
MAX_BULGE_BP = 5_000
MAX_BULGE_GUIDES = 5
MAX_RETURNED_HITS = 10_000
MAX_VERIFY_BP = 25_000_000
MAX_WEB_CHUNKS = 1_000
MAX_MOCK_SCALE = 0.00005
MAX_MOCK_GUIDES = 5
MAX_MOCK_CHROMOSOMES = 3


def _project_inventory() -> dict:
    """Summarize project-owned data without exposing virtual-environment files."""
    categories = {
        "genome": (
            ROOT / "mock_genome" / "genome.fa",
            ROOT / "data" / "genome20m.fa",
            ROOT / "sample.fasta",
        ),
        "guides": (ROOT / "mock_genome" / "guides.tsv", ROOT / "sample_guides.tsv"),
        "truth": (ROOT / "mock_genome" / "planted_truth.tsv",),
        "hits": (ROOT / "mock_genome" / "bench_out" / "S-mock.tsv", ROOT / "geneweaver-hits.tsv"),
        "benchmark": tuple(sorted(
            p for folder in (ROOT / "results", ROOT / "benchmark_results", ROOT / "gpu_test_results")
            for p in folder.glob("*.json")
        )),
    }
    standalone = ROOT / "Day5_pure_python_baseline.json"
    if standalone.exists():
        categories["benchmark"] += (standalone,)

    entries = []
    benchmarks = []
    for category, paths in categories.items():
        for path in paths:
            if not path.exists():
                continue
            try:
                size = path.stat().st_size
                if category == "benchmark":
                    record = json.loads(path.read_text(encoding="utf-8"))
                    summary = {
                        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                        "tool": record.get("tool"),
                        "implementation": record.get("implementation"),
                        "config": record.get("config"),
                        "genome_bp": record.get("genome_bp"),
                        "n_guides": record.get("n_guides"),
                        "total_hits": record.get("total_hits"),
                        "median_search_s": record.get("median_search_s"),
                        "gps": record.get("gps"),
                        "size": size,
                    }
                    benchmarks.append(summary)
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            entries.append({
                "category": category,
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "name": path.name,
                "size": size,
            })

    return {
        "root": ROOT.name,
        "entries": entries,
        "benchmarks": benchmarks,
        "counts": {category: sum(1 for entry in entries if entry["category"] == category) for category in categories},
    }


def _text(payload: dict, key: str, required: bool = True) -> str:
    value = payload.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"{key} must be text.")
    if required and not value.strip():
        raise ValueError(f"Provide {key} sequence text.")
    return value


def _positive_int(payload: dict, key: str, default: int, maximum: int) -> int:
    value = payload.get(key, default)
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{key} must be an integer from 1 to {maximum:,}.")
    return value


def _read_genome_text(text: str) -> dict[str, str]:
    with tempfile.TemporaryDirectory(prefix="geneweaver-web-") as temp_dir:
        path = Path(temp_dir) / "genome.fa"
        path.write_text(text, encoding="utf-8")
        return engine.read_genome(str(path), parser="builtin")


def _read_guide_text(text: str) -> list[tuple[str, str]]:
    with tempfile.TemporaryDirectory(prefix="geneweaver-web-") as temp_dir:
        suffix = ".fa" if text.lstrip().startswith(">") else ".tsv"
        path = Path(temp_dir) / f"guides{suffix}"
        path.write_text(text, encoding="utf-8")
        return engine.read_guides_any(str(path), parser="builtin")


def run_tool(payload: dict) -> dict:
    """Run a bounded, explicit set of local workflows without executing shell commands."""
    if not isinstance(payload, dict):
        raise ValueError("Tool request must be a JSON object.")
    action = payload.get("action")
    if not isinstance(action, str):
        raise ValueError("Choose a supported browser tool.")
    if action == "rules":
        return {"action": action, "output": engine.rules_markdown()}
    if action == "selftest":
        output = StringIO()
        with redirect_stdout(output):
            exit_code = engine.selftest()
        return {"action": action, "ok": exit_code == 0, "output": output.getvalue()}

    if action == "mockgenome":
        scale = payload.get("scale", 0.00001)
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            raise ValueError("scale must be a positive number.")
        if scale <= 0 or scale > MAX_MOCK_SCALE or not math.isfinite(scale):
            raise ValueError(f"scale must be greater than 0 and no more than {MAX_MOCK_SCALE}.")
        n_guides = _positive_int(payload, "n_guides", 3, MAX_MOCK_GUIDES)
        seed = payload.get("seed", engine.SEED)
        if type(seed) is not int:
            raise ValueError("seed must be an integer.")
        raw_chroms = payload.get("chroms", "chr21,chr22")
        if not isinstance(raw_chroms, str):
            raise ValueError("chroms must be comma-separated text.")
        chroms = [name.strip() for name in raw_chroms.split(",") if name.strip()]
        if not chroms or len(chroms) > MAX_MOCK_CHROMOSOMES:
            raise ValueError(f"Choose between 1 and {MAX_MOCK_CHROMOSOMES} chromosomes.")
        mock = engine.generate_mock(
            scale=scale,
            chroms=chroms,
            seed=seed,
            n_guides=n_guides,
            copies=2,
            max_mm=3,
            bulge_copies=1,
        )
        genome_lines = []
        for name, sequence in mock["genome"].items():
            sequence_text = sequence.decode()
            genome_lines.append(f">{name}")
            genome_lines.extend(
                sequence_text[offset:offset + 80]
                for offset in range(0, len(sequence_text), 80)
            )
        genome = "\n".join(genome_lines) + "\n"
        guides = "".join(f"{guide_id}\t{sequence}\n" for guide_id, sequence in mock["guides"])
        truth_columns = ("guide_id", "chrom", "start", "strand", "mm", "db", "rb", "target")
        truth = "\t".join(truth_columns) + "\n"
        truth += "".join("\t".join(map(str, row)) + "\n" for row in mock["truth"])
        return {
            "action": action,
            "stats": mock["stats"],
            "planted_sites": len(mock["truth"]),
            "genome_fasta": genome,
            "guides_tsv": guides,
            "planted_truth_tsv": truth,
        }

    if action not in {"inspect", "chunks", "verify", "rank"}:
        raise ValueError("Choose a supported browser tool.")

    genome_text = _text(payload, "genome", required=action != "rank")
    guides_text = _text(payload, "guides", required=action in {"verify", "rank"})
    if len(genome_text) + len(guides_text) > MAX_REQUEST_BYTES:
        raise ValueError("Combined sequence input is too large for the local web app.")
    config_name = payload.get("config", "C2")
    if not isinstance(config_name, str) or config_name not in engine.CONFIGS:
        raise ValueError("Choose a supported search configuration.")
    if action == "inspect":
        with tempfile.TemporaryDirectory(prefix="geneweaver-web-") as temp_dir:
            path = Path(temp_dir) / "genome.fa"
            path.write_text(genome_text, encoding="utf-8")
            return {"action": action, "report": engine.genome_report(str(path), parser="builtin")}

    if action == "rank":
        guides = _read_guide_text(guides_text)
        raw_hits = payload.get("hits")
        hit_fields = {"guide_id", "chrom", "start", "strand", "mm", "db", "rb", "target"}
        if not isinstance(raw_hits, list) or len(raw_hits) > MAX_RETURNED_HITS:
            raise ValueError(f"Rank up to {MAX_RETURNED_HITS:,} results from the current browser search.")
        hits = []
        for row in raw_hits:
            if not isinstance(row, dict) or set(row) != hit_fields:
                raise ValueError("Search results contain an invalid hit.")
            if any(not isinstance(row[key], str) for key in ("guide_id", "chrom", "strand", "target")):
                raise ValueError("Search results contain an invalid hit.")
            if any(type(row[key]) is not int for key in ("start", "mm", "db", "rb")):
                raise ValueError("Search results contain an invalid hit.")
            if row["start"] < 0 or min(row["mm"], row["db"], row["rb"]) < 0 or row["strand"] not in ("+", "-"):
                raise ValueError("Search results contain an invalid hit.")
            hits.append(engine.Hit(**row))
        if len(guides) > MAX_GUIDES:
            raise ValueError(f"Use no more than {MAX_GUIDES} guides to rank browser results.")
        guide_map = dict(guides)
        ranked = engine.rank_off_targets(hits, guide_map, engine.CONFIGS[config_name]["pam"])
        return {"action": action, "model": "MIT-like heuristic", "hits": ranked}

    genome = _read_genome_text(genome_text)
    genome_bp = sum(map(len, genome.values()))
    if action == "chunks":
        chunk_size = _positive_int(payload, "chunk_size", 10_000, 1_000_000)
        guide_rows = _read_guide_text(guides_text) if guides_text.strip() else []
        guide_len = max((len(sequence) for _, sequence in guide_rows), default=20)
        if not 17 <= guide_len <= 25:
            raise ValueError("Guide lengths must be from 17 to 25 bases.")
        if sum(math.ceil(len(sequence) / chunk_size) for sequence in genome.values()) > MAX_WEB_CHUNKS:
            raise ValueError(f"Chunk plans are limited to {MAX_WEB_CHUNKS:,} chunks.")
        overlap = engine.required_overlap(engine.CONFIGS[config_name], guide_len)
        chunks = []
        for chrom, sequence in genome.items():
            for index, (own_start, own_end, read_start, read_end) in enumerate(
                engine.plan_chunks(len(sequence), chunk_size, overlap), start=1
            ):
                chunks.append({
                    "chrom": chrom,
                    "chunk": index,
                    "owned_start": own_start,
                    "owned_end": own_end,
                    "read_start": read_start,
                    "read_end": read_end,
                    "owned_bp": own_end - own_start,
                    "read_bp": read_end - read_start,
                })
        return {
            "action": action,
            "genome_bp": genome_bp,
            "chunks": chunks,
            "output": engine.format_chunk_plan(
                [len(sequence) for sequence in genome.values()],
                chunk_size,
                engine.CONFIGS[config_name],
                guide_len,
                config_name,
            ),
        }

    if action == "verify":
        guides = _read_guide_text(guides_text)
        config = engine.CONFIGS[config_name]
        has_bulges = bool(config["db"] or config["rb"])
        bp_limit = MAX_BULGE_BP if has_bulges else MAX_VERIFY_BP
        if genome_bp > bp_limit:
            raise ValueError(f"Chunk verification is limited to {bp_limit:,} bp for {config_name}.")
        if len(guides) > MAX_BULGE_GUIDES:
            raise ValueError(f"Chunk verification is limited to {MAX_BULGE_GUIDES} guides.")
        chunk_size = _positive_int(payload, "chunk_size", 10_000, 1_000_000)
        if sum(math.ceil(len(sequence) / chunk_size) for sequence in genome.values()) > MAX_WEB_CHUNKS:
            raise ValueError(f"Chunk verification is limited to {MAX_WEB_CHUNKS:,} chunks.")
        if has_bulges:
            chunked = engine.chunked_search(genome, guides, config, chunk_size)
            reference = engine.oracle_search(genome, guides, config)
            comparison = "chunked oracle vs full oracle"
        else:
            chunked = engine.chunked_search(
                genome, guides, config, chunk_size, search_fn=engine.packed_search
            )
            reference = engine.packed_search(genome, guides, config)
            comparison = "chunked packed search vs full packed search"
        chunked_keys = {hit.key() for hit in chunked}
        reference_keys = {hit.key() for hit in reference}
        return {
            "action": action,
            "ok": chunked_keys == reference_keys,
            "comparison": comparison,
            "chunked_hits": len(chunked_keys),
            "reference_hits": len(reference_keys),
        }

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
    if has_bulges and len(guides) > MAX_BULGE_GUIDES:
        raise ValueError(f"Bulge searches are limited to {MAX_BULGE_GUIDES} guides.")

    started = time.perf_counter()
    if has_bulges:
        hits = engine.oracle_search(genome, guides, config)
    elif genome_bp > bp_limit:
        hits = engine.chunked_search(genome, guides, config, 1_000_000, search_fn=engine.packed_search)
    else:
        hits = engine.packed_search(genome, guides, config)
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
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, data: dict) -> None:
        body = json.dumps(data).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _require_authenticated_user(self) -> bool:
        try:
            config = web_auth.load_auth_config()
        except web_auth.AuthConfigurationError:
            logging.exception("GeneWeaver authentication is misconfigured")
            self._send_json(503, {"error": "Authentication is not configured correctly."})
            return False
        if config is None:
            return True

        authorization = self.headers.get("Authorization", "")
        scheme, separator, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not separator or not token:
            self._send_json(401, {"error": "Sign in to use this GeneWeaver workflow."})
            return False
        try:
            web_auth.verify_access_token(token, config)
        except web_auth.AuthenticationError:
            self._send_json(401, {"error": "Your sign-in has expired. Please sign in again."})
            return False
        except web_auth.AuthServiceUnavailable:
            self._send_json(503, {"error": "Sign-in verification is temporarily unavailable."})
            return False
        return True

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        if route == "/":
            try:
                body = PAGE.read_bytes()
            except OSError:
                self._send_json(500, {"error": "The web page file could not be read."})
                return
            self._send(200, body, "text/html; charset=utf-8")
        elif route == "/favicon.ico":
            favicon = (
                b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
                b'<rect width="64" height="64" rx="14" fill="#10251e"/>'
                b'<path d="M20 16h7l5 32h-7zm17 0h7l-5 32h-7z" fill="#a7f276"/>'
                b'</svg>'
            )
            self._send(200, favicon, "image/svg+xml")
        elif route == "/api/auth/config":
            try:
                config = web_auth.load_auth_config()
            except web_auth.AuthConfigurationError:
                logging.exception("GeneWeaver authentication is misconfigured")
                self._send_json(503, {"error": "Authentication is not configured correctly."})
                return
            self._send_json(200, {
                "enabled": config is not None,
                "development_mode": os.environ.get("APP_ENV", "development").strip().lower() == "development",
                "supabase_url": config.supabase_url if config else "",
                "anon_key": config.anon_key if config else "",
                "redirect_url": (
                    (config.app_base_url or "http://127.0.0.1:8765") if config else ""
                ),
            })
        elif route == "/api/health":
            self._send_json(200, {"ok": True, "app": "GeneWeaver"})
        elif route == "/api/project-inventory":
            if not self._require_authenticated_user():
                return
            self._send_json(200, _project_inventory())
        elif route == "/api/project-data":
            if not self._require_authenticated_user():
                return
            dataset = parse_qs(urlparse(self.path).query).get("dataset", ["mock"])[0]
            if dataset == "20m":
                genome_path = ROOT / "data" / "genome20m.fa"
                guides_path = ROOT / "mock_genome" / "guides.tsv"
            elif dataset == "mock":
                genome_path = ROOT / "mock_genome" / "genome.fa"
                guides_path = ROOT / "mock_genome" / "guides.tsv"
            else:
                self._send_json(400, {"error": "Choose a supported project dataset."})
                return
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
        route = urlparse(self.path).path
        if route not in {"/api/search", "/api/tool"}:
            self._send_json(404, {"error": "Not found."})
            return
        if not self._require_authenticated_user():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > MAX_REQUEST_BYTES:
                raise ValueError(f"Request must contain sequence data and be under {MAX_REQUEST_BYTES:,} bytes.")
            if "application/json" not in self.headers.get("Content-Type", ""):
                raise ValueError("Send the search request as JSON.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request must be a JSON object.")
            result = analyze(payload) if route == "/api/search" else run_tool(payload)
            self._send_json(200, result)
        except (ValueError, RuntimeError, OSError, UnicodeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception:
            logging.exception("Unexpected GeneWeaver web request failure")
            self._send_json(500, {"error": "Search failed unexpectedly. See the server terminal for details."})

    def log_message(self, format_string: str, *args: object) -> None:
        logging.info("%s - %s", self.address_string(), format_string % args)


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = web_auth.load_auth_config()
    host = os.environ.get("HOST", "127.0.0.1")
    if host not in {"localhost", "127.0.0.1", "::1"} and os.environ.get("APP_ENV", "development").lower() != "production":
        raise RuntimeError("Binding outside localhost requires APP_ENV=production and configured authentication.")
    try:
        port = int(os.environ.get("PORT", "8765"))
    except ValueError as exc:
        raise RuntimeError("PORT must be an integer from 1 to 65535.") from exc
    if not 1 <= port <= 65535:
        raise RuntimeError("PORT must be an integer from 1 to 65535.")
    server = ThreadingHTTPServer((host, port), GeneWeaverHandler)
    server.daemon_threads = True
    if config and os.environ.get("APP_ENV", "").lower() == "production":
        print(f"GeneWeaver is running behind the configured HTTPS origin: {config.app_base_url}")
    else:
        display_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
        print(f"GeneWeaver is running at http://{display_host}:{port}")
    print("Press Ctrl+C to stop the server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping GeneWeaver.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
