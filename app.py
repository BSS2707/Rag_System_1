"""
Universal Multilingual PDF Chat AI
Flask + Ollama + Qwen 2.5 7B + BGE-M3 + Auto Language Detection + Gen-Z Chat Understanding

Run: python app.py
Opens http://127.0.0.1:5000/ automatically in the default web browser.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import queue
import re
import sqlite3
import sys
import threading
import traceback
import uuid
import webbrowser
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import io
import numpy as np
import requests
from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

# Optional dotenv
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# PyMuPDF
try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None

# OCR engines: RapidOCR (built-in ONNX) + optional pytesseract
try:
    from rapidocr_onnxruntime import RapidOCR
    RAPID_OCR_ENGINE = RapidOCR()
    HAS_RAPID_OCR = True
except Exception:
    RAPID_OCR_ENGINE = None
    HAS_RAPID_OCR = False

try:
    import pytesseract
    from PIL import Image
    HAS_OCR_MODULE = True
except ImportError:
    HAS_OCR_MODULE = False


# --------------------------------------------------------------------------- #
# Configuration & Paths
# --------------------------------------------------------------------------- #
def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR") or (BASE_DIR / "data")).resolve()
UPLOAD_DIR = (DATA_DIR / "uploads").resolve()
TEXT_DIR = (DATA_DIR / "extracted_text").resolve()
VECTOR_DIR = (DATA_DIR / "vector_store").resolve()
DB_DIR = (DATA_DIR / "database").resolve()
DB_PATH = (DB_DIR / "app.db").resolve()
LOGS_DIR = (BASE_DIR / "logs").resolve()

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = env_int("PORT", 5000)

CHAT_PROVIDER = os.environ.get("CHAT_PROVIDER", "ollama").strip().lower()
CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen2.5:7b")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
DEFAULT_CHAT_MODEL = f"groq:{GROQ_MODEL}" if CHAT_PROVIDER == "groq" else CHAT_MODEL
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")

# Safe context window for 6GB GPUs to prevent CUDA buffer overrun (0xc0000409)
NUM_CTX = env_int("OLLAMA_NUM_CTX", 2048)
TEMPERATURE = env_float("TEMPERATURE", 0.2)

MAX_UPLOAD_MB = env_int("MAX_UPLOAD_MB", 10)
CHUNK_SIZE = env_int("CHUNK_SIZE", 1000)
CHUNK_OVERLAP = env_int("CHUNK_OVERLAP", 150)
EMBED_BATCH = env_int("EMBED_BATCH", 16)
MIN_PAGE_CHARS = env_int("MIN_PAGE_CHARS", 25)
MIN_TOTAL_CHARS = 20

TOP_K = env_int("TOP_K", 6)
TOP_K_LIST = env_int("TOP_K_LIST", 16)
SUMMARY_CHUNKS = env_int("SUMMARY_CHUNKS", 10)
CONTEXT_CHAR_BUDGET = env_int("CONTEXT_CHAR_BUDGET", 4500)
CONTEXT_CHAR_BUDGET_LIST = env_int("CONTEXT_CHAR_BUDGET_LIST", 6000)
FULL_CONTEXT_CHARS = env_int("FULL_CONTEXT_CHARS", 4000)
HISTORY_TOKEN_BUDGET = env_int("HISTORY_TOKEN_BUDGET", 1200)
RELEVANCE_THRESHOLD = env_float("RELEVANCE_THRESHOLD", 0.28)
MAX_MESSAGE_CHARS = 8000
MAX_CONCURRENT_CHATS = env_int("MAX_CONCURRENT_CHATS", 2)
REQ_TIMEOUT_GEN = env_int("REQ_TIMEOUT_GEN", 180)
REQ_TIMEOUT_EMBED = env_int("REQ_TIMEOUT_EMBED", 120)

OCR_ENABLED = env_bool("OCR_ENABLED", True)
TESSERACT_CMD = os.environ.get("TESSERACT_CMD")
if TESSERACT_CMD and HAS_OCR_MODULE:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

JOBS: queue.Queue = queue.Queue()
ACTIVE_GENERATIONS: Dict[str, Dict[str, Any]] = {}
ACTIVE_GEN_LOCK = threading.Lock()

# Ensure directories exist
for p in (DATA_DIR, UPLOAD_DIR, TEXT_DIR, VECTOR_DIR, DB_DIR, LOGS_DIR):
    p.mkdir(parents=True, exist_ok=True)

# Logging
log_file = LOGS_DIR / "app.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, encoding="utf-8"),
    ],
)
log = logging.getLogger("pdf_chat_ai")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.config["JSON_AS_ASCII"] = False
try:
    app.json.ensure_ascii = False
except AttributeError:
    pass


# --------------------------------------------------------------------------- #
# Database Layer (SQLite with WAL mode)
# --------------------------------------------------------------------------- #
SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    stored_name TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size INTEGER DEFAULT 0,
    pages INTEGER DEFAULT 0,
    chars INTEGER DEFAULT 0,
    chunks INTEGER DEFAULT 0,
    status TEXT NOT NULL,
    progress INTEGER DEFAULT 0,
    message TEXT DEFAULT '',
    ocr_pages INTEGER DEFAULT 0,
    embedded INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_sha ON documents(sha256);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    page INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id, idx);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    sources TEXT DEFAULT '[]',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id, id);
"""


@contextmanager
def db():
    conn = sqlite3.connect(str(DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_doc(doc_id: str) -> Optional[Dict[str, Any]]:
    with db() as c:
        r = c.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
    return dict(r) if r else None


def update_doc(doc_id: str, **fields: Any) -> None:
    if not fields:
        return
    cols = ", ".join(f"{k}=?" for k in fields)
    with db() as c:
        c.execute(f"UPDATE documents SET {cols} WHERE id=?", (*fields.values(), doc_id))


def serialize_doc(d: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": d["id"],
        "filename": d["filename"],
        "size": d["size"],
        "pages": d["pages"],
        "chunks": d["chunks"],
        "status": d["status"],
        "progress": d["progress"],
        "message": d["message"],
        "error": d["message"] if d["status"] == "failed" else None,
        "ocr_pages": d["ocr_pages"],
        "embedded": bool(d["embedded"]),
        "ready": d["status"] in ("ready", "partial"),
        "created_at": d["created_at"],
    }


# --------------------------------------------------------------------------- #
# Ollama Client
# --------------------------------------------------------------------------- #
class OllamaError(Exception):
    def __init__(self, message: str, code: str = "ollama_error", status: int = 503):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status


class ChatAPIError(Exception):
    def __init__(self, message: str, code: str = "chat_api_error", status: int = 502):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status


def available_groq_models() -> List[str]:
    if not GROQ_API_KEY:
        return []
    try:
        response = requests.get(
            f"{GROQ_BASE_URL}/models",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            timeout=10,
        )
        if response.status_code != 200:
            return []
        model_ids = [item.get("id", "") for item in response.json().get("data", [])]
    except (requests.RequestException, ValueError, AttributeError, TypeError):
        return []

    excluded = ("whisper", "guard", "orpheus")
    return sorted(model_id for model_id in model_ids if model_id and not any(term in model_id.lower() for term in excluded))


def default_chat_model(groq_models: Optional[List[str]] = None) -> str:
    if CHAT_PROVIDER != "groq":
        return CHAT_MODEL
    models = available_groq_models() if groq_models is None else groq_models
    if GROQ_MODEL in models:
        selected = GROQ_MODEL
    elif "openai/gpt-oss-120b" in models:
        selected = "openai/gpt-oss-120b"
    elif models:
        selected = models[0]
    else:
        selected = GROQ_MODEL
    return f"groq:{selected}"


def _groq_chat(
    messages: List[Dict[str, str]],
    model: str,
    temperature: Optional[float],
    timeout: Optional[int],
) -> str:
    if not GROQ_API_KEY:
        raise ChatAPIError(
            "Groq is selected but GROQ_API_KEY is not configured. Add your key to the environment or .env file.",
            "groq_api_key_missing",
            503,
        )

    groq_model = model.removeprefix("groq:")
    try:
        response = requests.post(
            f"{GROQ_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json={
                "model": groq_model,
                "messages": messages,
                "temperature": TEMPERATURE if temperature is None else temperature,
                "max_tokens": 600,
            },
            timeout=timeout or REQ_TIMEOUT_GEN,
        )
    except requests.exceptions.Timeout:
        raise ChatAPIError("Groq took too long to respond. Please retry.", "groq_timeout", 504)
    except requests.RequestException as e:
        raise ChatAPIError(f"Could not connect to Groq: {e}", "groq_unreachable", 503)

    if response.status_code != 200:
        try:
            detail = response.json().get("error", {}).get("message", response.text[:250])
        except (ValueError, AttributeError):
            detail = response.text[:250]
        status = 401 if response.status_code in (401, 403) else 429 if response.status_code == 429 else 502
        code = "groq_auth_error" if status == 401 else "groq_rate_limited" if status == 429 else "groq_request_failed"
        raise ChatAPIError(f"Groq request failed ({response.status_code}): {detail}", code, status)

    try:
        content = response.json()["choices"][0]["message"]["content"]
        return strip_think(content)
    except (ValueError, KeyError, IndexError, TypeError):
        raise ChatAPIError("Groq returned an empty or invalid response.", "groq_invalid_response")


def _ollama(method: str, path: str, timeout: int, **kw: Any) -> requests.Response:
    try:
        return requests.request(method, OLLAMA_BASE_URL + path, timeout=timeout, **kw)
    except requests.exceptions.ConnectionError:
        raise OllamaError(
            f"Cannot reach Ollama at {OLLAMA_BASE_URL}. Ensure Ollama is running (`ollama serve`).",
            "ollama_unreachable",
            503,
        )
    except requests.exceptions.Timeout:
        raise OllamaError(
            f"Ollama took too long to respond ({timeout}s). The model may still be loading or system is under load.",
            "ollama_timeout",
            504,
        )
    except requests.RequestException as e:
        raise OllamaError(f"Ollama network error: {str(e)}", "ollama_error", 503)


def installed_models() -> List[str]:
    r = _ollama("GET", "/api/tags", 6)
    if r.status_code != 200:
        raise OllamaError(f"Ollama returned HTTP {r.status_code} on /api/tags.", "ollama_error")
    try:
        return [m.get("name", "") for m in r.json().get("models", [])]
    except Exception:
        raise OllamaError("Failed to parse Ollama model list.", "ollama_invalid")


def model_installed(name: str, installed: List[str]) -> bool:
    if name in installed:
        return True
    if ":" not in name:
        return f"{name}:latest" in installed
    if name.endswith(":latest"):
        base = name[:-7]
        return base in installed or f"{base}:latest" in installed
    return False


def strip_think(text: str) -> str:
    text = text or ""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def embed_texts(texts: List[str]) -> np.ndarray:
    """Return L2-normalised float32 embeddings using bge-m3, shape (len(texts), dim)."""
    if not texts:
        return np.zeros((0, 1024), dtype=np.float32)
    out: List[List[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i : i + EMBED_BATCH]
        r = _ollama(
            "POST",
            "/api/embed",
            REQ_TIMEOUT_EMBED,
            json={"model": EMBEDDING_MODEL, "input": batch},
        )
        if r.status_code == 404:
            # Fallback to single /api/embeddings for older Ollama
            vecs = []
            for t in batch:
                r2 = _ollama(
                    "POST",
                    "/api/embeddings",
                    REQ_TIMEOUT_EMBED,
                    json={"model": EMBEDDING_MODEL, "prompt": t},
                )
                if r2.status_code == 404 and "model" in r2.text.lower():
                    raise OllamaError(
                        f"Embedding model '{EMBEDDING_MODEL}' is not installed in Ollama. Pull it with: ollama pull {EMBEDDING_MODEL}",
                        "model_missing",
                    )
                if r2.status_code != 200:
                    raise OllamaError(f"Embedding failed: {r2.text[:250]}", "embed_failed")
                vecs.append(r2.json().get("embedding"))
        else:
            if r.status_code == 404 and "model" in r.text.lower():
                raise OllamaError(
                    f"Embedding model '{EMBEDDING_MODEL}' is not installed in Ollama. Pull it with: ollama pull {EMBEDDING_MODEL}",
                    "model_missing",
                )
            if r.status_code != 200:
                raise OllamaError(f"Embedding failed: {r.text[:250]}", "embed_failed")
            try:
                vecs = r.json().get("embeddings")
            except Exception:
                vecs = None

        if not vecs or len(vecs) != len(batch) or any(not v for v in vecs):
            raise OllamaError("Ollama returned an empty or invalid embedding vector.", "ollama_invalid")
        out.extend(vecs)

    arr = np.asarray(out, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def chat_llm(
    messages: List[Dict[str, str]],
    model: str = DEFAULT_CHAT_MODEL,
    temperature: Optional[float] = None,
    timeout: Optional[int] = None,
) -> str:
    if model.startswith("groq:"):
        return _groq_chat(messages, model, temperature, timeout)

    ctx = min(NUM_CTX, 3072)
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": TEMPERATURE if temperature is None else temperature,
            "num_ctx": ctx,
            "num_predict": 600,
        },
    }
    r = _ollama("POST", "/api/chat", timeout or REQ_TIMEOUT_GEN, json=payload)
    if r.status_code == 404 and "model" in r.text.lower():
        # Fallback to an available installed model if requested one is missing
        installed = []
        try:
            installed = installed_models()
        except Exception:
            pass
        for alt in [m for m in ("qwen2.5:3b", "qwen2.5:1.5b", "qwen2.5:7b", "qwen3:0.6b") if model_installed(m, installed)]:
            payload["model"] = alt
            r = _ollama("POST", "/api/chat", timeout or REQ_TIMEOUT_GEN, json=payload)
            if r.status_code == 200:
                break
        if r.status_code != 200:
            raise OllamaError(
                f"Chat model '{model}' is not installed in Ollama. Pull it with: ollama pull {model}",
                "model_missing",
            )

    # Detect CUDA OOM, stack buffer overrun (exit status 0xc0000409), or llama-server crash
    is_cuda_or_mem_crash = (
        r.status_code != 200 and (
            "cuda" in r.text.lower()
            or "0xc0000409" in r.text.lower()
            or "buffer" in r.text.lower()
            or "terminated" in r.text.lower()
            or "overrun" in r.text.lower()
            or "out of memory" in r.text.lower()
            or r.status_code == 500
        )
    )

    if is_cuda_or_mem_crash:
        log.warning("Ollama generation had CUDA/memory error on '%s': %s", model, r.text[:200])
        import time
        time.sleep(1.2)  # Pause to give Ollama process manager time to recycle llama-server

        installed = []
        try:
            installed = installed_models()
        except Exception:
            pass

        # Candidates to try in order of safety & low VRAM footprint
        candidates = []
        if model != "qwen2.5:3b" and model_installed("qwen2.5:3b", installed):
            candidates.append("qwen2.5:3b")
        if model != "qwen2.5:1.5b" and model_installed("qwen2.5:1.5b", installed):
            candidates.append("qwen2.5:1.5b")
        if model not in candidates:
            candidates.append(model)

        recovered = False
        for alt in candidates:
            try:
                log.info("Retrying chat generation with fallback model '%s' (num_ctx=2048)...", alt)
                payload["model"] = alt
                payload["options"]["num_ctx"] = 2048
                payload["options"]["num_predict"] = 500
                r = _ollama("POST", "/api/chat", timeout or REQ_TIMEOUT_GEN, json=payload)
                if r.status_code == 200:
                    recovered = True
                    break
            except Exception as e:
                log.warning("Retry on '%s' failed: %s", alt, e)
                time.sleep(0.8)

        if not recovered and r.status_code != 200:
            raise OllamaError(f"Chat generation failed: {r.text[:250]}", "gen_failed")

    try:
        data = r.json()
        return strip_think(data.get("message", {}).get("content", ""))
    except Exception:
        raise OllamaError("Failed to parse Ollama response.", "ollama_invalid")


# --------------------------------------------------------------------------- #
# Automatic Language and Intent Detection Engine
# --------------------------------------------------------------------------- #
# Unicode ranges
SCRIPTS = [
    ("Gujarati", re.compile(r"[\u0A80-\u0AFF]")),
    ("Devanagari", re.compile(r"[\u0900-\u097F]")),
    ("Bengali", re.compile(r"[\u0980-\u09FF]")),
    ("Gurmukhi", re.compile(r"[\u0A00-\u0A7F]")),
    ("Tamil", re.compile(r"[\u0B80-\u0BFF]")),
    ("Telugu", re.compile(r"[\u0C00-\u0C7F]")),
    ("Kannada", re.compile(r"[\u0C80-\u0CFF]")),
    ("Malayalam", re.compile(r"[\u0D00-\u0D7F]")),
    ("Odia", re.compile(r"[\u0B00-\u0B7F]")),
    ("Arabic", re.compile(r"[\u0600-\u06FF]")),
]

# Devanagari language distinctions
SANSKRIT_WORDS = re.compile(
    r"\b(अस्ति|भवति|किम्|कथम्|कुत्र|यदा|तदा|सर्वम्|नमः|वदतु|पठतु|संस्कृतम्|तत्|इदम्)\b"
)
MARATHI_WORDS = re.compile(
    r"\b(आहे|नाही|काय|कसे|कधी|कुठे|आम्ही|तुम्ही|करा|झाले|पाहिजे|सांगा|माहित)\b"
)

# Gujlish patterns (Romanized Gujarati)
# Notice: '6', '6e', '6a' in Gujlish message represent 'છે'
GUJLISH_KEYWORDS = [
    r"\b6\b", r"\b6e\b", r"\b6a\b", r"\bchhe\b", r"\bche\b", r"\bchha\b", r"\bch\b",
    r"\bsu\b", r"\bshu\b", r"\bsoo\b", r"\bkem\b", r"\bkm\b", r"\bnathi\b", r"\bnthi\b",
    r"\bmare\b", r"\bmre\b", r"\bthay\b", r"\bthse\b", r"\bthashe\b", r"\bsamjaav\b",
    r"\bsmjav\b", r"\bsamjavo\b", r"\baapo\b", r"\bapo\b", r"\bjoiye\b", r"\bjoye\b",
    r"\bjoie\b", r"\bjoi\s*e\b", r"\bketla\b", r"\bktla\b", r"\bketli\b", r"\bketlu\b", r"\bmathi\b",
    r"\bmthi\b", r"\bkya\s*thi\b", r"\bkyathi\b", r"\bavyo\b", r"\bavya\b", r"\brakhjo\b",
    r"\brakho\b", r"\bkrishu\b", r"\baa\b", r"\bpela\b", r"\bpeli\b", r"\bpelu\b",
    r"\bevu\b", r"\bkevay\b", r"\bmane\b", r"\bamne\b", r"\btame\b", r"\btamne\b", r"\bkaro\b",
    r"\bpan\b", r"\bpn\b", r"\bbadha\b", r"\bbadhaa\b", r"\bshodh\b", r"\bkahe\b",
    r"\bkaale\b", r"\bkal\b", r"\bpatel\b", r"\bsharma\b", r"\bsolanki\b", r"\bhardik\b",
    r"\bsani\b", r"\bshani\b", r"\bseni\b", r"\bsheni\b", r"\bsena\b", r"\bshana\b",
    r"\bkoni\b", r"\bkono\b", r"\bvishe\b", r"\bvise\b", r"\bbabat\b", r"\bvishay\b",
    r"\bmahiti\b", r"\bkon\b", r"\bkone\b", r"\bdandi\b",
]
GUJLISH_RE = re.compile(r"|".join(GUJLISH_KEYWORDS), re.IGNORECASE)

# Hinglish patterns (Romanized Hindi)
HINGLISH_KEYWORDS = [
    r"\bh\b", r"\bhai\b", r"\bhain\b", r"\bkya\b", r"\bkyu\b", r"\bq\b", r"\bkyun\b",
    r"\bbta\b", r"\bbtao\b", r"\bbatana\b", r"\bsmjhao\b", r"\bsamjhao\b", r"\bkrdo\b",
    r"\bkar\s*do\b", r"\bmein\b", r"\bme\b", r"\bm\b", r"\bnhi\b", r"\bnahi\b",
    r"\bmtlb\b", r"\bmatlab\b", r"\bkese\b", r"\bkaise\b", r"\bchahiye\b", r"\bchaiye\b",
    r"\bpr\b", r"\bpar\b", r"\biska\b", r"\biski\b", r"\bisko\b", r"\bkiska\b",
    r"\bkaro\b", r"\bkarein\b", r"\bkare\b", r"\bkarna\b", r"\bbataiye\b", r"\byeh\b",
    r"\bwoh\b", r"\bkuch\b", r"\baur\b", r"\bbhi\b", r"\bkaun\b", r"\bkoun\b",
    r"\bjaankari\b", r"\bjankari\b", r"\bbaare\b", r"\bbare\b", r"\bhume\b", r"\bmujhe\b",
]
HINGLISH_RE = re.compile(r"|".join(HINGLISH_KEYWORDS), re.IGNORECASE)

# Punjabi patterns (Romanized Punjabi)
PUNJABI_KEYWORDS = [
    r"\bmainu\b", r"\bsaanu\b", r"\bchahidi\b", r"\bchahida\b", r"\bdasso\b", r"\bdaso\b",
    r"\bkaun\s*hai\s*ji\b", r"\bkaun\s*aa\b", r"\bkiddan\b", r"\bveere\b", r"\bpaaji\b",
    r"\bvich\b", r"\bkithon\b", r"\bhunda\b", r"\bhundi\b", r"\bkardi\b", r"\bkarda\b",
    r"\btussi\b", r"\bsaade\b", r"\bsohna\b", r"\bchangga\b", r"\bgal\b", r"\bkade\b",
]
PUNJABI_ROMAN_RE = re.compile(r"|".join(PUNJABI_KEYWORDS), re.IGNORECASE)

# Marathi patterns (Romanized Marathi)
MARATHI_ROMAN_KEYWORDS = [
    r"\bkon\s*aahe\b", r"\bmala\b", r"\baamhala\b", r"\btumhala\b", r"\bhavi\b", r"\bhave\b",
    r"\bsanga\b", r"\bbaddal\b", r"\bvishayi\b", r"\bkasa\b", r"\bkase\b", r"\bkuthe\b",
    r"\bkadhi\b", r"\baamhi\b", r"\btumhi\b", r"\bnahi\b", r"\bkay\b", r"\bjhale\b",
    r"\bdya\b", r"\bbagha\b",
]
MARATHI_ROMAN_RE = re.compile(r"|".join(MARATHI_ROMAN_KEYWORDS), re.IGNORECASE)

# Targeted person / topic patterns across dialects and scripts
TARGET_PATTERNS = [
    # Gujlish / Gujarati: 'mane Dandi vise ni mahiti joi e chhe', 'Dandi vishe mahiti aapo'
    r"^(?:mane\s+|amne\s+)?(.+?)\s+(?:vishe|vise|babat)(?:\s+(?:ni|na|nu))?(?:\s+mahiti)?(?:\s+(?:joi\s*e|joiye|joye|aapo|apo|chhe|6|che))*\??$",
    r"^(.+?)\s+(?:kon\s+chhe|kon\s+che|kon\s+6|kone\s+che|kone\s+chhe|kon\s+h|kon\s+hai|kon\s+aahe|kaun\s+hai|kaun\s+aa)(?:\s+(?:ji|re|bhai|chhe|hai))*\??$",
    r"^(?:who\s+(?:is|was)|tell\s+me\s+about|information\s+about|details\s+about|give\s+details\s+of)\s+(.+?)\??$",
    r"^(?:mujhe\s+|hume\s+)?(.+?)\s+(?:ke\s+baare\s+mein|k\s+bare\s+m|ki\s+jaankari|ki\s+jankari)(?:\s+(?:chahiye|batao|bataiye|dijiye|hai|h))*\??$",
    r"^(?:mainu\s+|saanu\s+)?(.+?)\s+(?:baare|bare)(?:\s+(?:jankari|dasso|daso|chahidi|chahida|hai|ji))*\??$",
    r"^(?:mala\s+|aamhala\s+)?(.+?)\s+(?:baddal|vishayi)(?:\s+(?:mahiti|havi|have|sanga|aahe))*\??$",
    # Gujarati script: 'હાર્દિક સોલંકી કોણ છે?', 'મને દાંડી વિશેની માહિતી જોઈએ છે'
    r"^(?:મને\s+|અમને\s+)?(.+?)\s+વિશે(?:ની\s+માહિતી)?(?:\s+જોઈએ\s+છે|\s+જોઈએ|\s+આપો)?\??$",
    r"^(.+?)\s+કોણ\s+છે\??$",
    # Devanagari Hindi / Marathi: 'हार्दिक सोलंकी कौन है?', 'दांडी के बारे में जानकारी'
    r"^(.+?)\s+(?:कौन\s+है|कोण\s+आहे)\??$",
    r"^(?:मुझे\s+)?(.+?)\s+(?:के\s+बारे\s+में(?:\s+जानकारी)?|बद्दल\s+माहिती)(?:\s+(?:चाहिए|सांगा|हवी))?\??$",
    # Gurmukhi Punjabi: 'ਹਾਰਦਿਕ ਸੋਲੰਕੀ ਕੌਣ ਹੈ?'
    r"^(.+?)\s+ਕੌਣ\s+ਹੈ\??$",
    r"^(?:ਮੈਨੂੰ\s+)?(.+?)\s+ਬਾਰੇ(?:\s+ਜਾਣਕਾਰੀ)?(?:\s+ਚਾਹੀਦੀ\s+ਹੈ|\s+ਦੱਸੋ)?\??$",
]


def extract_targeted_entity(msg: str) -> Optional[str]:
    """
    Extract targeted entity or topic from questions like:
    - 'Hardik Solanki kon chhe?' -> 'Hardik Solanki'
    - 'mane Dandi vise ni mahiti joi e chhe' -> 'Dandi'
    - 'who is Smit Patel' -> 'Smit Patel'
    - 'હાર્દિક સોલંકી કોણ છે?' -> 'હાર્દિક સોલંકી'
    """
    m = msg.strip().rstrip("?.,! ")
    for pat in TARGET_PATTERNS:
        match = re.match(pat, m, re.IGNORECASE)
        if match:
            ent = match.group(1).strip()
            ent = re.sub(
                r"^(about|for|regarding|tell me about|info on|mane|mujhe|mala|mainu|amne|aamhala|saanu)\s+",
                "",
                ent,
                flags=re.I,
            ).strip()
            if ent and len(ent) >= 2:
                return ent
    return None


def get_target_not_found_message(target: str, response_lang: str) -> str:
    lang = (response_lang or "").lower()
    if "gujarati" in lang:
        return f"આ અપલોડ કરેલા દસ્તાવેજમાં **{target}** વિશે કોઈ માહિતી આપવામાં આવી નથી."
    if "guj" in lang:
        return f"Aa uploaded document ma **{target}** vishe koi mahiti aapi nathi."
    if "hindi" in lang:
        return f"इस अपलोड किए गए दस्तावेज़ में **{target}** के बारे में कोई जानकारी नहीं दी गई है।"
    if "hin" in lang:
        return f"Is uploaded document mein **{target}** ke baare mein koi jaankari nahi di gayi hai."
    if "punjabi" in lang and "roman" not in lang:
        return f"ਇਸ ਅਪਲੋਡ ਕੀਤੇ ਦਸਤਾਵੇਜ਼ ਵਿੱਚ **{target}** ਬਾਰੇ ਕੋਈ ਜਾਣਕਾਰੀ ਨਹੀਂ ਦਿੱਤੀ ਗਈ।"
    if "punjabi" in lang:
        return f"Is uploaded document vich **{target}** baare koi jankari nahi ditti gayi."
    if "marathi" in lang and "roman" not in lang:
        return f"या अपलोड केलेल्या दस्तऐवजात **{target}** बद्दल कोणतीही माहिती दिलेली नाही।"
    if "marathi" in lang:
        return f"Ya uploaded document madhe **{target}** baddal kahi mahiti dileli nahi."
    return f"The uploaded document does not contain any information about **{target}**."


def get_corrupted_document_message(response_lang: str, target: Optional[str] = None) -> str:
    lang = (response_lang or "").lower()
    target_part_guj = f" હોવાથી **{target}** વિશે" if target else ""
    target_part_gujlish = f", jethi **{target}** vishe" if target else ""
    target_part_hin = f" होने के कारण **{target}** के बारे में" if target else ""
    target_part_hinglish = f", isliye **{target}** ke baare mein" if target else ""
    target_part_eng = f" regarding **{target}**" if target else ""

    if "gujarati" in lang:
        return f"આ અપલોડ કરેલી PDF માં લખાણ અવાચ્ય (corrupted/non-Unicode font) છે.{target_part_guj} ચોક્કસ વિગતો વાંચી શકાતી નથી. દસ્તાવેજના ફોન્ટ એન્કોડિંગની મર્યાદાના કારણે અંદાજ લગાવવામાં આવતો નથી. કૃપા કરીને સ્પષ્ટ યુનિકોડ PDF અપલોડ કરો."
    if "guj" in lang:
        return f"Aa uploaded PDF ma text corrupted/unreadable font ma chhe{target_part_gujlish} chokkas vigat vanchi sakati nathi. Document na font encoding ni maryada lidhe koi andaj lagavi sakato nathi. Krupa kari ne readable digital Unicode PDF upload karo."
    if "hindi" in lang:
        return f"इस अपलोड की गई PDF में टेक्स्ट दूषित / अवाच्य (corrupted font) है{target_part_hin} सटीक विवरण नहीं पढ़ा जा सका। सिस्टम बिना पुख्ता सबूत के अनुमान नहीं लगाता। कृपया स्पष्ट डिजिटल यूनिकोड PDF अपलोड करें।"
    if "hin" in lang:
        return f"Is uploaded PDF mein text corrupted/unreadable font mein hai{target_part_hinglish} exact details read nahi ho pa rahi hain. Limitation ke karan system guess nahi karta. Kripya readable digital Unicode PDF upload karein."
    if "punjabi" in lang and "roman" not in lang:
        return f"ਇਸ ਅਪਲੋਡ ਕੀਤੀ PDF ਵਿੱਚ ਟੈਕਸਟ ਪੜ੍ਹਨਯੋਗ ਨਹੀਂ ਹੈ (corrupted font). ਕਿਰਪਾ ਕਰਕੇ ਸਾਫ਼ ਯੂਨੀਕੋਡ PDF ਅਪਲੋਡ ਕਰੋ।"
    if "punjabi" in lang:
        return f"Is uploaded PDF vich text unreadable / corrupted font vich hai. Kripya readable Unicode PDF upload karo."
    if "marathi" in lang and "roman" not in lang:
        return f"या अपलोड केलेल्या PDF मधील मजकूर अवाच्य / दूषित (corrupted font) आहे. कृपया स्पष्ट डिजिटल युनिकोड PDF अपलोड करा."
    if "marathi" in lang:
        return f"Ya uploaded PDF madhe text corrupted/unreadable font madhe aahe. Krupaya spashtha Unicode PDF upload kara."
    return f"The text in this uploaded PDF is corrupted or unreadable due to non-Unicode legacy font encoding{target_part_eng}. The system reports this limitation instead of guessing. Please upload a clear or digital Unicode PDF."

# Gen-Z & WhatsApp short forms
GENZ_SLANG_MAP = {
    "gm": "good morning",
    "gn": "good night",
    "brb": "be right back",
    "btw": "by the way",
    "idk": "i don't know",
    "ikr": "i know right",
    "lol": "laughing",
    "lmao": "laughing",
    "omg": "oh my god",
    "fr": "for real",
    "ngl": "not gonna lie",
    "rn": "right now",
    "asap": "as soon as possible",
    "plz": "please",
    "pls": "please",
    "thx": "thanks",
    "ty": "thank you",
    "u": "you",
    "ur": "your",
    "wht": "what",
    "wt": "what",
    "bc": "because",
    "tbh": "to be honest",
}

# Original document text requests
ORIGINAL_TEXT_RE = re.compile(
    r"\b(original\s*(letter|text|doc|document|english|eng|chahiye|aap|j\s*aap|joiye|rakhjo)?|"
    r"exact\s*(line|text|wording)|verbatim|letter\s*eng(lish)?\s*ma\s*j|"
    r"english\s*ma\s*j\s*rakhjo|eng\s*ma\s*j\s*rakhjo|original\b.*?\b(english|eng|letter|doc|aap|chahiye|joiye))\b",
    re.IGNORECASE,
)

# Explanation / translation requests
EXPLAIN_RE = re.compile(
    r"\b(explain|samjaav|smjav|samjavo|smjhao|samjhao|btao|bta|batana|samjuti|meaning|matlab|mtlb)\b",
    re.IGNORECASE,
)

TRANSLATE_RE = re.compile(
    r"\b(translate|translation|bhashantar|anuvad|tarjuma)\b",
    re.IGNORECASE,
)

# Intent patterns
COUNT_RE = re.compile(
    r"\b(how\s*many|number\s*of|count|total|kitne|kitna|kitni|ketla|ketli|ketlu|ktla|ktle|all-raunder|all-rounder|kul)\b|"
    r"કેટલા|કેટલી|કેટલું|कितने|कितना|कितनी",
    re.IGNORECASE,
)
SUMMARY_RE = re.compile(
    r"\b(summar(y|ize)?|summry|sumary|overview|gist|saransh|saaransh|"
    r"sani\s*pdf|shani\s*pdf|seni\s*pdf|sheni\s*pdf|kashani\s*pdf|"
    r"sena\s*mate|shana\s*mate|sena\s*vishe|sena\s*babat|"
    r"su\s*6|su\s*6e|su\s*6a|su\s*che|su\s*chhe|shu\s*6|shu\s*6e|shu\s*che|shu\s*chhe|"
    r"kya\s*likha\s*h|kya\s*hai|kya\s*h|kis\s*bare|kis\s*baare|kiski\s*pdf|kiske\s*liye|"
    r"what\s*is\s*this\s*pdf|what\s*is\s*this\s*doc|about\s*this\s*pdf|about\s*this\s*document|"
    r"aa\s*su\s*6|aa\s*su\s*che|aa\s*shu\s*6|aa\s*su\s*kevay|ye\s*kya\s*h)\b|"
    r"શેની|શેના|વિશે|સારાંશ|વિગત",
    re.IGNORECASE,
)
CITATION_QUERY_RE = re.compile(
    r"\b(kya\s*thi\s*avyo|kyathi\s*avyo|kaha\s*se\s*aaya|where\s*did\s*this\s*come\s*from|source\s*kya|citation)\b|"
    r"ક્યાંથી\s*આવ્યો|ક્યાં\s*થી\s*આવ્યો",
    re.IGNORECASE,
)

# Important Questions patterns (e.g. "give a imp question of this pdf", "imp prashno aapo", etc.)
IMP_QUESTIONS_RE = re.compile(
    r"\b(imp(ortant)?\s*que(stions?|stion|dtion)?|key\s*questions?|main\s*questions?|exam\s*questions?|"
    r"quiz\s*(questions?)?|study\s*questions?|test\s*questions?|question\s*bank|possible\s*questions?|"
    r"imp\s*prashno?|mahatvapurna\s*prashno?|mahatvapurna\s*sawal|"
    r"prashno\s*aapo|sawal\s*batao|questions?\s*batao|questions?\s*aapo|"
    r"questions?\s*nikalo|questions?\s*kado|prashn\s*batao|quedtion)\b|"
    r"\b(give|gave|generate|create|provide|ask|make|frame)\b.*?\b(questions?|prashno?|sawal|que|quedtion)\b|"
    r"મહત્વના\s*પ્રશ્નો|મહત્વપૂર્ણ\s*પ્રશ્નો|પ્રશ્નો\s*આપો|महत्वपूर्ण\s*प्रश्न",
    re.IGNORECASE,
)

# Mathematical questions & problem-solving patterns (e.g. "matimachical queaction to slove it", "calculate", etc.)
MATH_RE = re.compile(
    r"\b(math(ematical|ematics)?\s*que(stions?|action)?|matimachical\s*que(action|stion)?|math\s*problem|math\s*que|"
    r"solve\s*(this|it|math|problem|equation|calculation)?|slove\s*(it|this)?|"
    r"calculat(e|ion)|ganit|hisab|gantari|formula|step\s*by\s*step\s*sol(ve|ution)|"
    r"numerical|algebra|arithmetic|percentage|ratio|derive|equation)\b|"
    r"\b(matimachical|mathematical|maths|math)\b|"
    r"ગણિત|હિસાબ|ગણતરી|સમીકરણ|गणित|हिसाब|गणना|हल\s*करो|સોલ્વ",
    re.IGNORECASE,
)

# General Knowledge / Definition patterns (e.g. "what is pm", "what ispm", "pm meaning", etc.)
GK_RE = re.compile(
    r"^\s*(what\s*is|what\s*ispm|who\s*is|define|meaning\s*of|full\s*form\s*of|stand\s*for|kya\s*hai|kya\s*h|su\s*6|su\s*che|kevay)\s+([a-zA-Z0-9\s\-]+)\??$",
    re.IGNORECASE,
)


def detect_language_and_intent(message: str, conversation_context: Optional[str] = None) -> Dict[str, Any]:
    """
    Detect language, script, writing style, output preferences, and intent
    from informal, Gen-Z, Gujlish, Hinglish, or native script input.
    """
    clean_msg = message.strip()
    words = clean_msg.split()

    # 1. Native script detection
    script_counts = {}
    for name, rx in SCRIPTS:
        m = rx.findall(clean_msg)
        if m:
            script_counts[name] = len(m)

    query_language = "English"
    query_script = "Latin"
    language_confidence = 0.85

    if script_counts:
        top_script = max(script_counts.items(), key=lambda x: x[1])[0]
        query_script = top_script
        if top_script == "Gujarati":
            query_language = "Gujarati"
            language_confidence = 0.98
        elif top_script == "Devanagari":
            if SANSKRIT_WORDS.search(clean_msg):
                query_language = "Sanskrit"
            elif MARATHI_WORDS.search(clean_msg):
                query_language = "Marathi"
            else:
                query_language = "Hindi"
            language_confidence = 0.95
        elif top_script == "Bengali":
            query_language = "Bengali"
            language_confidence = 0.95
        elif top_script == "Gurmukhi":
            query_language = "Punjabi"
            language_confidence = 0.95
        elif top_script == "Tamil":
            query_language = "Tamil"
            language_confidence = 0.95
        elif top_script == "Telugu":
            query_language = "Telugu"
            language_confidence = 0.95
        elif top_script == "Kannada":
            query_language = "Kannada"
            language_confidence = 0.95
        elif top_script == "Malayalam":
            query_language = "Malayalam"
            language_confidence = 0.95
        elif top_script == "Odia":
            query_language = "Odia"
            language_confidence = 0.95
        elif top_script == "Arabic":
            query_language = "Urdu"
            language_confidence = 0.95
    else:
        # Roman script: detect Gujlish, Hinglish, Roman Punjabi, Roman Marathi, English, or Gen-Z slang
        gujlish_matches = len(GUJLISH_RE.findall(clean_msg))
        hinglish_matches = len(HINGLISH_RE.findall(clean_msg))
        punjabi_matches = len(PUNJABI_ROMAN_RE.findall(clean_msg))
        marathi_matches = len(MARATHI_ROMAN_RE.findall(clean_msg))

        # Check for Gujarati chat digit '6' usage (e.g., 'su 6', 'kem 6', 'ketla 6', 'thay 6', 'kon 6')
        if re.search(r"(su|shu|kem|km|kya|ketla|ktla|thay|thse|ma|pdf|kon)\s+6\b", clean_msg, re.I):
            gujlish_matches += 3

        scores = {
            "Gujlish": gujlish_matches,
            "Hinglish": hinglish_matches,
            "Roman Punjabi": punjabi_matches,
            "Roman Marathi": marathi_matches,
        }
        best_lang, max_score = max(scores.items(), key=lambda x: x[1])

        if max_score >= 1:
            query_language = best_lang
            language_confidence = min(0.65 + max_score * 0.1, 0.98)
        else:
            query_language = "English"
            language_confidence = 0.90

    # 2. Output Language Resolution
    # Look for explicit requests in user prompt:
    response_language = query_language
    lower_msg = clean_msg.lower()

    if re.search(r"\b(guj(arati)?\s*ma|in\s*gujarati)\b", lower_msg):
        response_language = "Gujarati" if query_script == "Gujarati" else "Gujlish"
    elif re.search(r"\b(hindi\s*m(ein)?|in\s*hindi)\b", lower_msg):
        response_language = "Hindi" if query_script == "Devanagari" else "Hinglish"
    elif re.search(r"\b(punjabi\s*(vich|m|me)|in\s*punjabi)\b", lower_msg):
        response_language = "Punjabi" if query_script == "Gurmukhi" else "Roman Punjabi"
    elif re.search(r"\b(marathi\s*(madhe|m|me)|in\s*marathi)\b", lower_msg):
        response_language = "Marathi" if query_script == "Devanagari" else "Roman Marathi"
    elif re.search(r"\b(in\s*english|eng(lish)?\s*ma|eng(lish)?\s*m)\b", lower_msg):
        response_language = "English"

    # 3. Intent Detection
    requires_original_text = bool(ORIGINAL_TEXT_RE.search(clean_msg))
    requires_explanation = bool(EXPLAIN_RE.search(clean_msg))
    requires_translation = bool(TRANSLATE_RE.search(clean_msg))

    is_math = bool(MATH_RE.search(clean_msg))
    is_imp_questions = bool(IMP_QUESTIONS_RE.search(clean_msg))

    intent = "lookup"
    if requires_original_text and not requires_explanation and len(words) <= 6:
        intent = "original_text"
    elif CITATION_QUERY_RE.search(clean_msg):
        intent = "citation_query"
    elif is_math and (is_imp_questions or re.search(r"\b(give|gave|make|generate|provide)\b", clean_msg, re.I)):
        intent = "math_questions_generation"
    elif is_math and re.search(r"\b(solve|slove|calculate|formula|hisab|how much|what is|find)\b", clean_msg, re.I):
        intent = "math_solve"
    elif is_imp_questions:
        intent = "important_questions"
    elif COUNT_RE.search(clean_msg):
        intent = "count"
    elif SUMMARY_RE.search(clean_msg):
        intent = "summary"
    elif requires_original_text:
        intent = "original_and_explain"
    elif re.search(r"\b(compar|difference|versus|vs|fark|farak)\b", clean_msg, re.I):
        intent = "compare"
    elif re.search(r"\b(list|names? of|name all|badha|sabhi|saare)\b", clean_msg, re.I):
        intent = "list"
    elif GK_RE.search(clean_msg):
        intent = "gk_query"

    # Greeting / Disambiguation
    is_greeting = False
    if re.match(r"^(gm|good\s*morning|gn|good\s*night|hello|hi|hey|kem\s*cho|namaste)\b", clean_msg, re.I):
        is_greeting = True

    return {
        "query_language": query_language,
        "query_script": query_script,
        "response_language": response_language,
        "language_confidence": round(language_confidence, 2),
        "intent": intent,
        "requires_original_text": requires_original_text,
        "requires_explanation": requires_explanation or intent in ("summary", "original_and_explain", "lookup"),
        "requires_translation": requires_translation,
        "is_greeting": is_greeting,
        "target_entity": extract_targeted_entity(clean_msg),
        "short_mode": bool(re.search(r"\b(short\s*m|short\s*ma|in\s*short|brief(ly)?|ek\s*line\s*m)\b", clean_msg, re.I)),
    }


def interpret_informal_question(message: str) -> str:
    m = message.lower().strip()
    if re.search(r"\b(sani|shani|seni|sheni|kashani)\s*pdf\b", m) or re.search(r"\b(sani|shani|seni)\s+(\w+\s+)?6e?\b", m) or re.search(r"^sani\s", m):
        return "What is this PDF document about? (Explain what kind of document this is, its title, recipient/subject, purpose, and key content in natural conversational Gujlish/Gujarati)."
    if re.search(r"\b(sena|shana)\s*(mate|vishe|babat)\b", m):
        return "What is the purpose and subject of this PDF document?"
    if re.search(r"\b(aa\s*pdf\s*ma\s*su|pdf\s*ma\s*su|is\s*pdf\s*m\s*kya|kya\s*likha\s*h|what\s*is\s*this\s*pdf|aa\s*su\s*6|aa\s*shu\s*6)\b", m):
        return "Summarize and explain the main contents and overview of this document."
    if re.search(r"\b(koni\s*pdf|kono\s*letter|kiski\s*pdf|kiska\s*letter)\b", m):
        return "Whose document/letter is this? (Identify the recipient, candidate, organization, or sender)."
    if re.search(r"\b(ketla\s*all-?ra?under|how\s*many\s*all-?rounders?)\b", m):
        return "How many all-rounders are in this squad? (Count all players listed as All-rounder)."
    if re.search(r"\binternship\b.*?\b(ketla|duration|time|period|kitne)\b", m) or re.search(r"\b(ketla|kitne|duration)\b.*?\binternship\b", m):
        return "What is the duration and period of the internship specified in this document?"
    return ""


def expand_query_multilingual(user_msg: str, intent_info: Dict[str, Any]) -> List[str]:
    """
    Produce expanded queries to ensure strong retrieval against both English
    and Indian language documents regardless of how the user typed.
    """
    queries = [user_msg]
    cleaned = user_msg

    # Replace Gujlish chat numbers e.g. '6' -> 'chhe'
    cleaned = re.sub(r"(?<=\s)6(?=\s|$)", "chhe", cleaned)
    cleaned = re.sub(r"\b6e\b", "chhe", cleaned, flags=re.I)
    cleaned = re.sub(r"\b6a\b", "chhe", cleaned, flags=re.I)
    cleaned = re.sub(r"\bsmjav\b", "samjhao explain", cleaned, flags=re.I)
    cleaned = re.sub(r"\bapo\b", "give", cleaned, flags=re.I)
    cleaned = re.sub(r"\bplz\b|\bpls\b", "please", cleaned, flags=re.I)
    cleaned = re.sub(r"\bketla\b|\bktla\b", "how many count", cleaned, flags=re.I)
    cleaned = re.sub(r"\ball-raunder\b", "all-rounder allrounder", cleaned, flags=re.I)

    if cleaned != user_msg:
        queries.append(cleaned)

    # Question interpretation expansion
    interp = interpret_informal_question(user_msg)
    if interp:
        queries.append(interp)

    # English semantic translations for typical informal questions
    if intent_info["intent"] == "summary" or re.search(r"\b(sani|shani|seni|sheni|su\s*6|kya\s*h)\b", user_msg, re.I):
        queries.append("what is this PDF about title subject overview purpose summary")
        queries.append("official report letter document overview candidate organization team")
    elif intent_info["intent"] == "count":
        # Extract count subject e.g. all-rounder, players, items
        m = re.search(r"(all-?rounder|all-?raunder|player|keeper|batsman|bowler|intern|member|candidate)", user_msg, re.I)
        target = m.group(1) if m else ""
        queries.append(f"count how many {target} total roster list")
    elif "internship" in user_msg.lower():
        queries.append("internship duration period time months dates offer letter")
    elif "offer letter" in user_msg.lower():
        queries.append("offer letter role candidate terms stipend joining")
    elif intent_info["requires_original_text"]:
        queries.append("official letter offer agreement document text")
    elif intent_info["intent"] == "important_questions":
        queries.append("important questions key concepts summary terms conditions requirements")
    elif intent_info["intent"] in ("math_questions_generation", "math_solve"):
        queries.append("dates duration numbers stipend calculate time period amounts")

    return list(dict.fromkeys(queries))


# --------------------------------------------------------------------------- #
# Text Processing & Chunking
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> List[str]:
    return [t.lower() for t in re.findall(r"\w+", text) if len(t) > 1]


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Split into paragraphs or sentences
    paras = re.split(r"\n\s*\n", text)
    chunks = []
    curr = ""

    for p in paras:
        p = p.strip()
        if not p:
            continue
        if len(curr) + len(p) + 2 <= chunk_size:
            curr = f"{curr}\n\n{p}".strip()
        else:
            if curr:
                chunks.append(curr)
                # Keep overlap from tail of curr
                curr = curr[-overlap:] if len(curr) > overlap else ""
            if len(p) <= chunk_size:
                curr = f"{curr}\n\n{p}".strip()
            else:
                # Break long paragraph by sentences or words
                sentences = re.split(r"(?<=[.!?।])\s+", p)
                for s in sentences:
                    if len(curr) + len(s) + 1 <= chunk_size:
                        curr = f"{curr} {s}".strip()
                    else:
                        if curr:
                            chunks.append(curr)
                            curr = curr[-overlap:] if len(curr) > overlap else ""
                        curr = f"{curr} {s}".strip()

    if curr:
        chunks.append(curr)
    return chunks


# --------------------------------------------------------------------------- #
# OCR Support & Text Quality Verification
# --------------------------------------------------------------------------- #
def is_corrupted_text(text: str) -> bool:
    """
    Detect corrupted, unreadable, or scrambled font encoding text
    (e.g., non-Unicode legacy fonts like Shree-Lipi or broken OCR output where characters
    are replaced with random braces, punctuation, and non-words).
    """
    if not text or len(text.strip()) < 30:
        return False
    words = text.split()
    if len(words) < 5:
        return False
    corrupt_tokens = [
        w for w in words
        if re.search(r"[\{\}\[\]\*\+\?\$\&]{1,}", w)
        or re.search(r"[a-zA-Z0-9]+[\.\,\?][a-zA-Z0-9]+", w)
        or re.search(r"\b[qQ]ruq\b", w)
    ]
    ratio = len(corrupt_tokens) / max(len(words), 1)
    return ratio > 0.18


def ocr_status() -> Dict[str, Any]:
    if not OCR_ENABLED:
        return {"available": False, "reason": "OCR disabled by configuration."}
    if HAS_RAPID_OCR and RAPID_OCR_ENGINE:
        return {"available": True, "engine": "RapidOCR (ONNX)", "version": "1.4.x"}
    if HAS_OCR_MODULE:
        try:
            ver = pytesseract.get_tesseract_version()
            return {"available": True, "engine": "Tesseract", "version": str(ver)}
        except Exception as e:
            return {"available": False, "reason": f"Tesseract executable not found: {str(e)}"}
    return {"available": False, "reason": "No OCR engine available."}


def ocr_page(page: Any) -> str:
    if not OCR_ENABLED:
        return ""
    # 1. Try RapidOCR first (fast, built-in ONNX runtime)
    if HAS_RAPID_OCR and RAPID_OCR_ENGINE:
        try:
            pix = page.get_pixmap(dpi=200)
            png_bytes = pix.tobytes("png")
            result, _ = RAPID_OCR_ENGINE(png_bytes)
            if result:
                lines = [r[1] for r in result if r and len(r) > 1 and r[1]]
                txt = "\n".join(lines).strip()
                if txt:
                    return txt
        except Exception as e:
            log.warning("RapidOCR failed on page: %s", e)

    # 2. Try pytesseract as fallback
    if HAS_OCR_MODULE:
        try:
            pix = page.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            return pytesseract.image_to_string(img, timeout=20).strip()
        except Exception as e:
            log.warning("Tesseract OCR failed on page: %s", e)

    return ""


# --------------------------------------------------------------------------- #
# PDF Ingestion & Indexing Worker
# --------------------------------------------------------------------------- #
def extract_pdf_pages(doc_id: str, pdf_path: Path) -> Tuple[Optional[Dict[int, str]], int]:
    if fitz is None:
        raise RuntimeError("PyMuPDF is not installed.")
    pages: Dict[int, str] = {}
    ocr_count = 0
    ocr_info = ocr_status()

    with fitz.open(str(pdf_path)) as doc:
        total = doc.page_count
        update_doc(
            doc_id,
            status="processing",
            pages=0,
            progress=5,
            message=f"Processing page 0/{total}...",
        )
        for i, page in enumerate(doc):
            if not get_doc(doc_id):
                return None, 0
            prog = 5 + int(35 * (i + 1) / max(total, 1))
            update_doc(
                doc_id,
                status="processing",
                pages=i + 1,
                progress=prog,
                message=f"Processing page {i + 1}/{total}...",
            )
            
            raw_text = page.get_text("text") or ""
            # Clean whitespace
            cleaned = re.sub(r"[ \t]+", " ", raw_text).strip()
            if not cleaned and ocr_info["available"]:
                ocr_txt = ocr_page(page)
                if ocr_txt:
                    cleaned = ocr_txt.strip()
                    ocr_count += 1

            pages[i + 1] = cleaned

    return pages, ocr_count


def process_pdf_upload(doc_id: str, pdf_path: Path) -> Dict[str, Any]:
    """Extract and persist a newly uploaded PDF without waiting on remote embeddings."""
    try:
        update_doc(doc_id, status="processing", progress=1, pages=0, message="Extracting PDF text...")
        pages, ocr_count = extract_pdf_pages(doc_id, pdf_path)
        if pages is None:
            raise RuntimeError("Document was removed while it was being processed.")

        total_chars = sum(len(text) for text in pages.values())
        if total_chars < MIN_TOTAL_CHARS:
            raise ValueError("No readable text found in the PDF.")

        chunk_records = []
        chunk_index = 0
        for page_number, page_text in pages.items():
            for text_chunk in chunk_text(page_text, CHUNK_SIZE, CHUNK_OVERLAP):
                chunk_records.append((doc_id, chunk_index, page_number, text_chunk))
                chunk_index += 1
        if not chunk_records:
            raise ValueError("No searchable text chunks were extracted from the PDF.")

        (TEXT_DIR / f"{doc_id}.txt").write_text(
            "\n\n".join(f"=== Page {page_number} ===\n{text}" for page_number, text in pages.items()),
            encoding="utf-8",
        )
        (TEXT_DIR / f"{doc_id}.json").write_text(
            json.dumps({"pages": {str(page_number): text for page_number, text in pages.items()}}, ensure_ascii=False),
            encoding="utf-8",
        )

        with db() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            conn.executemany(
                "INSERT INTO chunks (doc_id, idx, page, text) VALUES (?, ?, ?, ?)",
                chunk_records,
            )
        invalidate_cache(doc_id)
        update_doc(
            doc_id,
            pages=len(pages),
            chars=total_chars,
            chunks=len(chunk_records),
            ocr_pages=ocr_count,
            embedded=0,
            status="ready",
            progress=100,
            message="Ready (keyword search)",
        )
        return get_doc(doc_id) or {}
    except Exception as exc:
        print(f"Synchronous PDF processing failed for {doc_id}:\n{traceback.format_exc()}", file=sys.stdout, flush=True)
        update_doc(doc_id, status="failed", progress=100, message=f"PDF processing failed: {str(exc)[:180]}")
        raise
    finally:
        pdf_path.unlink(missing_ok=True)


def index_document(doc_id: str, embed_only: bool = False) -> None:
    doc = get_doc(doc_id)
    if not doc:
        return
    pdf_path = UPLOAD_DIR / doc["stored_name"]
    json_path = TEXT_DIR / f"{doc_id}.json"
    txt_path = TEXT_DIR / f"{doc_id}.txt"

    try:
        if not (embed_only and json_path.exists()):
            update_doc(doc_id, status="processing", progress=5, message="Extracting text from PDF...")
            try:
                pages, ocr_count = extract_pdf_pages(doc_id, pdf_path)
            finally:
                pdf_path.unlink(missing_ok=True)
            if pages is None:
                return

            total_chars = sum(len(t) for t in pages.values())
            if total_chars < MIN_TOTAL_CHARS:
                msg = (
                    "No readable text found in PDF. It may be blank, scanned without OCR, or password protected."
                    if not ocr_status()["available"]
                    else "No text readable even after OCR. Image quality may be too low."
                )
                update_doc(doc_id, status="failed", progress=100, message=msg, pages=len(pages))
                return

            # Save full extracted text
            txt_path.write_text(
                "\n\n".join(f"=== Page {p} ===\n{t}" for p, t in pages.items()),
                encoding="utf-8",
            )
            json_path.write_text(
                json.dumps({"pages": {str(p): t for p, t in pages.items()}}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            # Build Chunks
            chunk_records = []
            c_idx = 0
            for p_num, p_text in pages.items():
                p_chunks = chunk_text(p_text, CHUNK_SIZE, CHUNK_OVERLAP)
                for ch in p_chunks:
                    chunk_records.append((doc_id, c_idx, p_num, ch))
                    c_idx += 1

            with db() as c:
                c.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
                c.executemany("INSERT INTO chunks (doc_id, idx, page, text) VALUES (?, ?, ?, ?)", chunk_records)

            invalidate_cache(doc_id)
            update_doc(
                doc_id,
                pages=len(pages),
                chars=total_chars,
                chunks=len(chunk_records),
                ocr_pages=ocr_count,
                status="embedding",
                progress=40,
                message="Generating multilingual embeddings with bge-m3...",
            )

        # Generate vectors
        with db() as c:
            rows = c.execute("SELECT text FROM chunks WHERE doc_id=? ORDER BY idx", (doc_id,)).fetchall()
        texts = [r[0] for r in rows]

        if not texts:
            update_doc(doc_id, status="ready", progress=100, message="Ready (empty)")
            return

        vecs = []
        try:
            for i in range(0, len(texts), EMBED_BATCH):
                if not get_doc(doc_id):
                    return
                batch_vecs = embed_texts(texts[i : i + EMBED_BATCH])
                vecs.append(batch_vecs)
                prog = 40 + int(58 * min(i + EMBED_BATCH, len(texts)) / len(texts))
                update_doc(doc_id, progress=prog)
        except OllamaError as e:
            update_doc(
                doc_id,
                status="failed",
                progress=100,
                embedded=0,
                message=f"Text extracted, but embeddings failed: {e.message}. Keyword search will still function.",
            )
            return

        all_vecs = np.vstack(vecs)
        vec_path = VECTOR_DIR / f"{doc_id}.npy"
        np.save(str(vec_path), all_vecs)
        invalidate_cache(doc_id)

        update_doc(doc_id, status="ready", progress=100, embedded=1, message="Ready")
        log.info("Document %s indexed successfully: %d chunks, %d pages.", doc_id, len(texts), doc["pages"])
    except Exception as e:
        print(f"Indexing error for {doc_id}:\n{traceback.format_exc()}", file=sys.stdout, flush=True)
        update_doc(doc_id, status="failed", progress=100, message=f"Indexing error: {str(e)[:180]}")


def indexer_worker():
    while True:
        job = None
        doc_id = None
        try:
            job = JOBS.get()
            if job is None:
                break
            doc_id = job.get("doc_id")
            update_doc(
                doc_id,
                status="processing",
                progress=1,
                message="Processing started...",
            )
            index_document(**job)
        except Exception as e:
            print(
                f"Indexer worker failed for {doc_id or 'unknown document'}:\n{traceback.format_exc()}",
                file=sys.stdout,
                flush=True,
            )
            if doc_id:
                try:
                    update_doc(
                        doc_id,
                        status="failed",
                        progress=100,
                        message=f"Processing error: {str(e)[:180]}",
                    )
                except Exception:
                    print(
                        f"Could not update failed status for {doc_id}:\n{traceback.format_exc()}",
                        file=sys.stdout,
                        flush=True,
                    )
        finally:
            if job is not None:
                try:
                    if doc_id:
                        document = get_doc(doc_id)
                        if document:
                            (UPLOAD_DIR / document["stored_name"]).unlink(missing_ok=True)
                except Exception:
                    print(
                        f"Could not clean uploaded PDF for {doc_id or 'unknown document'}:\n{traceback.format_exc()}",
                        file=sys.stdout,
                        flush=True,
                    )
                finally:
                    JOBS.task_done()


def enqueue_index_job(doc_id: str, embed_only: bool = False) -> None:
    update_doc(doc_id, status="processing", progress=1, message="Processing started...")
    JOBS.put({"doc_id": doc_id, "embed_only": embed_only})


# --------------------------------------------------------------------------- #
# Hybrid Search Engine (Dense BGE-M3 + Sparse BM25-style IDF)
# --------------------------------------------------------------------------- #
DOC_CACHE: Dict[str, Dict[str, Any]] = {}
CACHE_LOCK = threading.Lock()


def invalidate_cache(doc_id: str):
    with CACHE_LOCK:
        DOC_CACHE.pop(doc_id, None)


def load_doc_index(doc_id: str) -> Dict[str, Any]:
    with CACHE_LOCK:
        if doc_id in DOC_CACHE:
            return DOC_CACHE[doc_id]

    with db() as c:
        rows = c.execute("SELECT id, idx, page, text FROM chunks WHERE doc_id=? ORDER BY idx", (doc_id,)).fetchall()
    chunks = [{"id": r["id"], "idx": r["idx"], "page": r["page"], "text": r["text"]} for r in rows]

    vecs = None
    vp = VECTOR_DIR / f"{doc_id}.npy"
    if vp.exists():
        try:
            v = np.load(str(vp))
            if v.ndim == 2 and v.shape[0] == len(chunks):
                vecs = v
        except Exception:
            log.warning("Could not load vector store for %s", doc_id)

    # Inverted token frequency
    token_sets = [set(tokenize(x["text"])) for x in chunks]
    df = Counter()
    for s in token_sets:
        df.update(s)

    entry = {"chunks": chunks, "tokens": token_sets, "df": df, "vecs": vecs}
    with CACHE_LOCK:
        DOC_CACHE[doc_id] = entry
    return entry


def compute_keyword_scores(q_tokens: List[str], entry: Dict[str, Any]) -> np.ndarray:
    n = len(entry["chunks"])
    if not q_tokens or n == 0:
        return np.zeros(n, dtype=np.float32)
    idf = {t: math.log(1.0 + n / (1.0 + entry["df"].get(t, 0))) for t in q_tokens}
    denom = sum(idf.values()) or 1.0
    scores = np.zeros(n, dtype=np.float32)
    for i, s in enumerate(entry["tokens"]):
        scores[i] = sum(idf[t] for t in q_tokens if t in s) / denom
    return scores


def hybrid_search(
    docs: List[Dict[str, Any]],
    queries: List[str],
    top_k: int = TOP_K,
    target_entity: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    warnings: List[str] = []
    doc_indexes = {d["id"]: load_doc_index(d["id"]) for d in docs}
    q_vecs = None
    if any(entry["vecs"] is not None for entry in doc_indexes.values()):
        try:
            q_vecs = embed_texts(queries)
        except OllamaError as e:
            warnings.append(f"Semantic search degraded: {e.message}")

    all_q_tokens = sorted({t for q in queries for t in tokenize(q)})
    candidates = []

    for d in docs:
        entry = doc_indexes[d["id"]]
        chunks = entry["chunks"]
        if not chunks:
            continue

        kw = compute_keyword_scores(all_q_tokens, entry)
        vecs = entry["vecs"]

        if q_vecs is not None and vecs is not None and vecs.shape[1] == q_vecs.shape[1]:
            # Cosine similarity (both are L2-normalized)
            sim = (vecs @ q_vecs.T).max(axis=1)
            score = 0.72 * sim + 0.28 * kw
        else:
            score = kw

        for i, ch in enumerate(chunks):
            s = float(score[i])
            if target_entity and re.search(r"\b" + re.escape(target_entity) + r"\b", ch["text"], re.I):
                s += 2.0  # High boost for targeted entity / person match
            if s > 0.05:
                candidates.append({
                    "doc": d,
                    "chunk": ch,
                    "score": s,
                })

    candidates.sort(key=lambda x: -x["score"])
    return candidates[:top_k], warnings


# --------------------------------------------------------------------------- #
# Grounded RAG Generation & Original Text Engine
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """You are Universal Multilingual PDF Chat AI, an expert, precision-grounded RAG and document intelligence assistant.

CORE RULES:
1. Grounding: When answering from the uploaded document, rely strictly on the attached document excerpts labeled [S1], [S2], ... Never invent facts, numbers, dates, names, or citations.
2. Citation: After each factual sentence taken from an excerpt, cite its source tag like [S1] or [S2]. The application will format the real PDF filename and page number automatically.
3. Language & Dialect Fidelity:
   - Understand Gen-Z slang, WhatsApp short-forms (gm, gn, plz, rn, etc.), Gujarati, Gujlish (Romanized Gujarati like "sani pdf 6e aa", "aa pdf ma su 6"), Hindi, Hinglish, English, and other Indian languages.
   - Reply in the language requested by the user or detected from their message.
   - When responding in Gujlish (Romanized Gujarati): Write natural, clean Gujarati words using English letters (Latin script). For example: "Aa PDF [Document Title/Topic] vishe chhe, jema [key details] aapi chhe [S1]." NEVER output corrupted or broken script characters (such as mixing Devanagari and Latin awkwardly like "વિંદૂમાં"), and NEVER claim that the document has no details when the document title and contents are clearly present in the excerpts.
   - When responding in Hinglish (Romanized Hindi): Write natural Hindi words using English letters. For example: "Yeh PDF [Document Title/Topic] ke baare mein hai [S1]."
4. Explaining Document Type & Purpose:
   - When asked what the PDF is ("sani pdf 6e aa", "aa pdf ma su 6", "is pdf m kya h"): Read the document title, organization/team, and purpose from the excerpts (especially Page 1), and state clearly and directly what the document is.
5. Original Document Verbatim Requirement:
   - When the user asks for the original letter, exact lines, or original text, do not invent or paraphrase. Present the verbatim text cleanly.
6. Counting Questions:
   - If asked for counts (e.g. "ketla all-rounder ch?"), count accurately from the excerpts, list the items found, and give the exact verified count.
7. Uncertainty & Honesty:
   - Only state that information is missing if the requested specific fact is truly absent from the document excerpts.
8. General Knowledge (GK) & Concept Explanations:
   - When asked general knowledge questions (such as "what is PM", definitions, terms, acronyms, science, or general topics): Provide a comprehensive, high-quality, and clearly structured answer. If the question was asked while viewing a document that doesn't mention the term, clearly answer using general knowledge and clarify that it wasn't in the uploaded document.
9. Important Questions & Study Guides:
   - When asked to provide important questions from the document ("gave a imp question of this pdf", etc.): Generate an organized set of essential, analytical, and quiz-style questions with concise, accurate answers and source citations [S1].
10. Mathematical Questions & Problem Solving:
   - When asked to generate or solve mathematical/quantitative questions: Provide complete step-by-step mathematical reasoning (Given, Formula/Method, Step-by-Step Calculation, Final Answer with units)."""


def count_all_rounders_or_entities(text: str, query: str) -> Optional[str]:
    """
    Dedicated rule-based extractor for squad rosters / lists to avoid LLM miscounting.
    """
    if re.search(r"all-?rounder|all-?raunder", query, re.I):
        # Scan for players having role All-rounder
        lines = text.split("\n")
        players = []
        for i, line in enumerate(lines):
            if re.search(r"all-?rounder", line, re.I):
                # Search previous lines for player name
                name = ""
                for k in range(max(0, i - 4), i):
                    cand = lines[k].strip()
                    if cand and not re.match(r"^(\d+|₹|Keeper|Wicket|Right|Left|Base|Sold)", cand):
                        name = cand
                if name:
                    players.append(name)
        if players:
            unique_players = list(dict.fromkeys(players))
            return f"Verified Count from Document: There are {len(unique_players)} All-rounders in this squad ({', '.join(unique_players)})."
    return None


def prepare_chat_context(
    message: str,
    session_id: str,
    selected_doc_ids: List[str],
) -> Dict[str, Any]:
    # 1. Detect language and intent
    intent_info = detect_language_and_intent(message)
    expanded_queries = expand_query_multilingual(message, intent_info)

    # 2. Get active documents
    with db() as c:
        if selected_doc_ids:
            placeholders = ",".join("?" * len(selected_doc_ids))
            docs = [dict(r) for r in c.execute(f"SELECT * FROM documents WHERE id IN ({placeholders})", selected_doc_ids).fetchall()]
        else:
            docs = [dict(r) for r in c.execute(
                "SELECT * FROM documents WHERE status IN ('ready', 'partial', 'queued', 'processing', 'extracting', 'embedding')"
            ).fetchall()]

        chunk_counts: Dict[str, int] = {}
        if docs:
            placeholders = ",".join("?" * len(docs))
            chunk_rows = c.execute(
                f"SELECT doc_id, COUNT(*) AS chunk_count FROM chunks WHERE doc_id IN ({placeholders}) GROUP BY doc_id",
                [d["id"] for d in docs],
            ).fetchall()
            chunk_counts = {row["doc_id"]: row["chunk_count"] for row in chunk_rows}

    active_statuses = {"queued", "processing", "extracting", "embedding"}
    active_docs = [d for d in docs if d["status"] in active_statuses]
    if active_docs:
        return {
            "is_direct": True,
            "answer": "Document is still processing, please wait...",
            "sources": [],
            "detected_language": intent_info["query_language"],
            "response_language": intent_info["response_language"],
            "intent": "document_processing",
            "warnings": [],
        }

    failed_docs = [d for d in docs if d["status"] == "failed" and chunk_counts.get(d["id"], 0) == 0]
    if failed_docs:
        return {
            "is_direct": True,
            "answer": f"Document processing failed: {failed_docs[0]['message']}",
            "sources": [],
            "detected_language": intent_info["query_language"],
            "response_language": intent_info["response_language"],
            "intent": "document_processing_failed",
            "warnings": [],
        }

    empty_docs = [d for d in docs if chunk_counts.get(d["id"], 0) == 0]
    if empty_docs:
        return {
            "is_direct": True,
            "answer": "Document is still processing, please wait...",
            "sources": [],
            "detected_language": intent_info["query_language"],
            "response_language": intent_info["response_language"],
            "intent": "document_processing",
            "warnings": [],
        }

    if not docs:
        return {
            "is_direct": True,
            "answer": "No document is ready yet — please upload a PDF first.",
            "sources": [],
            "detected_language": intent_info["query_language"],
            "response_language": intent_info["response_language"],
            "intent": intent_info["intent"],
            "warnings": ["No documents uploaded yet."],
        }

    # 3. Check for corrupted / unreadable documents and targeted entity
    corrupted_docs = []
    clean_docs = []
    for d in docs:
        txt_path = TEXT_DIR / f"{d['id']}.txt"
        if txt_path.exists():
            try:
                full_t = txt_path.read_text(encoding="utf-8")
                if is_corrupted_text(full_t):
                    corrupted_docs.append(d)
                else:
                    clean_docs.append(d)
            except Exception:
                pass

    target_ent = intent_info.get("target_entity")

    # If all active documents have corrupted / unreadable text, report limitation honestly
    if corrupted_docs and not clean_docs:
        corrupt_msg = get_corrupted_document_message(intent_info["response_language"], target_ent)
        return {
            "is_direct": True,
            "answer": corrupt_msg,
            "sources": [{"filename": d["filename"], "page": 1, "doc_id": d["id"]} for d in corrupted_docs],
            "detected_language": intent_info["query_language"],
            "response_language": intent_info["response_language"],
            "intent": "corrupted_text_notice",
            "warnings": ["Active document text is unreadable or corrupted non-Unicode font."],
        }

    # If user is asking specifically about a targeted entity/person/topic (e.g. 'Hardik Solanki kon chhe?', 'mane Dandi vise ni mahiti joi e chhe')
    if target_ent:
        target_found_in_docs = False
        for d in docs:
            txt_path = TEXT_DIR / f"{d['id']}.txt"
            if txt_path.exists():
                try:
                    full_txt = txt_path.read_text(encoding="utf-8")
                    if re.search(r"\b" + re.escape(target_ent) + r"\b", full_txt, re.I):
                        target_found_in_docs = True
                        break
                except Exception:
                    pass

        if not target_found_in_docs:
            if corrupted_docs:
                not_found_msg = get_corrupted_document_message(intent_info["response_language"], target_ent)
            else:
                not_found_msg = get_target_not_found_message(target_ent, intent_info["response_language"])
            return {
                "is_direct": True,
                "answer": not_found_msg,
                "sources": [],
                "detected_language": intent_info["query_language"],
                "response_language": intent_info["response_language"],
                "intent": "target_not_found",
                "warnings": [],
            }

    # 4. Retrieve chunks
    top_k = TOP_K_LIST if intent_info["intent"] in ("count", "list") else (SUMMARY_CHUNKS if intent_info["intent"] == "summary" else TOP_K)
    retrieved, warnings = hybrid_search(docs, expanded_queries, top_k=top_k, target_entity=target_ent)

    # For summary and document-overview queries ("sani pdf 6e aa", "su 6 aa pdf ma", etc.),
    # ALWAYS ensure Page 1 (chunk 0) of every active document is present at the top of retrieved excerpts,
    # because Page 1 contains the title, subject, and core purpose!
    interp = interpret_informal_question(message)
    if intent_info["intent"] == "summary" or interp:
        existing_doc_pages = {(r["doc"]["id"], r["chunk"]["page"]) for r in retrieved}
        for d in docs:
            if (d["id"], 1) not in existing_doc_pages:
                d_idx = load_doc_index(d["id"])
                if d_idx["chunks"]:
                    first_chunk = d_idx["chunks"][0]
                    retrieved.insert(0, {"doc": d, "chunk": first_chunk, "score": 1.0})
                    existing_doc_pages.add((d["id"], 1))

    # 5. Handle "Original Letter" or "Exact Line" requests
    if intent_info["requires_original_text"]:
        primary_doc = retrieved[0]["doc"] if retrieved else docs[0]
        txt_path = TEXT_DIR / f"{primary_doc['id']}.txt"
        verbatim_text = ""
        if txt_path.exists():
            try:
                full_raw = txt_path.read_text(encoding="utf-8")
                verbatim_text = full_raw[:4000]
            except Exception:
                pass
        if not verbatim_text and retrieved:
            verbatim_text = "\n\n".join(r["chunk"]["text"] for r in retrieved[:3])

        sources = [{"filename": primary_doc["filename"], "page": 1, "doc_id": primary_doc["id"]}]

        if intent_info["intent"] == "original_text":
            answer = f"### Original Document Text ({primary_doc['filename']})\n\n```text\n{verbatim_text}\n```"
            return {
                "is_direct": True,
                "answer": answer,
                "sources": sources,
                "detected_language": intent_info["query_language"],
                "response_language": intent_info["response_language"],
                "intent": "original_text",
                "warnings": warnings,
            }

        explanation_prompt = (
            f"Explain the following document in natural, simple {intent_info['response_language']}. "
            f"Do not translate names, dates, or emails. Keep it informative and well-structured.\n\n"
            f"DOCUMENT:\n{verbatim_text}"
        )
        return {
            "is_direct": False,
            "messages_payload": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": explanation_prompt},
            ],
            "sources": sources,
            "detected_language": intent_info["query_language"],
            "response_language": intent_info["response_language"],
            "intent": intent_info["intent"],
            "warnings": warnings,
            "section_header": ("Gujarati ma samjuti" if "guj" in intent_info["response_language"].lower() else "Explanation"),
            "verbatim_append": f"\n\n### Original English Letter ({primary_doc['filename']})\n\n```text\n{verbatim_text}\n```",
        }

    # 6. Citation Query (e.g. "aa answer kya thi avyo?")
    if intent_info["intent"] == "citation_query":
        with db() as c:
            last_assistant_msg = c.execute(
                "SELECT content, sources FROM messages WHERE session_id=? AND role='assistant' ORDER BY id DESC LIMIT 1",
                (session_id,),
            ).fetchone()
        if last_assistant_msg and last_assistant_msg["sources"]:
            srcs = json.loads(last_assistant_msg["sources"])
            src_str = ", ".join(f"{s['filename']} (Page {s['page']})" for s in srcs)
            resp_lang = intent_info["response_language"]
            if "guj" in resp_lang.lower():
                ans = f"આ જવાબ **{src_str}** માંથી લેવામાં આવ્યો છે."
            elif "hin" in resp_lang.lower():
                ans = f"यह उत्तर **{src_str}** से लिया गया है।"
            else:
                ans = f"This answer was retrieved directly from: **{src_str}**."
            return {
                "is_direct": True,
                "answer": ans,
                "sources": srcs,
                "detected_language": intent_info["query_language"],
                "response_language": intent_info["response_language"],
                "intent": "citation_query",
                "warnings": warnings,
            }

    # 7. General Knowledge Query (e.g. "what is pm", "what ispm it measn such a gk question")
    if intent_info["intent"] == "gk_query":
        m_term = GK_RE.search(message)
        term = m_term.group(2).strip() if m_term else message
        primary_names = ", ".join(d["filename"] for d in docs[:3])

        doc_matches = []
        doc_excerpts = []
        for d in docs:
            txt_path = TEXT_DIR / f"{d['id']}.txt"
            if txt_path.exists():
                try:
                    txt = txt_path.read_text(encoding="utf-8")
                    if re.search(r"\b" + re.escape(term) + r"\b", txt, re.I):
                        doc_matches.append(d["filename"])
                        doc_excerpts.append(f"[Document: {d['filename']}]\n{txt[:3500]}")
                except Exception:
                    pass

        if not doc_excerpts and retrieved:
            doc_excerpts = [
                f"[Document: {item['doc']['filename']}, Page {item['chunk']['page']}]\n{item['chunk']['text']}"
                for item in retrieved[:3]
            ]
        excerpt_context = "\n\n".join(doc_excerpts)

        doc_note = (
            f"The term '{term}' is also referenced in: {', '.join(doc_matches)}."
            if doc_matches
            else f"Note that the term '{term}' is not mentioned in your uploaded document ({primary_names})."
        )

        gk_prompt = (
            f"USER QUESTION: {message}\n"
            f"DOCUMENT CONTEXT: {doc_note}\n\n"
            f"DOCUMENT EXCERPTS:\n{excerpt_context or 'No matching document excerpts were retrieved.'}\n\n"
            f"TASK: Answer using relevant document excerpts when they address the question, and use general knowledge only for additional explanation. "
            f"Provide a comprehensive, accurate, and clearly structured answer in {intent_info['response_language']}.\n\n"
            f"FORMAT IN MARKDOWN:\n"
            f"Explain all common meanings, full forms, or concepts of the term (for example, if asked about 'PM': Prime Minister, Project Manager / Product Manager, Post Meridiem (time), Private Message, Particulate Matter, etc.) in natural {intent_info['response_language']}.\n\n"
            f"Conclude with this note:\n"
            f"*(📌 Note: {doc_note})*"
        )
        return {
            "is_direct": False,
            "messages_payload": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": gk_prompt},
            ],
            "sources": [],
            "detected_language": intent_info["query_language"],
            "response_language": intent_info["response_language"],
            "intent": "gk_query",
            "warnings": warnings,
        }

    # 8. Important Questions Generation (e.g. "gave a imp question of this pdf")
    if intent_info["intent"] == "important_questions":
        primary_doc = docs[0]
        txt_path = TEXT_DIR / f"{primary_doc['id']}.txt"
        doc_content = ""
        if txt_path.exists():
            try:
                doc_content = txt_path.read_text(encoding="utf-8")[:5000]
            except Exception:
                pass
        if not doc_content and retrieved:
            doc_content = "\n\n".join(r["chunk"]["text"] for r in retrieved[:6])
        if not doc_content:
            doc_content = f"Document: {primary_doc['filename']}"

        sources = [{"filename": primary_doc["filename"], "page": 1, "doc_id": primary_doc["id"]}]

        imp_prompt = (
            f"USER REQUEST: {message}\n"
            f"DOCUMENT: {primary_doc['filename']}\n\n"
            f"DOCUMENT TEXT:\n{doc_content}\n\n"
            f"TASK: Generate a well-structured set of Important Questions (with concise, accurate answers) based directly on the uploaded document.\n\n"
            f"FORMAT YOUR RESPONSE CLEARLY IN MARKDOWN:\n"
            f"### 🎯 Important Questions from {primary_doc['filename']}\n\n"
            f"#### 📌 1. Essential & Core Questions (Key Information)\n"
            f"1. **Question**: [Core question about subject, parties, key dates, or main purpose]\n"
            f"   - **Answer**: [Clear answer based on document] [S1]\n"
            f"2. **Question**: [Question about role, organization, key specifications]\n"
            f"   - **Answer**: [Clear answer] [S1]\n\n"
            f"#### 🔍 2. Detailed & Analytical Questions (Terms, Rules & Scope)\n"
            f"1. **Question**: [Question about requirements, terms, responsibilities, or workflow]\n"
            f"   - **Answer**: [Clear answer] [S1]\n"
            f"2. **Question**: [Question about rights, obligations, or consequences]\n"
            f"   - **Answer**: [Clear answer] [S1]\n\n"
            f"#### ⚡ 3. Quick Quiz / Verification Questions\n"
            f"1. **Question**: [Specific factual check - e.g. dates, duration, locations]\n"
            f"   - **Answer**: [Concise 1-line answer] [S1]\n\n"
            f"OUTPUT INSTRUCTION: Write questions and answers in natural {intent_info['response_language']}. Rely strictly on the document text."
        )
        return {
            "is_direct": False,
            "messages_payload": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": imp_prompt},
            ],
            "sources": sources,
            "detected_language": intent_info["query_language"],
            "response_language": intent_info["response_language"],
            "intent": "important_questions",
            "warnings": warnings,
        }

    # 9. Mathematical Questions Generation (e.g. "matimachical queaction to slove it from this pdf")
    if intent_info["intent"] == "math_questions_generation":
        primary_doc = docs[0]
        txt_path = TEXT_DIR / f"{primary_doc['id']}.txt"
        doc_content = ""
        if txt_path.exists():
            try:
                doc_content = txt_path.read_text(encoding="utf-8")[:5000]
            except Exception:
                pass
        if not doc_content and retrieved:
            doc_content = "\n\n".join(r["chunk"]["text"] for r in retrieved[:6])

        sources = [{"filename": primary_doc["filename"], "page": 1, "doc_id": primary_doc["id"]}]

        math_gen_prompt = (
            f"USER REQUEST: {message}\n"
            f"DOCUMENT: {primary_doc['filename']}\n\n"
            f"DOCUMENT TEXT:\n{doc_content}\n\n"
            f"TASK: Using the dates, numbers, time periods, financial terms, or statistics found in this document, formulate 3 to 4 realistic Mathematical / Quantitative practice questions and provide step-by-step solutions for each.\n\n"
            f"FORMAT IN MARKDOWN:\n"
            f"### 🧮 Mathematical Questions & Step-by-Step Solutions ({primary_doc['filename']})\n\n"
            f"#### 🔢 Question 1: [Descriptive Title]\n"
            f"- **Problem Statement**: [Formulate the math/numerical question based on document facts]\n"
            f"- **Given Data**: [Extract values from document with citations like [S1]]\n"
            f"- **Formula / Concept**: [Formula or calculation method]\n"
            f"- **Step-by-Step Solution**: [Detailed arithmetic/working steps]\n"
            f"- **Final Answer**: **[Clear final result with units]**\n\n"
            f"#### 🔢 Question 2: [Next math problem and step-by-step solution]\n\n"
            f"#### 🔢 Question 3: [Next math problem and step-by-step solution]\n\n"
            f"OUTPUT INSTRUCTION: Write in natural {intent_info['response_language']}. Show all mathematical steps clearly."
        )
        return {
            "is_direct": False,
            "messages_payload": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": math_gen_prompt},
            ],
            "sources": sources,
            "detected_language": intent_info["query_language"],
            "response_language": intent_info["response_language"],
            "intent": "math_questions_generation",
            "warnings": warnings,
        }

    # 10. Mathematical Problem Solving (e.g. solve a math question or calculation)
    if intent_info["intent"] == "math_solve":
        doc_context = ""
        sources = []
        if retrieved:
            doc_context = "\n\nDOCUMENT RELEVANT EXCERPTS:\n" + "\n\n".join(
                f"[S{i+1}] {r['chunk']['text']}" for i, r in enumerate(retrieved[:3])
            )
            sources = [{"filename": r["doc"]["filename"], "page": r["chunk"]["page"], "doc_id": r["doc"]["id"]} for r in retrieved[:3]]

        math_solve_prompt = (
            f"USER QUESTION: {message}\n"
            f"{doc_context}\n\n"
            f"TASK: Solve the mathematical question step-by-step with absolute accuracy and clarity.\n\n"
            f"FORMAT IN MARKDOWN:\n"
            f"### 📐 Step-by-Step Mathematical Solution\n"
            f"- **1. Given Information**: [Known quantities, variables, and values]\n"
            f"- **2. Formula / Method**: [Equation, formula, or logic]\n"
            f"- **3. Step-by-Step Calculation**: [Show each step clearly]\n"
            f"- **4. Final Answer**: **[Final result with units]**\n\n"
            f"OUTPUT INSTRUCTION: Write in {intent_info['response_language']}."
        )
        return {
            "is_direct": False,
            "messages_payload": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": math_solve_prompt},
            ],
            "sources": sources,
            "detected_language": intent_info["query_language"],
            "response_language": intent_info["response_language"],
            "intent": "math_solve",
            "warnings": warnings,
        }

    # 11. General Knowledge Fallback when query is not found in document
    if not retrieved:
        primary_names = ", ".join(d["filename"] for d in docs[:3])
        gk_prompt = (
            f"USER QUESTION: {message}\n"
            f"DOCUMENT CONTEXT: The user is asking about '{message}' while viewing the document(s): {primary_names}. "
            f"However, this specific question or concept was NOT found in the document text.\n\n"
            f"OUTPUT INSTRUCTION:\n"
            f"1. Directly, accurately, and thoroughly answer the user's question in natural {intent_info['response_language']} using general knowledge (e.g., explaining acronyms like PM = Prime Minister / Project Manager / Post Meridiem / Private Message, definitions, concepts, or calculations).\n"
            f"2. Conclude with a clear note stating: '*(📌 Note: This topic is not mentioned in your uploaded document `{primary_names}`.)*'"
        )
        return {
            "is_direct": False,
            "messages_payload": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": gk_prompt},
            ],
            "sources": [],
            "detected_language": intent_info["query_language"],
            "response_language": intent_info["response_language"],
            "intent": "general_knowledge",
            "warnings": warnings,
        }

    excerpts = []
    sources = []
    seen_sources = set()

    for idx, cand in enumerate(retrieved, start=1):
        doc = cand["doc"]
        chunk = cand["chunk"]
        excerpts.append(f"[S{idx}] (Document: {doc['filename']}, Page: {chunk['page']})\n{chunk['text']}")
        key = (doc["filename"], chunk["page"])
        if key not in seen_sources:
            seen_sources.add(key)
            sources.append({"filename": doc["filename"], "page": chunk["page"], "doc_id": doc["id"]})

    joined_excerpts = "\n\n".join(excerpts)

    # Check for entity counting hints
    combined_chunk_text = " ".join(r["chunk"]["text"] for r in retrieved)
    count_hint = count_all_rounders_or_entities(combined_chunk_text, message)
    extra_context = f"\n\n[VERIFIED DATA: {count_hint}]" if count_hint else ""

    # Construct Prompt with Explicit Multilingual Language Directives
    interp_line = f"QUESTION INTENT & MEANING: {interp}\n" if interp else ""
    target_prompt = ""
    if target_ent:
        target_prompt = f"TARGET INQUIRY: {target_ent}\nProvide a focused answer identifying or explaining {target_ent} based strictly on the retrieved document excerpts above. Cite each fact using [S1], [S2] tags. Do NOT fabricate or assume facts not written in the excerpts.\n"

    resp_l = intent_info["response_language"].lower()
    if "gujarati" in resp_l:
        style_guide = (
            "Write strictly in Gujarati script (ગુજરાતી લિપિ). "
            "For example: 'આ દસ્તાવેજમાં [વિગતો] આપવામાં આવી છે [S1].' "
            "Cite sources like [S1] and never invent details not in the excerpts."
        )
    elif "guj" in resp_l:
        style_guide = (
            "Write strictly in natural conversational Gujlish (Romanized Gujarati using English letters). "
            "For example: 'Aa PDF [Document Title/Topic] vishe chhe, jema [details] chhe [S1].' "
            "Do NOT mix native script or write broken characters."
        )
    elif "hindi" in resp_l:
        style_guide = (
            "Write strictly in Hindi Devanagari script (हिन्दी). "
            "For example: 'इस दस्तावेज़ में [विवरण] दिया गया है [S1].'"
        )
    elif "hin" in resp_l:
        style_guide = (
            "Write strictly in natural conversational Hinglish (Romanized Hindi). "
            "For example: 'Yeh PDF [Document Title/Topic] ke baare mein hai [S1].'"
        )
    elif "punjabi" in resp_l and "roman" not in resp_l:
        style_guide = (
            "Write strictly in Punjabi Gurmukhi script (ਪੰਜਾਬੀ). "
            "For example: 'ਇਸ ਦਸਤਾਵੇਜ਼ ਵਿੱਚ [ਵੇਰਵਾ] ਦਿੱਤਾ ਗਿਆ ਹੈ [S1].'"
        )
    elif "punjabi" in resp_l:
        style_guide = (
            "Write strictly in natural conversational Romanized Punjabi. "
            "For example: 'Is document vich [details] ditti gayi hai [S1].'"
        )
    elif "marathi" in resp_l and "roman" not in resp_l:
        style_guide = (
            "Write strictly in Marathi Devanagari script (मराठी). "
            "For example: 'या दस्तऐवजात [तपशील] दिला आहे [S1].'"
        )
    elif "marathi" in resp_l:
        style_guide = (
            "Write strictly in natural conversational Romanized Marathi. "
            "For example: 'Ya document madhe [details] dileli aahe [S1].'"
        )
    else:
        style_guide = f"Respond in clear {intent_info['response_language']} with [S1] source citations."

    if intent_info["short_mode"]:
        style_guide += " Keep your answer very concise (1-2 sentences maximum)."

    user_prompt = (
        f"USER QUESTION: {message}\n"
        f"{interp_line}"
        f"{target_prompt}"
        f"OUTPUT INSTRUCTION: {style_guide}\n"
        f"DOCUMENT EXCERPTS:\n{joined_excerpts}{extra_context}\n\n"
        f"ANSWER:"
    )

    # Fetch last 3 messages of conversation context
    messages_payload = [{"role": "system", "content": SYSTEM_PROMPT}]
    with db() as c:
        hist_rows = c.execute(
            "SELECT role, content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT 4",
            (session_id,),
        ).fetchall()
    for h in reversed(hist_rows):
        messages_payload.append({"role": h["role"], "content": h["content"]})
    messages_payload.append({"role": "user", "content": user_prompt})

    return {
        "is_direct": False,
        "messages_payload": messages_payload,
        "sources": sources,
        "detected_language": intent_info["query_language"],
        "response_language": intent_info["response_language"],
        "intent": intent_info["intent"],
        "warnings": warnings,
    }


def run_chat_pipeline(
    message: str,
    session_id: str,
    selected_doc_ids: List[str],
    model: str = DEFAULT_CHAT_MODEL,
) -> Dict[str, Any]:
    ctx = prepare_chat_context(message, session_id, selected_doc_ids)
    if ctx.get("is_direct"):
        return {
            "answer": ctx["answer"],
            "sources": ctx["sources"],
            "detected_language": ctx["detected_language"],
            "response_language": ctx["response_language"],
            "intent": ctx["intent"],
            "warnings": ctx.get("warnings", []),
        }

    answer = chat_llm(ctx["messages_payload"], model=model, temperature=0.2)
    if ctx.get("section_header"):
        answer = f"### {ctx['section_header']}\n\n{answer}"
    if ctx.get("verbatim_append"):
        answer += ctx["verbatim_append"]
    if ctx.get("tip_suffix"):
        answer += ctx["tip_suffix"]

    return {
        "answer": answer,
        "sources": ctx["sources"],
        "detected_language": ctx["detected_language"],
        "response_language": ctx["response_language"],
        "intent": ctx["intent"],
        "warnings": ctx.get("warnings", []),
    }


def stream_chat_pipeline(
    message: str,
    session_id: str,
    selected_doc_ids: List[str],
    model: str = DEFAULT_CHAT_MODEL,
    gen_id: str = "",
    stop_event: Optional[threading.Event] = None,
    pause_event: Optional[threading.Event] = None,
):
    ctx = prepare_chat_context(message, session_id, selected_doc_ids)
    meta = {
        "type": "meta",
        "generation_id": gen_id,
        "sources": ctx["sources"],
        "detected_language": ctx["detected_language"],
        "response_language": ctx["response_language"],
        "intent": ctx["intent"],
        "warnings": ctx.get("warnings", []),
    }
    yield meta

    if ctx.get("is_direct"):
        direct_ans = ctx["answer"]
        yield {"type": "chunk", "content": direct_ans}
        with db() as c:
            c.execute(
                "INSERT INTO messages (session_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, "assistant", direct_ans, json.dumps(ctx["sources"], ensure_ascii=False), now_utc()),
            )
        yield {"type": "done", "full_answer": direct_ans, "sources": ctx["sources"]}
        return

    use_groq = model.startswith("groq:")
    if use_groq and not GROQ_API_KEY:
        yield {"type": "error", "error": "Groq is selected but GROQ_API_KEY is not configured. Add your key to the environment or .env file."}
        return

    if use_groq:
        url = f"{GROQ_BASE_URL}/chat/completions"
        headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
        payload = {
            "model": model.removeprefix("groq:"),
            "messages": ctx["messages_payload"],
            "stream": True,
            "temperature": 0.2,
            "max_tokens": 600,
        }
    else:
        url = f"{OLLAMA_BASE_URL}/api/chat"
        headers = {}
        payload = {
            "model": model,
            "messages": ctx["messages_payload"],
            "stream": True,
            "options": {
                "temperature": 0.2,
                "num_ctx": min(NUM_CTX, 2048),
                "num_predict": 600,
            },
        }
    r = None
    try:
        r = requests.post(url, headers=headers, json=payload, stream=True, timeout=REQ_TIMEOUT_GEN)
    except Exception as e:
        provider = "Groq" if use_groq else "Ollama"
        yield {"type": "error", "error": f"Failed to connect to {provider}: {str(e)}"}
        return

    # Check for missing model or CUDA crash and fallback gracefully
    if not use_groq and (r.status_code == 404 or (r.status_code != 200 and "model" in r.text.lower())):
        for alt in ("qwen2.5:7b", "qwen2.5:3b", "qwen2.5:1.5b"):
            try:
                payload["model"] = alt
                r = requests.post(url, headers=headers, json=payload, stream=True, timeout=REQ_TIMEOUT_GEN)
                if r.status_code == 200:
                    break
            except Exception:
                pass

    if r.status_code != 200:
        provider = "Groq" if use_groq else "Ollama"
        yield {"type": "error", "error": f"{provider} generation failed ({r.status_code}): {r.text[:200]}"}
        return

    with ACTIVE_GEN_LOCK:
        if gen_id and gen_id in ACTIVE_GENERATIONS:
            ACTIVE_GENERATIONS[gen_id]["stream_res"] = r

    accumulated = ""
    was_stopped = False

    # If this request had a section header (e.g. explanation + verbatim)
    if ctx.get("section_header"):
        prefix = f"### {ctx['section_header']}\n\n"
        accumulated += prefix
        yield {"type": "chunk", "content": prefix}

    try:
        for line in r.iter_lines():
            if stop_event and stop_event.is_set():
                was_stopped = True
                try:
                    r.close()
                except Exception:
                    pass
                yield {"type": "stopped"}
                break

            while pause_event and not pause_event.is_set():
                if stop_event and stop_event.is_set():
                    was_stopped = True
                    try:
                        r.close()
                    except Exception:
                        pass
                    yield {"type": "stopped"}
                    break
                import time
                time.sleep(0.1)

            if was_stopped:
                break

            if not line:
                continue

            try:
                line_text = line.decode("utf-8") if isinstance(line, bytes) else line
                if use_groq:
                    if not line_text.startswith("data:"):
                        continue
                    event_data = line_text[5:].strip()
                    if event_data == "[DONE]":
                        break
                    data = json.loads(event_data)
                    tok = data.get("choices", [{}])[0].get("delta", {}).get("content", "")
                else:
                    data = json.loads(line_text)
                    tok = data.get("message", {}).get("content", "")
                if tok:
                    accumulated += tok
                    yield {"type": "chunk", "content": tok}
                if not use_groq and data.get("done"):
                    break
            except Exception:
                continue
    finally:
        try:
            r.close()
        except Exception:
            pass

    clean_answer = strip_think(accumulated)
    if ctx.get("verbatim_append") and not was_stopped:
        clean_answer += ctx["verbatim_append"]
        yield {"type": "chunk", "content": ctx["verbatim_append"]}
    if ctx.get("tip_suffix") and not was_stopped:
        clean_answer += ctx["tip_suffix"]
        yield {"type": "chunk", "content": ctx["tip_suffix"]}

    # Persist assistant message in database
    if clean_answer or was_stopped:
        final_saved = clean_answer + ("\n\n*(Generation stopped by user)*" if was_stopped else "")
        with db() as c:
            c.execute(
                "INSERT INTO messages (session_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, "assistant", final_saved, json.dumps(ctx["sources"], ensure_ascii=False), now_utc()),
            )

    if not was_stopped:
        yield {"type": "done", "full_answer": clean_answer, "sources": ctx["sources"]}


# --------------------------------------------------------------------------- #
# Flask HTTP Routes
# --------------------------------------------------------------------------- #
GEN_SEMAPHORE = threading.BoundedSemaphore(MAX_CONCURRENT_CHATS)


def err(message: str, status: int = 400, code: str = "bad_request", **extra: Any):
    return jsonify({"error": message, "code": code, **extra}), status


@app.errorhandler(413)
def upload_too_large(_error: Any):
    return err(f"Upload exceeds the {MAX_UPLOAD_MB} MB limit.", 413, "file_too_large")


@app.after_request
def security_headers(resp):
    resp.headers["Cache-Control"] = "no-store, max-age=0"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


@app.get("/")
def serve_index():
    return send_from_directory(str(BASE_DIR), "index.html")


@app.get("/health")
def health_check():
    reachable = False
    installed = []
    try:
        installed = installed_models()
        reachable = True
    except Exception:
        pass

    with db() as c:
        doc_count = c.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

    embedding_available = reachable and model_installed(EMBEDDING_MODEL, installed)
    groq_catalog = available_groq_models() if CHAT_PROVIDER == "groq" else []
    effective_chat_model = default_chat_model(groq_catalog)
    chat_available = bool(groq_catalog) if CHAT_PROVIDER == "groq" else reachable and model_installed(CHAT_MODEL, installed)
    return jsonify({
        "status": "ok" if (embedding_available and chat_available) else "degraded",
        "app": "Universal Multilingual PDF Chat AI",
        "chat_provider": CHAT_PROVIDER,
        "groq": {"configured": bool(GROQ_API_KEY), "model": effective_chat_model.removeprefix("groq:") if CHAT_PROVIDER == "groq" else GROQ_MODEL},
        "ollama": {
            "reachable": reachable,
            "url": OLLAMA_BASE_URL,
            "chat_model": {
                "name": effective_chat_model.removeprefix("groq:") if CHAT_PROVIDER == "groq" else CHAT_MODEL,
                "available": chat_available,
            },
            "embedding_model": {"name": EMBEDDING_MODEL, "available": embedding_available},
        },
        "documents_count": doc_count,
        "pymupdf_available": fitz is not None,
        "ocr": ocr_status(),
    })


@app.get("/info")
def app_info():
    installed = []
    reachable = False
    try:
        installed = installed_models()
        reachable = True
    except Exception:
        pass
    selected_chat_model = default_chat_model()
    return jsonify({
        "name": "PDF Chat AI",
        "version": "2.0.0",
        "chat_model": selected_chat_model,
        "chat_provider": CHAT_PROVIDER,
        "groq_model": selected_chat_model.removeprefix("groq:") if CHAT_PROVIDER == "groq" else GROQ_MODEL,
        "groq_configured": bool(GROQ_API_KEY),
        "embedding_model": EMBEDDING_MODEL,
        "installed_models": installed,
        "ollama_base_url": OLLAMA_BASE_URL,
        "ollama_reachable": reachable,
        "ocr": ocr_status(),
        "supported_languages": [
            "Gujarati", "Gujlish", "Hindi", "Hinglish", "English", "Sanskrit", "Marathi",
            "Bengali", "Punjabi", "Tamil", "Telugu", "Kannada", "Malayalam", "Odia",
            "Assamese", "Urdu", "Nepali", "Konkani", "Sindhi", "Gen-Z & WhatsApp Slang",
        ],
    })


@app.get("/models")
def list_available_models():
    installed = []
    reachable = False
    try:
        installed = installed_models()
        reachable = True
    except Exception:
        pass

    # Filter chat models (exclude embeddings) and provide labels
    model_list = []
    for m in installed:
        if "bge" in m.lower() or "embed" in m.lower():
            continue
        rec = False
        label = m
        if "3b" in m.lower():
            rec = True
            label = f"{m} (Recommended - Fast & Stable)"
        elif "7b" in m.lower():
            label = f"{m} (High Accuracy - Heavy VRAM)"
        elif "1.5b" in m.lower():
            label = f"{m} (Lightweight)"
        model_list.append({"name": m, "label": label, "recommended": rec})

    groq_models = available_groq_models()
    groq_choices = groq_models or [GROQ_MODEL]
    default_model = default_chat_model(groq_models)
    for groq_model in groq_choices:
        model_list.append({
            "name": f"groq:{groq_model}",
            "label": f"Groq · {groq_model} (Online)",
            "recommended": f"groq:{groq_model}" == default_model,
        })

    return jsonify({
        "models": model_list,
        "default": default_model,
        "reachable": reachable,
    })


@app.post("/upload")
def upload_pdf():
    if fitz is None:
        return err("PyMuPDF is not installed.", 500, "missing_dependency")
    files = request.files.getlist("file") or request.files.getlist("files")
    if not files:
        return err("No file received. Please upload a PDF file.", 400, "no_file")

    results = []
    for f in files:
        filename = os.path.basename((f.filename or "document.pdf").replace("\\", "/"))
        if not filename.lower().endswith(".pdf"):
            return err(f"'{filename}' is not a PDF file.", 400, "not_pdf")

        tmp = UPLOAD_DIR / f".tmp_{uuid.uuid4().hex}.pdf"
        h = hashlib.sha256()
        size = 0
        try:
            with open(tmp, "wb") as out:
                while True:
                    chunk = f.stream.read(1024 * 1024)
                    if not chunk:
                        break
                    h.update(chunk)
                    out.write(chunk)
                    size += len(chunk)

            # Validate header
            with open(tmp, "rb") as chk:
                if chk.read(5) != b"%PDF-":
                    return err(f"'{filename}' is not a valid PDF file.", 400, "invalid_pdf")

            # Validate PyMuPDF readable
            try:
                with fitz.open(str(tmp)) as doc:
                    if doc.needs_pass:
                        return err(f"'{filename}' is password protected.", 400, "encrypted_pdf")
                    if doc.page_count == 0:
                        return err(f"'{filename}' has 0 pages.", 400, "empty_pdf")
            except Exception:
                return err(f"'{filename}' is corrupted and could not be opened.", 400, "corrupted_pdf")

            digest = h.hexdigest()
            with db() as c:
                row = c.execute("SELECT * FROM documents WHERE sha256=?", (digest,)).fetchone()
            if row:
                d = dict(row)
                existing_chunks = int(d.get("chunks") or 0)
                if d["status"] != "ready" or existing_chunks == 0:
                    try:
                        d = process_pdf_upload(d["id"], tmp)
                    except Exception:
                        d = get_doc(d["id"]) or d
                results.append({**serialize_doc(d), "duplicate": True})
                continue

            doc_id = uuid.uuid4().hex
            stored_name = f"{doc_id}.pdf"

            with db() as c:
                c.execute(
                    "INSERT INTO documents (id, filename, stored_name, sha256, size, status, progress, message, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (doc_id, filename, stored_name, digest, size, "processing", 1, "Processing PDF...", now_utc()),
                )

            try:
                processed = process_pdf_upload(doc_id, tmp)
            except Exception:
                processed = get_doc(doc_id) or {}
            results.append({**serialize_doc(processed), "duplicate": False})
        finally:
            tmp.unlink(missing_ok=True)

    response = {"documents": results, "document": results[0]}
    response.update({key: results[0].get(key) for key in ("status", "filename", "pages")})
    if results[0].get("status") != "ready":
        response["error"] = results[0].get("error") or results[0].get("message")
    response_status = 200 if all(result.get("status") == "ready" for result in results) else 422
    return jsonify(response), response_status


@app.get("/upload/status/<doc_identifier>")
def upload_status(doc_identifier: str):
    with db() as c:
        row = c.execute("SELECT * FROM documents WHERE id=?", (doc_identifier,)).fetchone()
        if not row:
            row = c.execute(
                "SELECT * FROM documents WHERE filename=? ORDER BY created_at DESC LIMIT 1",
                (doc_identifier,),
            ).fetchone()
    if not row:
        return err("Document not found.", 404, "not_found")
    return jsonify(serialize_doc(dict(row)))


@app.get("/documents")
def list_documents():
    with db() as c:
        rows = c.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
    return jsonify({"documents": [serialize_doc(dict(r)) for r in rows]})


@app.delete("/documents/<doc_id>")
def delete_document(doc_id: str):
    d = get_doc(doc_id)
    if not d:
        return err("Document not found.", 404, "not_found")

    with db() as c:
        c.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        c.execute("DELETE FROM documents WHERE id=?", (doc_id,))

    invalidate_cache(doc_id)
    (UPLOAD_DIR / d["stored_name"]).unlink(missing_ok=True)
    (TEXT_DIR / f"{doc_id}.txt").unlink(missing_ok=True)
    (TEXT_DIR / f"{doc_id}.json").unlink(missing_ok=True)
    (VECTOR_DIR / f"{doc_id}.npy").unlink(missing_ok=True)

    return jsonify({"deleted": doc_id, "filename": d["filename"]})


@app.post("/documents/<doc_id>/reindex")
def reindex_document(doc_id: str):
    d = get_doc(doc_id)
    if not d:
        return err("Document not found.", 404, "not_found")
    json_path = TEXT_DIR / f"{doc_id}.json"
    if not json_path.exists():
        return err("Extracted text is unavailable; upload the PDF again to reindex it.", 410, "source_pdf_unavailable")
    enqueue_index_job(doc_id, embed_only=True)
    return jsonify(serialize_doc(get_doc(doc_id))), 202


@app.post("/chat/stop")
def chat_stop():
    data = request.get_json(silent=True) or {}
    gen_id = data.get("generation_id")
    with ACTIVE_GEN_LOCK:
        if gen_id and gen_id in ACTIVE_GENERATIONS:
            gen_info = ACTIVE_GENERATIONS[gen_id]
            gen_info["stop_event"].set()
            stream_res = gen_info.get("stream_res")
            if stream_res:
                try:
                    stream_res.close()
                except Exception:
                    pass
            return jsonify({"status": "stopped", "generation_id": gen_id})
        sid = data.get("session_id")
        if sid:
            stopped_any = False
            for gid, info in list(ACTIVE_GENERATIONS.items()):
                if info.get("session_id") == sid:
                    info["stop_event"].set()
                    if info.get("stream_res"):
                        try:
                            info["stream_res"].close()
                        except Exception:
                            pass
                    stopped_any = True
            if stopped_any:
                return jsonify({"status": "stopped", "session_id": sid})
    return jsonify({"status": "no_active_generation"}), 200


@app.post("/chat/pause")
def chat_pause():
    data = request.get_json(silent=True) or {}
    gen_id = data.get("generation_id")
    with ACTIVE_GEN_LOCK:
        if gen_id and gen_id in ACTIVE_GENERATIONS:
            ACTIVE_GENERATIONS[gen_id]["pause_event"].clear()
            return jsonify({"status": "paused", "generation_id": gen_id})
        sid = data.get("session_id")
        if sid:
            for gid, info in list(ACTIVE_GENERATIONS.items()):
                if info.get("session_id") == sid:
                    info["pause_event"].clear()
            return jsonify({"status": "paused", "session_id": sid})
    return jsonify({"status": "not_found"}), 404


@app.post("/chat/resume")
def chat_resume():
    data = request.get_json(silent=True) or {}
    gen_id = data.get("generation_id")
    with ACTIVE_GEN_LOCK:
        if gen_id and gen_id in ACTIVE_GENERATIONS:
            ACTIVE_GENERATIONS[gen_id]["pause_event"].set()
            return jsonify({"status": "resumed", "generation_id": gen_id})
        sid = data.get("session_id")
        if sid:
            for gid, info in list(ACTIVE_GENERATIONS.items()):
                if info.get("session_id") == sid:
                    info["pause_event"].set()
            return jsonify({"status": "resumed", "session_id": sid})
    return jsonify({"status": "not_found"}), 404


@app.route("/chat/stream", methods=["POST"])
def chat_stream():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message") or "").strip()
    if not message:
        return err("Please type a message.", 400, "empty_message")
    if len(message) > MAX_MESSAGE_CHARS:
        return err(f"Message exceeds {MAX_MESSAGE_CHARS} characters limit.", 400, "message_too_long")

    session_id = str(data.get("session_id") or uuid.uuid4().hex)
    model = str(data.get("model") or default_chat_model())
    doc_ids = data.get("document_ids") or []
    gen_id = str(data.get("generation_id") or uuid.uuid4().hex)

    stop_event = threading.Event()
    pause_event = threading.Event()
    pause_event.set()

    with ACTIVE_GEN_LOCK:
        ACTIVE_GENERATIONS[gen_id] = {
            "stop_event": stop_event,
            "pause_event": pause_event,
            "stream_res": None,
            "session_id": session_id,
        }

    # Save user message to database
    with db() as c:
        c.execute(
            "INSERT INTO messages (session_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, "user", message, "[]", now_utc()),
        )

    def event_stream():
        try:
            for ev in stream_chat_pipeline(
                message,
                session_id,
                doc_ids,
                model=model,
                gen_id=gen_id,
                stop_event=stop_event,
                pause_event=pause_event,
            ):
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as e:
            log.exception("Error in event_stream: %s", e)
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)}, ensure_ascii=False)}\n\n"
        finally:
            with ACTIVE_GEN_LOCK:
                ACTIVE_GENERATIONS.pop(gen_id, None)

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.post("/chat")
def chat_endpoint():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message") or "").strip()
    if not message:
        return err("Please type a message.", 400, "empty_message")
    if len(message) > MAX_MESSAGE_CHARS:
        return err(f"Message exceeds {MAX_MESSAGE_CHARS} characters limit.", 400, "message_too_long")

    session_id = str(data.get("session_id") or uuid.uuid4().hex)
    model = str(data.get("model") or default_chat_model())
    doc_ids = data.get("document_ids") or []

    if not GEN_SEMAPHORE.acquire(timeout=120):
        return err("The AI model is currently busy. Please retry in a few seconds.", 429, "busy")

    try:
        res = run_chat_pipeline(message, session_id, doc_ids, model=model)
    except OllamaError as oe:
        return err(oe.message, oe.status, oe.code)
    except ChatAPIError as ce:
        return err(ce.message, ce.status, ce.code)
    except Exception as e:
        log.exception("Chat generation failed: %s", e)
        return err(f"Inference error: {str(e)}", 500, "inference_error")
    finally:
        GEN_SEMAPHORE.release()

    # Save to history
    with db() as c:
        c.execute(
            "INSERT INTO messages (session_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, "user", message, "[]", now_utc()),
        )
        cur = c.execute(
            "INSERT INTO messages (session_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, "assistant", res["answer"], json.dumps(res["sources"], ensure_ascii=False), now_utc()),
        )
        msg_id = cur.lastrowid

    res["session_id"] = session_id
    res["message_id"] = msg_id
    return jsonify(res)


@app.get("/history")
def get_history():
    sid = request.args.get("session_id", "").strip()
    with db() as c:
        if sid:
            rows = c.execute(
                "SELECT id, role, content, sources, created_at FROM messages WHERE session_id=? ORDER BY id ASC",
                (sid,),
            ).fetchall()
            return jsonify({
                "session_id": sid,
                "messages": [
                    {
                        "id": r["id"],
                        "role": r["role"],
                        "content": r["content"],
                        "sources": json.loads(r["sources"] or "[]"),
                        "created_at": r["created_at"],
                    }
                    for r in rows
                ],
            })

        # List sessions
        rows = c.execute(
            "SELECT session_id, MAX(created_at) as updated_at, COUNT(*) as count FROM messages GROUP BY session_id ORDER BY MAX(id) DESC LIMIT 60"
        ).fetchall()
        sessions = []
        for r in rows:
            first_user = c.execute(
                "SELECT content FROM messages WHERE session_id=? AND role='user' ORDER BY id ASC LIMIT 1",
                (r["session_id"],),
            ).fetchone()
            title = (first_user["content"][:50] + "...") if first_user else "Chat"
            sessions.append({
                "session_id": r["session_id"],
                "title": title,
                "updated_at": r["updated_at"],
                "messages_count": r["count"],
            })
    return jsonify({"sessions": sessions})


@app.delete("/history")
def clear_history():
    sid = request.args.get("session_id", "").strip()
    with db() as c:
        if sid:
            c.execute("DELETE FROM messages WHERE session_id=?", (sid,))
        else:
            c.execute("DELETE FROM messages")
    return jsonify({"cleared": sid or "all"})


# --------------------------------------------------------------------------- #
# Initialization & Auto-launch
# --------------------------------------------------------------------------- #
def initialize_app():
    with db() as c:
        c.executescript(SCHEMA)
        c.execute("PRAGMA journal_mode=WAL")
        # Resume unfinished jobs if any
        interrupted = c.execute("SELECT id FROM documents WHERE status IN ('queued', 'processing', 'extracting', 'embedding')").fetchall()
    for row in interrupted:
        enqueue_index_job(row["id"], embed_only=False)

    worker_thread = threading.Thread(target=indexer_worker, daemon=True, name="pdf_indexer")
    worker_thread.start()
    log.info("PDF Chat AI backend initialized.")


initialize_app()


def open_browser():
    if env_bool("NO_BROWSER", False):
        return
    # Avoid duplicate launch when reloader runs
    if os.environ.get("WERKZEUG_RUN_MAIN") == "true" or not app.debug:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://{HOST}:{PORT}/")).start()


if __name__ == "__main__":
    print("=" * 65)
    print("  UNIVERSAL MULTILINGUAL PDF CHAT AI")
    print(f"  URL:             http://{HOST}:{PORT}/")
    print(f"  Chat Model:      {CHAT_MODEL}")
    print(f"  Embedding Model: {EMBEDDING_MODEL}")
    print(f"  Ollama Base:     {OLLAMA_BASE_URL}")
    print("=" * 65)
    open_browser()
    app.run(host=HOST, port=PORT, debug=False, threaded=True, use_reloader=False)
