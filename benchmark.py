#!/usr/bin/env python3
"""llm-bench: test eigen Ollama-modellen op eigen hardware.

Alleen de Python-standaardbibliotheek is nodig (Python 3.8+).

Commando's:
  list     laat de modellen zien die op de Ollama-server staan
  run      voer de tests uit op een of meer modellen en schrijf resultaten + HTML-rapport
  review   beoordeel antwoorden handmatig op correctheid en volledigheid (0-5)
  report   maak een HTML-rapport van een of meer resultaatbestanden
"""

import argparse
import datetime
import html
import json
import os
import platform
import re
import socket
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

TOOL_VERSION = 1
DEFAULT_TESTS = "tests.json"
DEFAULT_RESULTS_DIR = "results"
DEFAULT_DB_NAME = "benchmark.db"
DEFAULT_TIMEOUT = 600

BACKENDS = ("ollama", "splash", "sushi")
BACKEND_DEFAULT_PORT = {"ollama": 11434, "splash": 8000, "sushi": 12345}
BACKEND_DEFAULT_URL = {
    "ollama": "http://127.0.0.1:11434",
    "splash": "http://127.0.0.1:8000",
    "sushi": "http://127.0.0.1:12345",
}


# --------------------------------------------------------------------------
# Ollama-API
# --------------------------------------------------------------------------

def normalize_url(value, default_port=11434):
    if not value:
        return "http://127.0.0.1:%d" % default_port
    value = value.strip()
    if "://" not in value:
        value = "http://" + value
    parts = urllib.parse.urlsplit(value)
    host = parts.hostname or "127.0.0.1"
    port = parts.port or default_port
    return "%s://%s:%d" % (parts.scheme, host, port)


def is_local_endpoint(base):
    """Geeft True als de Ollama-server op dit toestel draait."""
    host = (urllib.parse.urlsplit(base).hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        return True
    own_names = {
        socket.gethostname().lower(),
        socket.gethostname().split(".")[0].lower(),
        socket.getfqdn().lower(),
    }
    if host in own_names:
        return True
    try:
        target = socket.gethostbyname(host)
    except OSError:
        return False
    if target.startswith("127."):
        return True
    try:
        local_ips = {info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None)}
        local_ips.add(socket.gethostbyname(socket.gethostname()))
    except OSError:
        local_ips = set()
    return target in local_ips


def api(base, path, payload=None, timeout=30):
    url = base.rstrip("/") + path
    headers = {"Content-Type": "application/json"}
    if payload is None:
        req = urllib.request.Request(url, headers=headers)
    else:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
        return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace").strip()
        except Exception:
            pass
        raise RuntimeError("Ollama gaf HTTP %s op %s: %s" % (exc.code, url, detail or exc.reason))
    except urllib.error.URLError as exc:
        raise RuntimeError("Geen verbinding met Ollama op %s (%s)" % (base, exc.reason))
    except socket.timeout:
        raise RuntimeError("Ollama gaf geen antwoord binnen %s seconden (%s)" % (timeout, url))


def list_models(base):
    data = api(base, "/api/tags")
    models = []
    for item in data.get("models", []):
        models.append({
            "name": item.get("name") or item.get("model"),
            "size_gb": round((item.get("size") or 0) / 1e9, 2),
            "modified": (item.get("modified_at") or "")[:19],
        })
    return models


def resolve_model_name(model, installed):
    """Zoek de naam zoals Ollama die kent (bijv. met :latest erachter)."""
    if model in installed:
        return model
    if ":" not in model and model + ":latest" in installed:
        return model + ":latest"
    base_name = model.split(":")[0]
    for name in installed:
        if name.split(":")[0] == base_name:
            return name
    return None


def friendly_error(message):
    """Maak een Ollama-foutmelding begrijpelijker."""
    text = str(message)
    low = text.lower()
    match = re.search(
        r"model requires ([0-9.]+ ?[GM]i?B) but only ([0-9.]+ ?[GM]i?B) are available",
        text, re.IGNORECASE)
    if match:
        return ("Model past niet in het geheugen: het model heeft %s nodig, maar er is %s vrij. "
                "Sluit andere programma's af en probeer opnieuw." % (match.group(1), match.group(2)))
    if "requires" in low and "available" in low and "model" in low:
        return ("Model past niet in het geheugen. "
                "Sluit andere programma's af en probeer opnieuw.")
    match = re.search(
        r"requires ollama version ([^ ]+) or newer \(current version is ([^)]+)\)",
        text, re.IGNORECASE)
    if match:
        return ("Model vraagt om Ollama-versie %s of nieuwer, maar de huidige versie is %s. "
                "Werk Ollama bij en probeer opnieuw." % (match.group(1), match.group(2)))
    return text


def pull_model(base, model):
    """Download een model via de Ollama API als het nog niet aanwezig is."""
    url = base.rstrip("/") + "/api/pull"
    payload = {"name": model, "stream": True}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("error"):
                raise RuntimeError(str(obj["error"]))
            status = obj.get("status")
            if status:
                completed = obj.get("completed")
                total = obj.get("total")
                if completed is not None and total:
                    percent = int(completed * 100 / total)
                    print("\r  download: %s (%d%%)" % (status, percent), end="", flush=True)
                else:
                    print("\r  download: %s" % status, end="", flush=True)
    print()


def server_version(base):
    try:
        return api(base, "/api/version", timeout=5).get("version")
    except RuntimeError:
        return None


def unload_model(base, model):
    """Laat Ollama het model uit het geheugen halen. Fouten worden genegeerd."""
    try:
        api(base, "/api/generate", {"model": model, "keep_alive": 0}, timeout=30)
    except RuntimeError:
        pass


def generate(base, model, prompt, temperature, timeout):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }
    started = time.time()
    data = api(base, "/api/generate", payload, timeout=timeout)
    wall = time.time() - started
    return data, wall


def _seconds(ns_value):
    if isinstance(ns_value, (int, float)):
        return round(ns_value / 1e9, 4)
    return None


def extract_metrics(data, wall):
    metrics = {
        "wall_s": round(wall, 3),
        "total_s": _seconds(data.get("total_duration")),
        "load_s": _seconds(data.get("load_duration")),
        "prompt_tokens": data.get("prompt_eval_count"),
        "prompt_eval_s": _seconds(data.get("prompt_eval_duration")),
        "eval_tokens": data.get("eval_count"),
        "eval_s": _seconds(data.get("eval_duration")),
        "prompt_rate": None,
        "eval_rate": None,
    }
    if metrics["prompt_eval_s"] and metrics["prompt_tokens"] is not None:
        metrics["prompt_rate"] = round(metrics["prompt_tokens"] / metrics["prompt_eval_s"], 2)
    if metrics["eval_s"] and metrics["eval_tokens"] is not None:
        metrics["eval_rate"] = round(metrics["eval_tokens"] / metrics["eval_s"], 2)
    return metrics


def get_model_info(base, model):
    """Haal model-info (parameters, familie, quantisatie) op via /api/show."""
    try:
        data = api(base, "/api/show", {"name": model}, timeout=15)
    except RuntimeError:
        return None
    details = data.get("details") or {}
    return {
        "parameter_size": details.get("parameter_size"),
        "family": details.get("family"),
        "quantization_level": details.get("quantization_level"),
    }


def parse_params_from_name(name):
    """Haal een parameterschatting uit de modelnaam (bijv. '7B')."""
    if not name:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)\s*[bB]", name)
    if match:
        return match.group(1) + "B"
    return None


# --------------------------------------------------------------------------
# OpenAI-compatibele backends (Splash, Sushi)
# --------------------------------------------------------------------------

def list_models_openai(base):
    """Haal de modellen op van een OpenAI-compatibele server (/v1/models)."""
    data = api(base, "/v1/models")
    models = []
    for item in data.get("data", []):
        name = item.get("id") or item.get("name")
        if name:
            models.append(name)
    return models


def server_version_openai(base, backend):
    """Probeer de versie van een Splash/Sushi-server op te halen."""
    try:
        if backend == "splash":
            data = api(base, "/status", timeout=5)
            return (data.get("version") or data.get("splash_version")
                    or data.get("build") or data.get("server_version"))
        if backend == "sushi":
            data = api(base, "/health", timeout=5)
            return (data.get("version") or data.get("status")
                    or data.get("sushi_version") or data.get("build"))
    except RuntimeError:
        return None
    return None


def unload_model_openai(base, model):
    """OpenAI-backends houden het model geladen; niets te doen."""
    return


def generate_openai(base, model, prompt, temperature, timeout):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": temperature,
    }
    started = time.time()
    data = api(base, "/v1/chat/completions", payload, timeout=timeout)
    wall = time.time() - started
    return data, wall


def extract_answer_openai(data):
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return message.get("content") or ""


def extract_metrics_openai(data, wall):
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}

    prompt_tokens = timings.get("prompt_n")
    if prompt_tokens is None:
        prompt_tokens = usage.get("prompt_tokens")
    eval_tokens = timings.get("predicted_n")
    if eval_tokens is None:
        eval_tokens = usage.get("completion_tokens")

    prompt_ms = timings.get("prompt_ms")
    predicted_ms = timings.get("predicted_ms")
    tokenize_ms = timings.get("tokenize_ms")
    cached = timings.get("cached_n")
    if cached is None:
        cached = timings.get("cache_n")

    prompt_eval_s = (prompt_ms / 1000.0) if isinstance(prompt_ms, (int, float)) else None
    eval_s = (predicted_ms / 1000.0) if isinstance(predicted_ms, (int, float)) else None
    total_s = None
    if isinstance(prompt_ms, (int, float)) or isinstance(predicted_ms, (int, float)):
        total_s = ((prompt_ms or 0) + (predicted_ms or 0)) / 1000.0

    metrics = {
        "wall_s": round(wall, 3),
        "total_s": round(total_s, 4) if total_s is not None else None,
        "load_s": None,
        "prompt_tokens": prompt_tokens,
        "prompt_eval_s": round(prompt_eval_s, 4) if prompt_eval_s is not None else None,
        "eval_tokens": eval_tokens,
        "eval_s": round(eval_s, 4) if eval_s is not None else None,
        "prompt_rate": None,
        "eval_rate": None,
        "cached_tokens": cached,
        "tokenize_ms": tokenize_ms,
    }
    if metrics["prompt_eval_s"] and metrics["prompt_tokens"] is not None:
        uncached = metrics["prompt_tokens"] - (metrics["cached_tokens"] or 0)
        denom = uncached if uncached > 0 else metrics["prompt_tokens"]
        if denom and metrics["prompt_eval_s"]:
            metrics["prompt_rate"] = round(denom / metrics["prompt_eval_s"], 2)
    if metrics["eval_s"] and metrics["eval_tokens"] is not None:
        metrics["eval_rate"] = round(metrics["eval_tokens"] / metrics["eval_s"], 2)
    return metrics


# --------------------------------------------------------------------------
# Hardware-informatie
# --------------------------------------------------------------------------

def _run(cmd, timeout=3):
    try:
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             timeout=timeout, check=False)
        return out.stdout.decode("utf-8", "replace").strip()
    except Exception:
        return ""


def _total_ram_gb():
    system = platform.system()
    try:
        if system == "Darwin":
            value = int(_run(["sysctl", "-n", "hw.memsize"]) or 0)
            return round(value / 1e9, 1) if value else None
        if system == "Linux":
            with open("/proc/meminfo", "r") as handle:
                for line in handle:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb * 1024 / 1e9, 1)
        if system == "Windows":
            import ctypes
            kb = ctypes.c_ulonglong(0)
            if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb)):
                return round(kb.value * 1024 / 1e9, 1)
    except Exception:
        pass
    return None


def _cpu_name():
    system = platform.system()
    if system == "Darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if name:
            return name
    if system == "Linux":
        try:
            with open("/proc/cpuinfo", "r") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine() or "onbekend"


def _cpu_load_percent():
    """Schatting van de CPU-belasting (1-minuut load / cores * 100)."""
    try:
        load1, _, _ = os.getloadavg()
    except (AttributeError, OSError):
        return None
    cores = os.cpu_count() or 1
    if cores < 1:
        cores = 1
    return round(load1 / cores * 100.0, 1)


def _available_ram_gb():
    """Schatting van vrij beschikbaar RAM in GB."""
    system = platform.system()
    try:
        if system == "Linux":
            with open("/proc/meminfo", "r") as handle:
                for line in handle:
                    if line.startswith("MemAvailable:"):
                        kb = int(line.split()[1])
                        return round(kb * 1024 / 1e9, 1)
        if system == "Darwin":
            out = _run(["vm_stat"])
            page_size = None
            match = re.search(r"page size of (\d+) bytes", out)
            if match:
                page_size = int(match.group(1))
            if not page_size:
                page_size = 4096
            free = inactive = purgeable = 0
            for line in out.splitlines():
                m = re.search(r"Pages (free|inactive|purgeable):\s+(\d+)", line)
                if m:
                    kind = m.group(1)
                    value = int(m.group(2))
                    if kind == "free":
                        free = value
                    elif kind == "inactive":
                        inactive = value
                    elif kind == "purgeable":
                        purgeable = value
            return round((free + inactive + purgeable) * page_size / 1e9, 1)
        if system == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.ullAvailPhys / 1e9, 1)
    except Exception:
        pass
    return None


def resource_snapshot():
    """Leg CPU-belasting en beschikbaar RAM vast op dit moment."""
    return {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "cpu_load_percent": _cpu_load_percent(),
        "available_ram_gb": _available_ram_gb(),
    }


def machine_info(base, backend="ollama", device_name=None):
    raw_hostname = socket.gethostname()
    if not device_name:
        device_name = os.environ.get("BENCHMARK_DEVICE_NAME") or os.environ.get("BENCHMARK_DEVICE")
    if not device_name:
        if raw_hostname == "OpenCode":
            device_name = "pve3 - OpenCode"
        else:
            device_name = raw_hostname
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip_address = sock.getsockname()[0]
        sock.close()
    except Exception:
        try:
            ip_address = socket.gethostbyname(raw_hostname)
        except Exception:
            ip_address = None
    info = {
        "hostname": device_name,
        "raw_hostname": raw_hostname,
        "device_name": device_name,
        "ip": ip_address,
        "system": platform.system(),
        "release": platform.release(),
        "arch": platform.machine(),
        "cpu": _cpu_name(),
        "cores": os.cpu_count(),
        "ram_gb": _total_ram_gb(),
        "cpu_load_percent": _cpu_load_percent(),
        "available_ram_gb": _available_ram_gb(),
        "model_id": _run(["sysctl", "-n", "hw.model"]) if platform.system() == "Darwin" else None,
        "python": platform.python_version(),
        "backend": backend,
        "backend_url": base,
        "backend_local": is_local_endpoint(base),
        "backend_version": None,
        "ollama_url": base if backend == "ollama" else None,
        "ollama_local": is_local_endpoint(base) if backend == "ollama" else None,
        "ollama_version": server_version(base) if backend == "ollama" else None,
    }
    if backend in ("splash", "sushi"):
        info["backend_version"] = server_version_openai(base, backend)
    return info


def machine_label(info):
    parts = [info.get("cpu") or info.get("arch") or "?"]
    if info.get("cores"):
        parts.append("%s cores" % info["cores"])
    if info.get("ram_gb"):
        parts.append("%s GB" % info["ram_gb"])
    return ", ".join(parts)


# --------------------------------------------------------------------------
# Tests en beoordeling
# --------------------------------------------------------------------------

def load_tests(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    tests = data.get("tests") if isinstance(data, dict) else data
    if not isinstance(tests, list) or not tests:
        raise SystemExit("Geen tests gevonden in %s" % path)
    seen = set()
    for test in tests:
        if not test.get("prompt"):
            raise SystemExit("Een test in %s heeft geen 'prompt'." % path)
        test.setdefault("id", "test-%d" % (len(seen) + 1))
        if test["id"] in seen:
            raise SystemExit("Dubbele test-id '%s' in %s" % (test["id"], path))
        seen.add(test["id"])
        test.setdefault("checks", [])
        test.setdefault("forbidden", [])
    return tests


def run_checks(answer, checks, forbidden):
    results = []
    passed = True
    for pattern in checks or []:
        ok = re.search(pattern, answer, re.IGNORECASE | re.DOTALL) is not None
        results.append({"pattern": pattern, "ok": ok})
        passed = passed and ok
    bad = []
    for pattern in forbidden or []:
        hit = re.search(pattern, answer, re.IGNORECASE | re.DOTALL) is not None
        if hit:
            passed = False
            bad.append(pattern)
    if not checks and not forbidden:
        return {"passed": None, "checks": results, "forbidden_hits": bad}
    return {"passed": passed, "checks": results, "forbidden_hits": bad}


# --------------------------------------------------------------------------
# Resultaatbestanden
# --------------------------------------------------------------------------

def new_result_file(machine, settings):
    return {
        "tool": "llm-bench",
        "version": TOOL_VERSION,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "machine": machine,
        "settings": settings,
        "entries": [],
    }


def db_path():
    env = os.environ.get("BENCHMARK_DB_PATH") or os.environ.get("BENCHMARK_DB")
    if env:
        return Path(env)
    return Path(DEFAULT_RESULTS_DIR) / DEFAULT_DB_NAME


def init_db(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created TEXT,
            hostname TEXT,
            machine_json TEXT,
            settings_json TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            model TEXT,
            device TEXT,
            backend TEXT,
            test_id TEXT,
            prompt TEXT,
            answer TEXT,
            auto_json TEXT,
            metrics_json TEXT,
            manual_json TEXT,
            error TEXT,
            run_at TEXT,
            model_params TEXT,
            model_family TEXT,
            model_quantization TEXT,
            thinking TEXT,
            resources_json TEXT,
            skipped INTEGER DEFAULT 0,
            FOREIGN KEY (run_id) REFERENCES runs(id)
        )
    """)
    conn.commit()


def get_db():
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    init_db(conn)
    return conn


def _entry_to_row(run_id, entry):
    return (
        run_id,
        entry.get("model"),
        entry.get("device"),
        entry.get("backend"),
        entry.get("test_id"),
        entry.get("prompt"),
        entry.get("answer"),
        json.dumps(entry.get("auto"), ensure_ascii=False) if entry.get("auto") is not None else None,
        json.dumps(entry.get("metrics"), ensure_ascii=False) if entry.get("metrics") is not None else None,
        json.dumps(entry.get("manual"), ensure_ascii=False) if entry.get("manual") is not None else None,
        entry.get("error"),
        entry.get("run_at"),
        entry.get("model_params"),
        entry.get("model_family"),
        entry.get("model_quantization"),
        entry.get("thinking"),
        json.dumps(entry.get("resources"), ensure_ascii=False) if entry.get("resources") is not None else None,
        1 if entry.get("skipped") else 0,
    )


def save_run_to_db(data):
    conn = get_db()
    cur = conn.execute(
        "INSERT INTO runs (created, hostname, machine_json, settings_json) VALUES (?, ?, ?, ?)",
        (data.get("created"), (data.get("machine") or {}).get("hostname"),
         json.dumps(data.get("machine"), ensure_ascii=False),
         json.dumps(data.get("settings"), ensure_ascii=False)),
    )
    run_id = cur.lastrowid
    for entry in data.get("entries", []):
        conn.execute(
            """INSERT INTO entries
            (run_id, model, device, backend, test_id, prompt, answer, auto_json, metrics_json,
             manual_json, error, run_at, model_params, model_family, model_quantization,
             thinking, resources_json, skipped)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            _entry_to_row(run_id, entry),
        )
    conn.commit()
    conn.close()
    return run_id


def save_entry_to_db(run_id, entry):
    conn = get_db()
    conn.execute(
        """INSERT INTO entries
        (run_id, model, device, backend, test_id, prompt, answer, auto_json, metrics_json,
         manual_json, error, run_at, model_params, model_family, model_quantization,
         thinking, resources_json, skipped)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        _entry_to_row(run_id, entry),
    )
    conn.commit()
    conn.close()


def load_runs_from_db():
    conn = get_db()
    runs = conn.execute("SELECT * FROM runs ORDER BY id").fetchall()
    datasets = []
    for run in runs:
        machine = json.loads(run["machine_json"]) if run["machine_json"] else {}
        settings = json.loads(run["settings_json"]) if run["settings_json"] else {}
        entries = []
        for row in conn.execute("SELECT * FROM entries WHERE run_id = ? ORDER BY id", (run["id"],)):
            entry = {
                "model": row["model"],
                "device": row["device"],
                "backend": row["backend"],
                "test_id": row["test_id"],
                "prompt": row["prompt"],
                "answer": row["answer"],
                "auto": json.loads(row["auto_json"]) if row["auto_json"] else None,
                "metrics": json.loads(row["metrics_json"]) if row["metrics_json"] else None,
                "manual": json.loads(row["manual_json"]) if row["manual_json"] else {"correctness": None, "completeness": None, "note": ""},
                "error": row["error"],
                "run_at": row["run_at"],
                "model_params": row["model_params"],
                "model_family": row["model_family"],
                "model_quantization": row["model_quantization"],
                "thinking": row["thinking"],
                "resources": json.loads(row["resources_json"]) if row["resources_json"] else None,
                "skipped": bool(row["skipped"]),
                "_db_id": row["id"],
            }
            entries.append(entry)
        datasets.append({
            "tool": "llm-bench",
            "version": TOOL_VERSION,
            "created": run["created"],
            "machine": machine,
            "settings": settings,
            "entries": entries,
            "_run_id": run["id"],
        })
    conn.close()
    return datasets


def update_entry_manual(db_id, manual):
    conn = get_db()
    conn.execute("UPDATE entries SET manual_json = ? WHERE id = ?",
                 (json.dumps(manual, ensure_ascii=False), db_id))
    conn.commit()
    conn.close()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    tmp.replace(path)


def load_result_file(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or "entries" not in data:
        raise SystemExit("%s is geen resultaatbestand van llm-bench." % path)
    return data


# --------------------------------------------------------------------------
# Rapport (HTML)
# --------------------------------------------------------------------------

def _esc(value):
    return html.escape("" if value is None else str(value))


def _num(value, digits=1, suffix=""):
    if value is None:
        return "&ndash;"
    return ("%." + str(digits) + "f%s") % (value, suffix)


def _avg(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


def _summary_rows(datasets):
    groups = {}
    for data in datasets:
        machine = data.get("machine") or {}
        for entry in data.get("entries", []):
            hostname = machine.get("hostname") or entry.get("device")
            key = (hostname, entry.get("model"))
            group = groups.get(key)
            if group is None:
                group = {
                    "machine": dict(machine, hostname=hostname),
                    "model": entry.get("model"),
                    "total": 0,
                    "errors": 0,
                    "skipped": 0,
                    "auto": 0,
                    "auto_pass": 0,
                    "auto_fail": 0,
                    "params": None,
                    "total_s": [],
                    "load_s": [],
                    "eval_rate": [],
                    "eval_tokens": [],
                    "correctness": [],
                    "completeness": [],
                }
                groups[key] = group
            if entry.get("skipped"):
                group["skipped"] += 1
                continue
            group["total"] += 1
            if entry.get("error"):
                group["errors"] += 1
                continue
            auto = (entry.get("auto") or {}).get("passed")
            if auto is True:
                group["auto"] += 1
                group["auto_pass"] += 1
            elif auto is False:
                group["auto"] += 1
                group["auto_fail"] += 1
            if group["params"] is None:
                group["params"] = entry.get("model_params")
            metrics = entry.get("metrics") or {}
            group["total_s"].append(metrics.get("total_s"))
            if metrics.get("load_s"):
                group["load_s"].append(metrics.get("load_s"))
            group["eval_rate"].append(metrics.get("eval_rate"))
            group["eval_tokens"].append(metrics.get("eval_tokens"))
            manual = entry.get("manual") or {}
            group["correctness"].append(manual.get("correctness"))
            group["completeness"].append(manual.get("completeness"))
    return list(groups.values())


def _badge(text, kind):
    return '<span class="badge %s">%s</span>' % (kind, _esc(text))


def render_report(datasets, out_path):
    out_path = Path(out_path)
    rows = _summary_rows(datasets)

    parts = []
    parts.append("<!doctype html><html lang='nl'><head><meta charset='utf-8'>")
    parts.append("<meta name='viewport' content='width=device-width, initial-scale=1'>")
    parts.append("<title>LLM benchmark-rapport</title><style>")
    parts.append("""
*{box-sizing:border-box}
:root{--bg:#0b1020;--bg2:#111827;--card:#151f32;--card2:#1b2640;--text:#e5e7eb;--muted:#94a3b8;--accent:#60a5fa;--accent2:#34d399;--danger:#f87171;--border:#26324a;--shadow:0 10px 30px rgba(0,0,0,.35)}
body.light{--bg:#f8fafc;--bg2:#eef2ff;--card:#ffffff;--card2:#f1f5f9;--text:#0f172a;--muted:#475569;--accent:#2563eb;--accent2:#059669;--danger:#dc2626;--border:#dbe3ef;--shadow:0 8px 24px rgba(15,23,42,.08)}
body{margin:0;padding:28px;font:15px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;background:radial-gradient(1200px 600px at 10% -10%,#1e3a8a33,transparent),radial-gradient(900px 500px at 100% 0%,#0ea5e922,transparent),var(--bg);color:var(--text);transition:background .25s,color .25s}
.topbar{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-bottom:22px}
h1{font-size:34px;margin:0;letter-spacing:-.03em;background:linear-gradient(90deg,var(--accent),var(--accent2));-webkit-background-clip:text;background-clip:text;color:transparent}
h2{font-size:20px;margin:34px 0 12px;padding-top:10px;border-top:1px solid var(--border);color:var(--text)}
.meta{color:var(--muted);font-size:13px;margin-bottom:20px}
.toggle{border:1px solid var(--border);background:var(--card);color:var(--text);border-radius:999px;padding:8px 14px;cursor:pointer;font:600 13px/1 inherit;box-shadow:var(--shadow)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:14px;margin:18px 0 10px}
.stat{background:linear-gradient(180deg,var(--card),var(--card2));border:1px solid var(--border);border-radius:16px;padding:16px 18px;box-shadow:var(--shadow)}
.stat .label{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.08em;font-weight:700}
.stat .value{font-size:28px;font-weight:800;margin-top:6px}
table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--border);border-radius:16px;overflow:hidden;box-shadow:var(--shadow);font-size:13.5px}
th,td{padding:11px 13px;text-align:left;border-bottom:1px solid var(--border);vertical-align:top}
th{background:var(--card2);font-weight:800;white-space:nowrap;color:var(--muted)}
th.sortable{cursor:pointer;user-select:none}
th.sortable:hover{color:var(--text)}
th.sortable::after{content:' \\2195';opacity:.4;font-size:11px}
th.sortable.asc::after{content:' \\2191';opacity:1}
th.sortable.desc::after{content:' \\2193';opacity:1}
td.num,th.num{text-align:right;white-space:nowrap}
tr:hover td{background:rgba(96,165,250,.06)}
.prompt{background:var(--card);border-left:5px solid var(--accent);padding:14px 18px;border-radius:0 14px 14px 0;margin:10px 0 14px;box-shadow:var(--shadow)}
.prompt .id{font-size:12px;color:var(--muted);margin-right:8px;font-weight:800;text-transform:uppercase;letter-spacing:.05em}
.card{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:16px 18px;margin-bottom:14px;box-shadow:var(--shadow)}
.card .head{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px}
.model{font-weight:800;font-size:16px}
.host{color:var(--muted);font-size:13px}
.badge{display:inline-block;padding:4px 11px;border-radius:999px;font-size:12px;font-weight:800}
.badge.ok{background:#14532d;color:#bbf7d0}
.badge.fail{background:#7f1d1d;color:#fecaca}
.badge.none{background:var(--card2);color:var(--muted)}
.badge.manual{background:#1e3a8a;color:#bfdbfe}
body.light .badge.ok{background:#dcfce7;color:#166534}
body.light .badge.fail{background:#fee2e2;color:#991b1b}
body.light .badge.none{background:#e5e7eb;color:#374151}
body.light .badge.manual{background:#dbeafe;color:#1d4ed8}
pre{white-space:pre-wrap;word-break:break-word;margin:10px 0;background:var(--card2);border:1px solid var(--border);border-radius:12px;padding:14px;font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.metrics{color:var(--muted);font-size:12.5px;margin-top:8px}
.metrics b{color:var(--text);font-weight:800}
.note{color:var(--text);font-size:13px;margin-top:8px}
details{margin-top:10px}
details summary{cursor:pointer;color:var(--accent);font-size:13px;font-weight:700}
details[open] summary{margin-bottom:10px}
.footer{margin-top:34px;color:var(--muted);font-size:12px;text-align:center}
""")
    parts.append("</style></head><body>")
    parts.append("<div class='topbar'><h1>LLM benchmark-rapport</h1><button id='themeBtn' class='toggle' title='Thema wisselen' onclick='toggleTheme()'>☾</button></div>")
    parts.append("<div class='meta'>Gemaakt op %s &middot; resultaatbestanden: %d &middot; modellen: %d</div>" % (
        _esc(datetime.datetime.now().strftime("%Y-%m-%d %H:%M")), len(datasets), len(rows)))

    total_tests = sum((row["total"] - row["errors"]) for row in rows)
    total_auto = sum(row["auto"] for row in rows)
    total_auto_pass = sum(row["auto_pass"] for row in rows)
    avg_rates = [r for row in rows for r in row["eval_rate"] if r is not None]
    avg_rate = (sum(avg_rates) / len(avg_rates)) if avg_rates else None
    parts.append("<div class='stats'>")
    parts.append("<div class='stat'><div class='label'>Modellen</div><div class='value'>%s</div></div>" % _esc(len(rows)))
    parts.append("<div class='stat'><div class='label'>Tests</div><div class='value'>%s</div></div>" % _esc(total_tests))
    parts.append("<div class='stat'><div class='label'>Auto-checks</div><div class='value'>%s/%s</div></div>" % (_esc(total_auto_pass), _esc(total_auto)))
    parts.append("<div class='stat'><div class='label'>Gem. tokens/s</div><div class='value'>%s</div></div>" % _esc(_plain(avg_rate, 1)))
    parts.append("</div>")

    parts.append("<h2>Model testen via API</h2>")
    parts.append("<div class='card'>")
    parts.append("<p>Met een draaiende centrale server (\"serve\") kan het rapport een model testen. De server voert de benchmark uit en slaat het resultaat in de database op.</p>")
    parts.append("<label style='color:var(--muted);font-weight:700;margin-right:8px'>Server-URL:</label>")
    parts.append("<input id='serverUrl' type='text' value='http://127.0.0.1:8799' style='width:40%;max-width:320px;padding:8px 10px;border-radius:10px;border:1px solid var(--border);background:var(--card2);color:var(--text);font:inherit;margin-right:8px'>")
    parts.append("<br><br>")
    parts.append("<input id='testModel' type='text' placeholder='bijv. qwen3-vl:4b-instruct' style='width:60%;max-width:420px;padding:10px 12px;border-radius:10px;border:1px solid var(--border);background:var(--card2);color:var(--text);font:inherit'>")
    parts.append(" <button class='toggle' onclick='testModelViaApi()'>Test via API</button>")
    parts.append(" <button class='toggle' onclick='testModel()'>Kopieer commando</button>")
    parts.append("<pre id='testStatus'>Klaar.</pre>")
    parts.append("<pre id='testCommand'>python3 benchmark.py run --models &lt;model&gt;</pre>")
    parts.append("</div>")

    # Toestellen
    devices = {}
    for row in rows:
        hostname = row["machine"].get("hostname") or "?"
        devices.setdefault(hostname, []).append(row)
    parts.append("<h2>Toestellen</h2>")
    parts.append("<table><thead><tr>")
    for head in ["Toestel", "CPU", "Cores", "RAM totaal", "CPU-load (gem.)", "RAM beschikbaar (gem.)", "Modellen"]:
        cls = " class='num'" if head not in ("Toestel",) else ""
        parts.append("<th%s>%s</th>" % (cls, _esc(head)))
    parts.append("</tr></thead><tbody>")
    for hostname, device_rows in devices.items():
        machine = device_rows[0]["machine"]
        cpu_loads = [r["machine"].get("cpu_load_percent") for r in device_rows]
        ram_avails = [r["machine"].get("available_ram_gb") for r in device_rows]
        avg_cpu = sum(v for v in cpu_loads if v is not None) / len([v for v in cpu_loads if v is not None]) if any(v is not None for v in cpu_loads) else None
        avg_ram = sum(v for v in ram_avails if v is not None) / len([v for v in ram_avails if v is not None]) if any(v is not None for v in ram_avails) else None
        parts.append("<tr>")
        parts.append("<td><b>%s</b></td>" % _esc(hostname))
        parts.append("<td>%s</td>" % _esc(machine.get("cpu") or "-"))
        parts.append("<td class='num'>%s</td>" % _esc(machine.get("cores") or "-"))
        parts.append("<td class='num'>%s GB</td>" % _esc(machine.get("ram_gb") or "-"))
        parts.append("<td class='num'>%s%%</td>" % _esc("-" if avg_cpu is None else round(avg_cpu, 1)))
        parts.append("<td class='num'>%s GB</td>" % _esc("-" if avg_ram is None else round(avg_ram, 1)))
        parts.append("<td class='num'>%s</td>" % _esc(len(device_rows)))
        parts.append("</tr>")
    parts.append("</tbody></table>")

    # Beste model per toestel
    parts.append("<h2>Beste model per toestel</h2>")
    parts.append("<table><thead><tr>")
    for head in ["Toestel", "Model", "Auto-check", "Tokens/s", "Totaal (s)"]:
        cls = " class='num'" if head not in ("Toestel", "Model") else ""
        parts.append("<th%s>%s</th>" % (cls, _esc(head)))
    parts.append("</tr></thead><tbody>")
    for hostname, device_rows in devices.items():
        best = max(device_rows, key=lambda r: (r["auto_pass"], _avg(r["eval_rate"]) or 0))
        avg_rate = _avg(best["eval_rate"])
        avg_total = _avg(best["total_s"])
        parts.append("<tr>")
        parts.append("<td><b>%s</b></td>" % _esc(hostname))
        parts.append("<td><b>%s</b></td>" % _esc(best["model"]))
        parts.append("<td class='num'>%s/%s</td>" % (_esc(best["auto_pass"]), _esc(best["auto"])))
        parts.append("<td class='num'>%s</td>" % _esc("-" if avg_rate is None else round(avg_rate, 1)))
        parts.append("<td class='num'>%s</td>" % _esc("-" if avg_total is None else round(avg_total, 1)))
        parts.append("</tr>")
    parts.append("</tbody></table>")

    # Filter
    parts.append("<h2>Filter</h2>")
    parts.append("<div class='card'>")
    parts.append("<label for='deviceFilter' style='color:var(--muted);font-weight:700;margin-right:8px'>Toestel:</label>")
    parts.append("<select id='deviceFilter' onchange='filterDevice()' style='padding:8px 10px;border-radius:10px;border:1px solid var(--border);background:var(--card2);color:var(--text);font:inherit'>")
    parts.append("<option value='all'>Alle toestellen</option>")
    for hostname in devices:
        parts.append("<option value='%s'>%s</option>" % (_esc(hostname), _esc(hostname)))
    parts.append("</select>")
    parts.append("<label style='color:var(--muted);font-weight:700;margin-left:16px;cursor:pointer'><input type='checkbox' id='showHidden' onchange='applyHidden()' style='vertical-align:middle;margin-right:6px'>Toon overgeslagen en modellen met fouten</label></div>")

    # Samenvatting
    parts.append("<h2>Overzicht modellen</h2><table><thead><tr>")
    headers = ["Toestel", "Model", "Parameters", "Tests", "Auto-check", "Totaal (s)", "Tokens/s", "Output-tokens",
               "Laadtijd (s)", "Correctheid (0-5)", "Volledigheid (0-5)", "Actie"]
    for head in headers:
        cls = " class='num'" if head not in ("Toestel", "Model") else ""
        parts.append("<th%s>%s</th>" % (cls, _esc(head)))
    parts.append("</tr></thead><tbody>")
    for row in rows:
        machine = row["machine"]
        if row.get("skipped"):
            tests_text = "overgeslagen"
        else:
            tests_text = str(row["total"] - row["errors"])
            if row["errors"]:
                tests_text += " (+%d fout)" % row["errors"]
        auto_text = "%d/%d" % (row["auto_pass"], row["auto"])
        if row["auto_fail"]:
            auto_text += " &middot; %d fout" % row["auto_fail"]
        hostname = machine.get("hostname") or "?"
        hidden_attr = " data-hidden='1'" if (row.get("skipped") or row["errors"]) else ""
        parts.append("<tr data-device='%s'%s>" % (_esc(hostname), hidden_attr))
        device_cell = "<b>%s</b><br><span class='host'>%s</span>" % (
            _esc(hostname), _esc(machine_label(machine)))
        backend = machine.get("backend")
        if backend and backend != "ollama":
            device_cell += "<br><span class='host'>via %s op %s</span>" % (
                _esc(backend.capitalize()), _esc(machine.get("backend_url")))
        elif machine.get("ollama_local") is False:
            device_cell += "<br><span class='host'>via Ollama op %s</span>" % _esc(machine.get("ollama_url"))
        parts.append("<td>%s</td>" % device_cell)
        parts.append("<td><b>%s</b></td>" % _esc(row["model"]))
        parts.append("<td class='num'>%s</td>" % _esc(row.get("params") or "-"))
        parts.append("<td class='num'>%s</td>" % _esc(tests_text))
        parts.append("<td class='num'>%s</td>" % auto_text)
        parts.append("<td class='num'>%s</td>" % _num(_avg(row["total_s"]), 1))
        parts.append("<td class='num'>%s</td>" % _num(_avg(row["eval_rate"]), 1))
        parts.append("<td class='num'>%s</td>" % _num(_avg(row["eval_tokens"]), 0))
        parts.append("<td class='num'>%s</td>" % _num(_avg(row["load_s"]), 2))
        parts.append("<td class='num'>%s</td>" % _num(_avg(row["correctness"]), 1))
        parts.append("<td class='num'>%s</td>" % _num(_avg(row["completeness"]), 1))
        parts.append("<td class='num'><button class='toggle' data-model='%s' onclick='testModelWithName(this.dataset.model)'>Test</button> <button class='toggle' data-model='%s' onclick='deleteModelViaApi(this.dataset.model)'>Verwijder</button></td>" % (_esc(row["model"]), _esc(row["model"])))
        parts.append("</tr>")
    parts.append("</tbody></table>")

    # Antwoorden per test
    tests_order = []
    entries_by_test = {}
    for data in datasets:
        machine = data.get("machine") or {}
        for entry in data.get("entries", []):
            test_id = entry.get("test_id") or "(geen test)"
            if test_id not in entries_by_test:
                tests_order.append(test_id)
                entries_by_test[test_id] = []
            entries_by_test[test_id].append((machine, entry))

    for test_id in tests_order:
        items = entries_by_test[test_id]
        prompt = next((e.get("prompt") for _, e in items if e.get("prompt")), "")
        parts.append("<h2>%s</h2>" % _esc(test_id))
        parts.append("<div class='prompt'><span class='id'>Vraag</span>%s</div>" % _esc(prompt))
        for machine, entry in items:
            card_host = (machine.get("hostname") if isinstance(machine, dict) else None) or entry.get("device") or "?"
            hidden_attr = " data-hidden='1'" if entry.get("error") else ""
            parts.append("<div class='card' data-device='%s'%s><div class='head'>" % (_esc(card_host), hidden_attr))
            parts.append("<span class='model'>%s</span>" % _esc(entry.get("model")))
            if entry.get("model_params"):
                parts.append("<span class='host'>&middot; %s params</span>" % _esc(entry.get("model_params")))
            host_line = "op %s (%s)" % (
                _esc(machine.get("hostname") or entry.get("device") or "?"),
                _esc(machine_label(machine)))
            backend = machine.get("backend") or entry.get("backend")
            if backend and backend != "ollama":
                host_line += " via %s op %s" % (
                    _esc(str(backend).capitalize()), _esc(machine.get("backend_url")))
            elif machine.get("ollama_local") is False:
                host_line += " via Ollama op %s" % _esc(machine.get("ollama_url"))
            parts.append("<span class='host'>%s</span>" % host_line)
            if entry.get("error"):
                parts.append(_badge("fout", "fail"))
            else:
                auto = entry.get("auto") or {}
                passed = auto.get("passed")
                if passed is True:
                    parts.append(_badge("auto-check geslaagd", "ok"))
                elif passed is False:
                    parts.append(_badge("auto-check mislukt", "fail"))
                manual = entry.get("manual") or {}
                c, v = manual.get("correctness"), manual.get("completeness")
                if c is not None or v is not None:
                    parts.append(_badge("handmatig: correctheid %s, volledigheid %s" % (
                        "-" if c is None else c, "-" if v is None else v), "manual"))
            parts.append("</div>")
            if entry.get("error"):
                parts.append("<pre>%s</pre>" % _esc(entry.get("error")))
                parts.append("</div>")
                continue
            parts.append("<details><summary>Toon antwoord</summary><pre>%s</pre></details>" % _esc(entry.get("answer")))
            metrics = entry.get("metrics") or {}
            parts.append(
                "<div class='metrics'>totaal <b>%s s</b> &middot; laden <b>%s s</b> &middot; "
                "prompt <b>%s tok</b> (%s tok/s) &middot; antwoord <b>%s tok</b> (%s tok/s) &middot; "
                "wandklok <b>%s s</b></div>" % (
                    _num(metrics.get("total_s"), 2), _num(metrics.get("load_s"), 3),
                    _esc(metrics.get("prompt_tokens")), _num(metrics.get("prompt_rate"), 1),
                    _esc(metrics.get("eval_tokens")), _num(metrics.get("eval_rate"), 1),
                    _num(metrics.get("wall_s"), 1)))
            resources = entry.get("resources") or {}
            cpu = resources.get("cpu_load_percent")
            ram = resources.get("available_ram_gb")
            if cpu is not None or ram is not None:
                cpu_text = "-" if cpu is None else ("%s%%" % cpu)
                ram_text = "-" if ram is None else ("%s GB" % ram)
                parts.append(
                    "<div class='metrics'>Bij test: CPU-load <b>%s</b> &middot; "
                    "beschikbare RAM <b>%s</b></div>" % (
                        _esc(cpu_text), _esc(ram_text)))
            auto = entry.get("auto") or {}
            checks = auto.get("checks") or []
            if checks or auto.get("forbidden_hits"):
                parts.append("<details><summary>Auto-check details</summary><div class='metrics'>")
                for check in checks:
                    mark = "&#10004;" if check.get("ok") else "&#10008;"
                    parts.append("<div>%s <code>%s</code></div>" % (mark, _esc(check.get("pattern"))))
                for pattern in auto.get("forbidden_hits") or []:
                    parts.append("<div>&#10008; verboden patroon gevonden: <code>%s</code></div>" % _esc(pattern))
                parts.append("</div></details>")
            manual = entry.get("manual") or {}
            if manual.get("note"):
                parts.append("<div class='note'>Notitie: %s</div>" % _esc(manual.get("note")))
            parts.append("</div>")

    parts.append("<script>function toggleTheme(){var light=document.body.classList.toggle('light');localStorage.setItem('theme',light?'light':'dark');document.getElementById('themeBtn').textContent=light?'☼':'☾';}if(localStorage.getItem('theme')==='light'){document.body.classList.add('light');document.getElementById('themeBtn').textContent='☼';}function testModel(){var m=document.getElementById('testModel').value.trim();if(!m){alert('Vul een modelnaam in.');return;}var cmd='python3 benchmark.py run --models '+m;document.getElementById('testCommand').textContent=cmd;if(navigator.clipboard&&navigator.clipboard.writeText){navigator.clipboard.writeText(cmd).then(function(){document.getElementById('testStatus').textContent='Commando gekopieerd: '+cmd;}).catch(function(){document.getElementById('testStatus').textContent='Kopieer handmatig: '+cmd;});}else{document.getElementById('testStatus').textContent='Kopieer handmatig: '+cmd;}}function testModelViaApi(){var m=document.getElementById('testModel').value.trim();if(!m){alert('Vul een modelnaam in.');return;}var base=document.getElementById('serverUrl').value.trim().replace(/\\/$/,'');document.getElementById('testStatus').textContent='Bezig met starten...';fetch(base+'/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:m})}).then(function(r){return r.json();}).then(function(d){document.getElementById('testStatus').textContent='Gestart: '+ (d.model||m) + ' (run ' + (d.run_id||'?') + '). Ververs het rapport straks.';}).catch(function(e){document.getElementById('testStatus').textContent='API mislukt: '+e+'. Gebruik het commando hieronder.';});}function testModelWithName(m){document.getElementById('testModel').value=m;testModel();}function deleteModelViaApi(m){if(!confirm('Model '+m+' verwijderen van deze server?'))return;var base=document.getElementById('serverUrl').value.trim().replace(/\\/$/,'');document.getElementById('testStatus').textContent='Bezig met verwijderen...';fetch(base+'/delete-model',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:m})}).then(function(r){return r.json();}).then(function(d){document.getElementById('testStatus').textContent=(d.status||'klaar')+': '+ (d.model||m) + (d.output?' - '+d.output:'');}).catch(function(e){document.getElementById('testStatus').textContent='API mislukt: '+e;});}function applyFilters(){var v=document.getElementById('deviceFilter').value;var showHidden=document.getElementById('showHidden').checked;document.querySelectorAll('tr[data-device], .card[data-device]').forEach(function(el){var okDevice=(v==='all'||el.dataset.device===v);var okHidden=showHidden||el.dataset.hidden!=='1';el.style.display=(okDevice&&okHidden)?'':'none';});}function filterDevice(){applyFilters();}function applyHidden(){applyFilters();}applyFilters();</script>")
    parts.append("""<script>
(function(){
  function cellText(row, idx){
    var cell = row.cells[idx];
    return cell ? cell.textContent.replace(/\\s+/g, ' ').trim() : '';
  }
  function sortKey(text){
    var t = text.trim();
    var m = t.match(/^(\\d+(?:[.,]\\d+)?)\\s*\\/\\s*(\\d+)/);
    if(m){ return parseFloat(m[1].replace(',', '.')) * 1000 + parseFloat(m[2]); }
    if(t === '-' || t === ''){ return null; }
    var n = t.replace(',', '.').match(/^-?\\d+(?:\\.\\d+)?$/);
    if(n){ return parseFloat(n[0]); }
    return null;
  }
  function sortTable(table, idx, dir){
    var tbody = table.tBodies[0];
    if(!tbody) return;
    var rows = Array.prototype.slice.call(tbody.rows);
    rows.sort(function(a, b){
      var ta = cellText(a, idx), tb = cellText(b, idx);
      var ka = sortKey(ta), kb = sortKey(tb);
      if(ka !== null && kb !== null && ka !== kb){ return (ka - kb) * dir; }
      if(ka !== null && kb === null){ return -1 * dir; }
      if(ka === null && kb !== null){ return 1 * dir; }
      return ta.localeCompare(tb, 'nl', {numeric:true}) * dir;
    });
    for(var i = 0; i < rows.length; i++){ tbody.appendChild(rows[i]); }
  }
  var tables = document.querySelectorAll('table');
  for(var t = 0; t < tables.length; t++){
    (function(table){
      var ths = table.querySelectorAll('thead th');
      for(var i = 0; i < ths.length; i++){
        (function(th, idx){
          th.classList.add('sortable');
          th.title = 'Klik om te sorteren';
          th.addEventListener('click', function(){
            var dir = th.classList.contains('asc') ? -1 : 1;
            for(var j = 0; j < ths.length; j++){ ths[j].classList.remove('asc', 'desc'); }
            th.classList.add(dir === 1 ? 'asc' : 'desc');
            sortTable(table, idx, dir);
          });
        })(ths[i], i);
      }
    })(tables[t]);
  }
})();
</script>""")
    parts.append("</body></html>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(parts), encoding="utf-8")
    return out_path


# --------------------------------------------------------------------------
# Console-tabel
# --------------------------------------------------------------------------

def print_summary(datasets):
    rows = _summary_rows(datasets)
    if not rows:
        return
    header = "%-22s %-40s %5s %7s %8s %9s %9s %8s" % (
        "Toestel", "Model", "Tests", "Auto", "Tijd(s)", "Tokens/s", "Ouit tok", "Correct")
    print()
    print(header)
    print("-" * len(header))
    for row in rows:
        auto_text = "%d/%d" % (row["auto_pass"], row["auto"])
        name = (row["machine"].get("hostname") or "?")[:22]
        model = row["model"] or "?"
        if len(model) > 40:
            model = model[:37] + "..."
        print("%-22s %-40s %5d %7s %8s %9s %9s %8s" % (
            name, model, row["total"] - row["errors"], auto_text,
            _plain(_avg(row["total_s"]), 1), _plain(_avg(row["eval_rate"]), 1),
            _plain(_avg(row["eval_tokens"]), 0), _plain(_avg(row["correctness"]), 1)))


def _plain(value, digits):
    if value is None:
        return "-"
    return ("%." + str(digits) + "f") % value


# --------------------------------------------------------------------------
# Commando's
# --------------------------------------------------------------------------

def cmd_list(args):
    backend = getattr(args, "backend", "ollama") or "ollama"
    if backend == "ollama":
        base = normalize_url(args.ollama)
        try:
            models = list_models(base)
        except RuntimeError as exc:
            raise SystemExit(str(exc))
        if not models:
            print("Geen modellen gevonden op %s." % base)
            return
        print("%-55s %8s  %s" % ("MODEL", "GB", "AANGEPAST"))
        for model in models:
            print("%-55s %8.2f  %s" % (model["name"], model["size_gb"], model["modified"]))
    else:
        base = normalize_url(getattr(args, "base_url", None),
                             default_port=BACKEND_DEFAULT_PORT[backend])
        try:
            models = list_models_openai(base)
        except RuntimeError as exc:
            raise SystemExit(str(exc))
        if not models:
            print("Geen modellen gevonden op %s." % base)
            return
        print("%-55s" % "MODEL")
        for name in models:
            print("%-55s" % name)


def cmd_run(args):
    backend = getattr(args, "backend", "ollama") or "ollama"
    if backend == "ollama":
        base = normalize_url(args.ollama)
    else:
        base = normalize_url(getattr(args, "base_url", None),
                             default_port=BACKEND_DEFAULT_PORT[backend])
    try:
        tests = load_tests(args.tests)
    except FileNotFoundError:
        raise SystemExit("Testbestand '%s' niet gevonden." % args.tests)
    try:
        if backend == "ollama":
            installed = [m["name"] for m in list_models(base)]
        else:
            installed = list_models_openai(base)
    except RuntimeError as exc:
        raise SystemExit(str(exc))

    if args.all:
        models = installed
    else:
        models = args.models or []
    if not models:
        raise SystemExit("Geef een of meer modellen op met --models, of gebruik --all.")
    if not models:
        raise SystemExit("Geen modellen opgegeven.")

    machine = machine_info(base, backend=backend, device_name=getattr(args, "device_name", None))
    remote = not machine.get("backend_local", True)
    settings = {
        "tests_file": str(args.tests),
        "temperature": args.temperature,
        "timeout_s": args.timeout,
        "backend": backend,
    }
    data = new_result_file(machine, settings)
    print("Toestel: %s (%s)" % (machine["hostname"], machine_label(machine)))
    backend_name = backend.capitalize()
    version = machine.get("ollama_version") if backend == "ollama" else machine.get("backend_version")
    print("%s:   %s (versie %s)" % (backend_name, base, version or "?"))
    if remote:
        print("LET OP: %s draait op %s, niet op dit toestel." % (backend_name, base))
        print("        De tijd en tokens/s komen van die server. De hardware-info is van dit toestel.")
    print("Tests:   %d uit %s" % (len(tests), args.tests))
    print("Model:   %d" % len(models))
    print("Database: %s" % db_path())
    start_resources = resource_snapshot()
    print("CPU-load: %s%%  Beschikbare RAM: %s GB" % (
        "-" if start_resources["cpu_load_percent"] is None else start_resources["cpu_load_percent"],
        "-" if start_resources["available_ram_gb"] is None else start_resources["available_ram_gb"]))
    if start_resources["cpu_load_percent"] is not None and start_resources["cpu_load_percent"] > 80:
        print("LET OP: hoge CPU-belasting kan de benchmarkresultaten vertekenen.")
    if start_resources["available_ram_gb"] is not None and start_resources["available_ram_gb"] < 2:
        print("LET OP: weinig beschikbaar RAM kan de benchmarkresultaten vertekenen.")

    try:
        for model in models:
            print("\n=== %s ===" % model)
            if model not in installed and backend == "ollama" and not getattr(args, "no_pull", False):
                print("  Model ontbreekt, downloaden via Ollama...")
                try:
                    pull_model(base, model)
                    installed = [m["name"] for m in list_models(base)]
                except Exception as exc:
                    print("  Download mislukt: %s" % exc)
            resolved = resolve_model_name(model, installed)
            if resolved and resolved != model:
                print("  Gebruik bestaand model: %s" % resolved)
                model = resolved
            if model not in installed:
                message = "Model '%s' staat niet op de %s-server. Beschikbaar: %s" % (
                    model, backend_name, ", ".join(installed) or "(geen)")
                print("  OVERGESLAGEN: " + message)
                for test in tests:
                    entry = {
                        "model": model, "device": machine["hostname"],
                        "backend": backend,
                        "test_id": test["id"], "prompt": test["prompt"],
                        "answer": None, "auto": None, "metrics": None,
                        "manual": {"correctness": None, "completeness": None, "note": ""},
                        "error": message,
                        "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
                        "model_params": parse_params_from_name(model),
                        "model_family": None,
                        "model_quantization": None,
                        "resources": resource_snapshot(),
                        "skipped": True,
                    }
                    data["entries"].append(entry)
                continue

            if backend == "ollama":
                info = get_model_info(base, model)
            else:
                info = None
            model_params = (info or {}).get("parameter_size") if info else parse_params_from_name(model)
            model_family = (info or {}).get("family") if info else None
            model_quant = (info or {}).get("quantization_level") if info else None

            if backend == "ollama":
                unload_model(base, model)
            else:
                unload_model_openai(base, model)
            for test in tests:
                sys.stdout.write("  %-14s ... " % test["id"])
                sys.stdout.flush()
                test_resources = resource_snapshot()
                try:
                    if backend == "ollama":
                        raw, wall = generate(base, model, test["prompt"], args.temperature, args.timeout)
                        answer = raw.get("response") or ""
                        entry_metrics = extract_metrics(raw, wall)
                        thinking = raw.get("thinking")
                    else:
                        raw, wall = generate_openai(base, model, test["prompt"], args.temperature, args.timeout)
                        answer = extract_answer_openai(raw)
                        entry_metrics = extract_metrics_openai(raw, wall)
                        thinking = None
                    entry = {
                        "model": model,
                        "device": machine["hostname"],
                        "backend": backend,
                        "test_id": test["id"],
                        "prompt": test["prompt"],
                        "answer": answer,
                        "auto": run_checks(answer, test.get("checks"), test.get("forbidden")),
                        "metrics": entry_metrics,
                        "manual": {"correctness": None, "completeness": None, "note": ""},
                        "error": None,
                        "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
                        "model_params": model_params,
                        "model_family": model_family,
                        "model_quantization": model_quant,
                        "resources": test_resources,
                    }
                    if thinking:
                        entry["thinking"] = thinking
                    metrics = entry["metrics"]
                    print("%s  %s s, %.1f tok/s, %s tok" % (
                        {True: "OK", False: "FAIL", None: "--"}[entry["auto"]["passed"]],
                        _plain(metrics["total_s"], 1), metrics["eval_rate"] or 0,
                        metrics["eval_tokens"]))
                except RuntimeError as exc:
                    error_message = friendly_error(exc)
                    entry = {
                        "model": model, "device": machine["hostname"],
                        "backend": backend,
                        "test_id": test["id"], "prompt": test["prompt"],
                        "answer": None, "auto": None, "metrics": None,
                        "manual": {"correctness": None, "completeness": None, "note": ""},
                        "error": error_message,
                        "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
                        "model_params": model_params,
                        "model_family": model_family,
                        "model_quantization": model_quant,
                        "resources": test_resources,
                    }
                    print("FOUT: %s" % error_message)
                data["entries"].append(entry)
            if backend == "ollama":
                unload_model(base, model)
            else:
                unload_model_openai(base, model)
    except KeyboardInterrupt:
        print("\nGestopt. Tot nu toe behaalde resultaten zijn bewaard.")
        try:
            save_run_to_db(data)
        except Exception:
            pass

    print_summary([data])
    if not args.no_report:
        report_path = Path(args.out) if args.out else Path(DEFAULT_RESULTS_DIR) / "report.html"
        if report_path.suffix.lower() == ".json":
            report_path = report_path.with_suffix(".html")
        render_report(load_runs_from_db(), report_path)
        print("\nRapport: %s" % report_path)
    central_url = getattr(args, "central_url", None) or os.environ.get("BENCHMARK_CENTRAL_URL")
    if central_url:
        try:
            req = urllib.request.Request(
                central_url.rstrip("/") + "/submit",
                data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            run_id = result.get("run_id")
            print("Verstuurd naar centrale database (run %s) via %s" % (run_id, central_url))
        except Exception as exc:
            print("Versturen naar centrale database mislukt: %s" % exc)
            print("Lokaal opgeslagen in %s" % db_path())
            run_id = save_run_to_db(data)
            print("Resultaten: %s (run %d)" % (db_path(), run_id))
    else:
        run_id = save_run_to_db(data)
        print("Resultaten: %s (run %d)" % (db_path(), run_id))
    print("Beoordeel antwoorden handmatig met: python3 %s review" % os.path.basename(__file__))


def _parse_score(text):
    text = text.strip()
    if text == "":
        return None
    try:
        value = int(text)
    except ValueError:
        return "invalid"
    if 0 <= value <= 5:
        return value
    return "invalid"


def cmd_review(args):
    datasets = load_runs_from_db()
    if not datasets:
        json_files = sorted(str(p) for p in Path(DEFAULT_RESULTS_DIR).glob("*.json"))
        datasets = [load_result_file(p) for p in json_files]
    entries = [entry for data in datasets for entry in data.get("entries", [])]
    todo = [e for e in entries
            if not e.get("error") and (
                (e.get("manual") or {}).get("correctness") is None
                or (e.get("manual") or {}).get("completeness") is None)]
    if args.all:
        todo = [e for e in entries if not e.get("error")]
    if not todo:
        print("Alle antwoorden zijn al beoordeeld.")
    else:
        print("Beoordeel %d antwoord(en). Score 0-5. Enter = overslaan, q = stoppen." % len(todo))
        stopped = False
        for index, entry in enumerate(todo, 1):
            manual = entry.setdefault("manual", {"correctness": None, "completeness": None, "note": ""})
            print("\n" + "=" * 70)
            print("[%d/%d] %s  -  %s" % (index, len(todo), entry.get("model"), entry.get("test_id")))
            print("Vraag: %s" % entry.get("prompt"))
            print("-" * 70)
            print(entry.get("answer") or "")
            print("-" * 70)
            for field, label in (("correctness", "Correctheid 0-5"), ("completeness", "Volledigheid 0-5")):
                while True:
                    try:
                        raw = input("%s: " % label)
                    except EOFError:
                        raw = "q"
                    if raw.strip().lower() in ("q", "quit", "stop"):
                        stopped = True
                        break
                    value = _parse_score(raw)
                    if value == "invalid":
                        print("Geef een geheel getal van 0 tot 5, of Enter om over te slaan.")
                        continue
                    manual[field] = value
                    break
                if stopped:
                    break
            if stopped:
                break
            try:
                note = input("Notitie (optioneel): ").strip()
            except EOFError:
                note = ""
            if note:
                manual["note"] = note
            if entry.get("_db_id"):
                update_entry_manual(entry["_db_id"], manual)
        if stopped:
            print("\nGestopt. Beoordeelde antwoorden zijn bewaard.")
    datasets = load_runs_from_db() or datasets
    report_path = Path(args.out) if args.out else Path(DEFAULT_RESULTS_DIR) / "report.html"
    render_report(datasets, report_path)
    print_summary(datasets)
    print("\nRapport: %s" % report_path)


def cmd_report(args):
    result_paths = list(args.results or [])
    if result_paths:
        datasets = [load_result_file(p) for p in result_paths]
    else:
        datasets = load_runs_from_db()
        if not datasets:
            result_paths = sorted(str(p) for p in Path(DEFAULT_RESULTS_DIR).glob("*.json"))
            datasets = [load_result_file(p) for p in result_paths]
    if not datasets:
        raise SystemExit("Geen resultaten gevonden in de database of %s." % DEFAULT_RESULTS_DIR)
    out = Path(args.out) if args.out else Path(DEFAULT_RESULTS_DIR) / "report.html"
    render_report(datasets, out)
    print_summary(datasets)
    print("\nRapport: %s" % out)


def cmd_migrate(args):
    json_files = sorted(Path(DEFAULT_RESULTS_DIR).glob("*.json"))
    if not json_files:
        print("Geen JSON-resultaten gevonden om over te zetten.")
        return
    conn = get_db()
    imported = 0
    skipped = 0
    for path in json_files:
        try:
            data = load_result_file(path)
        except Exception as exc:
            print("Overgeslagen %s: %s" % (path, exc))
            continue
        created = data.get("created")
        hostname = (data.get("machine") or {}).get("hostname")
        exists = conn.execute(
            "SELECT 1 FROM runs WHERE created = ? AND hostname = ?", (created, hostname)
        ).fetchone()
        if exists:
            skipped += 1
            continue
        cur = conn.execute(
            "INSERT INTO runs (created, hostname, machine_json, settings_json) VALUES (?, ?, ?, ?)",
            (created, hostname, json.dumps(data.get("machine"), ensure_ascii=False),
             json.dumps(data.get("settings"), ensure_ascii=False)),
        )
        run_id = cur.lastrowid
        for entry in data.get("entries", []):
            conn.execute(
                """INSERT INTO entries
                (run_id, model, device, backend, test_id, prompt, answer, auto_json, metrics_json,
                 manual_json, error, run_at, model_params, model_family, model_quantization,
                 thinking, resources_json, skipped)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                _entry_to_row(run_id, entry),
            )
        imported += 1
    conn.commit()
    conn.close()
    print("Overgezet: %d bestand(en). Overgeslagen (al aanwezig): %d." % (imported, skipped))
    if imported:
        for path in json_files:
            # remove only if corresponding data is in DB
            pass
    # remove JSON files after successful import
    if imported or skipped == len(json_files):
        for path in json_files:
            try:
                path.unlink()
            except OSError:
                pass
        print("JSON-bestanden verwijderd.")


def _run_model_background(model):
    cmd = [sys.executable, str(Path(__file__).resolve()), "run", "--models", model, "--no-report"]
    env = os.environ.copy()
    try:
        subprocess.Popen(cmd, cwd=str(Path(__file__).resolve().parent), env=env)
    except Exception:
        pass


class CentralHandler(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send(self, status, payload, content_type="application/json"):
        if content_type == "application/json":
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        else:
            body = payload
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "database": str(db_path())})
        elif self.path == "/" or self.path.startswith("/report"):
            try:
                report_path = Path(DEFAULT_RESULTS_DIR) / "report.html"
                render_report(load_runs_from_db(), report_path)
                body = report_path.read_bytes()
                self._send(200, body, content_type="text/html; charset=utf-8")
            except Exception as exc:
                self._send(500, {"error": str(exc)})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/submit":
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send(400, {"error": "invalid json"})
                return
            try:
                run_id = save_run_to_db(data)
            except Exception as exc:
                self._send(500, {"error": str(exc)})
                return
            self._send(200, {"run_id": run_id})
            return
        if self.path == "/run":
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send(400, {"error": "invalid json"})
                return
            model = str(data.get("model", "")).strip()
            if not model or not re.match(r"^[A-Za-z0-9._:/-]+$", model):
                self._send(400, {"error": "invalid model name"})
                return
            threading.Thread(target=_run_model_background, args=(model,), daemon=True).start()
            self._send(202, {"status": "started", "model": model})
            return
        if self.path == "/delete-model":
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send(400, {"error": "invalid json"})
                return
            model = str(data.get("model", "")).strip()
            if not model or not re.match(r"^[A-Za-z0-9._:/-]+$", model):
                self._send(400, {"error": "invalid model name"})
                return
            try:
                result = subprocess.run(["ollama", "rm", model], capture_output=True, text=True, timeout=180)
            except Exception as exc:
                self._send(500, {"error": str(exc)})
                return
            if data.get("delete_results"):
                conn = get_db()
                conn.execute("DELETE FROM entries WHERE model = ?", (model,))
                conn.execute("DELETE FROM runs WHERE id NOT IN (SELECT DISTINCT run_id FROM entries)")
                conn.commit()
                conn.close()
            self._send(200, {
                "status": "deleted" if result.returncode == 0 else "failed",
                "model": model,
                "returncode": result.returncode,
                "output": (result.stdout or "") + (result.stderr or ""),
            })
            return
        self._send(404, {"error": "not found"})

    def log_message(self, format, *args):
        return

    def log_message(self, format, *args):
        return


def cmd_serve(args):
    host = args.host or "127.0.0.1"
    port = args.port
    print("Centrale database-server gestart op http://%s:%d" % (host, port))
    print("Database: %s" % db_path())
    print("Stop met Ctrl+C.")
    httpd = ThreadingHTTPServer((host, port), CentralHandler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServer gestopt.")
    finally:
        httpd.server_close()


def build_parser():
    parser = argparse.ArgumentParser(
        prog="benchmark.py",
        description="Test Ollama-modellen op eigen hardware met eigen testvragen.")
    parser.add_argument("--ollama", default=os.environ.get("OLLAMA_HOST"),
                        help="Ollama-adres, bijvoorbeeld http://192.168.1.20:11434 "
                             "(standaard: OLLAMA_HOST of http://127.0.0.1:11434)")
    parser.add_argument("--backend", choices=BACKENDS, default="ollama",
                        help="backend om te testen: ollama (standaard), splash of sushi")
    parser.add_argument("--base-url", default=None,
                        help="basis-URL van de backend (splash: http://127.0.0.1:8000, "
                             "sushi: http://127.0.0.1:12345)")
    parser.add_argument("--db", default=None,
                        help="pad naar de SQLite-database (standaard: results/benchmark.db)")
    parser.add_argument("--central-url", default=None,
                        help="URL van de centrale database-server, bijv. http://mac-mini:8799")
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="start een centrale database-server voor meerdere toestellen")
    p_serve.add_argument("--host", default="0.0.0.0", help="host om op te luisteren (standaard: 0.0.0.0)")
    p_serve.add_argument("--port", type=int, default=8799, help="poort (standaard: 8799)")
    p_serve.set_defaults(func=cmd_serve)

    p_list = sub.add_parser("list", help="laat de beschikbare modellen zien")
    p_list.set_defaults(func=cmd_list)

    p_run = sub.add_parser("run", help="voer tests uit op modellen")
    p_run.add_argument("--models", nargs="+", help="een of meer modelnamen, bijvoorbeeld qwen3-vl:4b-instruct")
    p_run.add_argument("--all", action="store_true", help="test alle modellen op de Ollama-server")
    p_run.add_argument("--tests", default=DEFAULT_TESTS, help="testbestand (standaard: %s)" % DEFAULT_TESTS)
    p_run.add_argument("--temperature", type=float, default=0.0, help="temperatuur (standaard: 0)")
    p_run.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT,
                       help="time-out per aanvraag in seconden (standaard: %d)" % DEFAULT_TIMEOUT)
    p_run.add_argument("--out", help="pad voor het resultaatbestand (.json)")
    p_run.add_argument("--no-report", action="store_true", help="geen HTML-rapport maken")
    p_run.add_argument("--no-pull", action="store_true", help="ontbrekende modellen niet automatisch downloaden")
    p_run.add_argument("--device-name", default=None, help="naam van dit toestel (standaard: hostnaam; env: BENCHMARK_DEVICE_NAME)")
    p_run.set_defaults(func=cmd_run)

    p_review = sub.add_parser("review", help="beoordeel antwoorden handmatig")
    p_review.add_argument("results", nargs="?", help="optioneel resultaatbestand (.json); standaard wordt de database gebruikt")
    p_review.add_argument("--all", action="store_true", help="ook al beoordeelde antwoorden opnieuw bekijken")
    p_review.add_argument("--out", help="pad voor het HTML-rapport")
    p_review.set_defaults(func=cmd_review)

    p_migrate = sub.add_parser("migrate", help="zet bestaande JSON-resultaten over naar de SQLite-database")
    p_migrate.set_defaults(func=cmd_migrate)

    p_report = sub.add_parser("report", help="maak een HTML-rapport van resultaatbestanden")
    p_report.add_argument("results", nargs="*", help="een of meer resultaatbestanden (.json); zonder argumenten worden alle bestanden in results/ gebruikt")
    p_report.add_argument("--out", default="report.html", help="pad voor het HTML-rapport (standaard: report.html)")
    p_report.set_defaults(func=cmd_report)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "db", None):
        os.environ["BENCHMARK_DB_PATH"] = args.db
    if getattr(args, "central_url", None):
        os.environ["BENCHMARK_CENTRAL_URL"] = args.central_url
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
