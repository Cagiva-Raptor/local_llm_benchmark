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
import shutil
import signal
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
import uuid
from pathlib import Path

TOOL_VERSION = 1
DEFAULT_TESTS = "tests.json"
DEFAULT_RESULTS_DIR = "results"
DEFAULT_DB_NAME = "benchmark.db"
DEFAULT_TIMEOUT = 600

BACKENDS = ("ollama", "llamacpp", "strata", "magnitude")
BACKEND_DEFAULT_PORT = {"ollama": 11434, "llamacpp": 8080, "strata": 8080, "magnitude": 10100}
BACKEND_DEFAULT_URL = {
    "ollama": "http://127.0.0.1:11434",
    "llamacpp": "http://127.0.0.1:8080",
    "strata": "http://127.0.0.1:8080",
    "magnitude": "http://127.0.0.1:10100",
}
BACKEND_PATH_PREFIX = {"ollama": "", "llamacpp": "", "strata": "", "magnitude": "/inference"}
BACKEND_LABELS = {"ollama": "Ollama", "llamacpp": "Llama.cpp", "strata": "STRATA", "magnitude": "MAGNITUDE"}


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
        raise RuntimeError("Geen verbinding met de backend op %s (%s)" % (base, exc.reason))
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

def list_models_openai(base, backend=None):
    """Haal de modellen op van een OpenAI-compatibele server (/v1/models)."""
    prefix = _prefix(backend) if backend else ""
    # Magnitude gebruikt /inference/v1/models
    if not prefix and backend is None:
        # probeer standaard; magnitude-pad apart afgehandeld via backend
        pass
    data = api(base, prefix + "/v1/models")
    models = []
    for item in data.get("data", []):
        name = item.get("id") or item.get("name")
        if name:
            models.append(name)
    return models


def _prefix(backend):
    return BACKEND_PATH_PREFIX.get(backend, "")


def server_version_openai(base, backend):
    """Probeer de versie van een OpenAI-compatibele backend op te halen."""
    prefix = _prefix(backend)
    try:
        # Magnitude/Strata/Llama.cpp stellen /health en /v1/models beschikbaar.
        try:
            data = api(base, prefix + "/health", timeout=5)
            if isinstance(data, dict):
                version = (data.get("version") or data.get("status")
                           or data.get("build") or data.get("server_version"))
                if version:
                    return version
        except RuntimeError:
            pass
        try:
            data = api(base, prefix + "/v1/models", timeout=5)
            if isinstance(data, dict):
                return data.get("version") or "ok"
        except RuntimeError:
            pass
        # Strata identity endpoint
        try:
            data = api(base, "/v1/status", timeout=5)
            if isinstance(data, dict) and data.get("service"):
                return data.get("service")
        except RuntimeError:
            pass
    except Exception:
        return None
    return None


def unload_model_openai(base, model):
    """OpenAI-backends houden het model geladen; niets te doen."""
    return


def generate_openai(base, model, prompt, temperature, timeout, backend=None):
    prefix = _prefix(backend) if backend else ""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": temperature,
    }
    started = time.time()
    data = api(base, prefix + "/v1/chat/completions", payload, timeout=timeout)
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
    if system == "Windows":
        name = _run(["powershell", "-NoProfile", "-Command",
                     "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"])
        if name:
            return name.strip()
        name = _run(["wmic", "cpu", "get", "name"])
        lines = [line.strip() for line in name.splitlines()
                 if line.strip() and line.strip().lower() != "name"]
        if lines:
            return lines[0]
    return platform.processor() or platform.machine() or "onbekend"


def _cpu_load_percent():
    """Schatting van de CPU-belasting (1-minuut load / cores * 100)."""
    if platform.system() == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average"])
        try:
            return round(float(out.replace(",", ".")), 1)
        except Exception:
            return None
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
        "available_backends": [b for b in BACKENDS if is_backend_available(BACKEND_DEFAULT_URL[b], b)],
        "backend_version": None,
        "ollama_url": base if backend == "ollama" else None,
        "ollama_local": is_local_endpoint(base) if backend == "ollama" else None,
        "ollama_version": server_version(base) if backend == "ollama" else None,
    }
    if backend != "ollama":
        info["backend_version"] = server_version_openai(base, backend)
    return info


def is_backend_available(base, backend, timeout=3):
    """Controleer of een backend op het opgegeven adres beschikbaar is."""
    try:
        if backend == "ollama":
            v = server_version(base)
            return v is not None
        # Strata: alleen beschikbaar als het identity-endpoint strata meldt.
        if backend == "strata":
            try:
                data = api(base, "/v1/status", timeout=timeout)
                return isinstance(data, dict) and data.get("service") == "strata"
            except RuntimeError:
                return False
        # Een andere backend op dezelfde poort als Strata is geen Strata.
        try:
            data = api(base, "/v1/status", timeout=timeout)
            if isinstance(data, dict) and data.get("service") == "strata":
                return False
        except RuntimeError:
            pass
        prefix = _prefix(backend)
        try:
            data = api(base, prefix + "/v1/models", timeout=timeout)
            if isinstance(data, (dict, list)):
                return True
        except RuntimeError:
            pass
        try:
            data = api(base, prefix + "/health", timeout=timeout)
            return True
        except RuntimeError:
            return False
    except Exception:
        return False


def _device_key(name):
    """Maak toestelnamen gelijk, zodat oude en nieuwe namen samenvallen."""
    name = (name or "?").strip() or "?"
    if name.endswith(".local"):
        name = name[:-6]
    if name == "OpenCode":
        name = "pve3 - OpenCode"
    return name


def collect_device_info(device_name=None):
    """Haal hardware- en belastingsinfo van dit toestel op (Windows, Linux, macOS)."""
    raw_hostname = socket.gethostname()
    if not device_name:
        device_name = os.environ.get("BENCHMARK_DEVICE_NAME") or os.environ.get("BENCHMARK_DEVICE")
    if not device_name:
        device_name = "pve3 - OpenCode" if raw_hostname == "OpenCode" else raw_hostname
    info = {
        "hostname": device_name,
        "raw_hostname": raw_hostname,
        "system": platform.system(),
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu": _cpu_name(),
        "cores": os.cpu_count(),
        "ram_gb": _total_ram_gb(),
        "cpu_load_percent": _cpu_load_percent(),
        "available_ram_gb": _available_ram_gb(),
        "python": platform.python_version(),
        "updated": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    # Controleer per platform of het lokaal beschikbaar is.
    available = []
    for backend in BACKENDS:
        base = BACKEND_DEFAULT_URL[backend]
        if is_backend_available(base, backend):
            available.append(backend)
    info["available_backends"] = available
    if platform.system() == "Darwin":
        info["model_id"] = _run(["sysctl", "-n", "hw.model"]) or None
    return info


def send_device_info(info, central_url=None, quiet=True):
    """Stuur toestelinfo naar de centrale server, of bewaar die lokaal."""
    central_url = central_url or os.environ.get("BENCHMARK_CENTRAL_URL")
    if central_url:
        try:
            req = urllib.request.Request(
                central_url.rstrip("/") + "/device-info",
                data=json.dumps(info, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                resp.read()
            if not quiet:
                print("Toestelinfo verstuurd naar %s" % central_url)
            return True
        except Exception as exc:
            if not quiet:
                print("Toestelinfo versturen mislukt: %s" % exc)
            return False
    try:
        save_device_info(info)
        return True
    except Exception as exc:
        if not quiet:
            print("Toestelinfo bewaren mislukt: %s" % exc)
        return False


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
    conn.execute("""
        CREATE TABLE IF NOT EXISTS active_runs (
            id TEXT PRIMARY KEY,
            model TEXT,
            device TEXT,
            done INTEGER DEFAULT 0,
            total INTEGER DEFAULT 0,
            test_id TEXT,
            started REAL,
            updated REAL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS devices (
            name TEXT PRIMARY KEY,
            info_json TEXT,
            updated TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            device TEXT,
            model TEXT,
            backend TEXT,
            status TEXT DEFAULT 'pending',
            created REAL,
            claimed REAL,
            finished REAL,
            worker TEXT,
            error TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS workers (
            device TEXT PRIMARY KEY,
            last_seen REAL,
            worker TEXT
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


ACTIVE_MAX_AGE_S = 3600


def load_active_runs(max_age=ACTIVE_MAX_AGE_S):
    try:
        conn = get_db()
        cutoff = time.time() - max_age
        rows = conn.execute(
            "SELECT * FROM active_runs WHERE updated >= ? ORDER BY started", (cutoff,)
        ).fetchall()
        conn.close()
        return [dict(row) for row in rows]
    except Exception:
        return []


def save_device_info(info):
    conn = get_db()
    name = str(info.get("hostname") or "").strip()
    if not name or name == "?":
        conn.close()
        raise ValueError("hostname ontbreekt")
    conn.execute(
        """INSERT INTO devices (name, info_json, updated) VALUES (?, ?, ?)
        ON CONFLICT(name) DO UPDATE SET info_json=excluded.info_json, updated=excluded.updated""",
        (name, json.dumps(info, ensure_ascii=False),
         info.get("updated") or datetime.datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit()
    conn.close()


def load_device_infos():
    try:
        conn = get_db()
        rows = conn.execute("SELECT name, info_json FROM devices").fetchall()
        conn.close()
    except Exception:
        return {}
    infos = {}
    for row in rows:
        try:
            infos[_device_key(row["name"])] = json.loads(row["info_json"] or "{}")
        except Exception:
            continue
    return infos


WORKER_TIMEOUT_S = 20


def load_workers():
    try:
        conn = get_db()
        rows = conn.execute("SELECT device, last_seen, worker FROM workers").fetchall()
        conn.close()
    except Exception:
        return {}
    now = time.time()
    out = {}
    for row in rows:
        age = max(0, now - (row["last_seen"] or 0))
        out[_device_key(row["device"])] = {
            "device": row["device"],
            "last_seen": row["last_seen"],
            "age_s": age,
            "online": age <= WORKER_TIMEOUT_S,
        }
    return out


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


def _run_key(data):
    if data.get("_run_id") is not None:
        return "run:" + str(data.get("_run_id"))
    return "file:" + str(data.get("created") or "")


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
                    "latest_at": None,
                    "latest_run": "",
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
            stamp = entry.get("run_at") or data.get("created")
            if stamp and (group["latest_at"] is None or str(stamp) > str(group["latest_at"])):
                group["latest_at"] = stamp
                group["latest_run"] = _run_key(data)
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


def render_report(datasets, out_path, active=None):
    out_path = Path(out_path)
    rows = _summary_rows(datasets)
    if active is None:
        active = load_active_runs()
    device_infos = load_device_infos()

    parts = []
    parts.append("<!doctype html><html lang='nl'><head><meta charset='utf-8'>")
    parts.append("<meta name='viewport' content='width=device-width, initial-scale=1'>")
    favicon = ("data:image/svg+xml," + ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48'>"
        "<defs><linearGradient id='g' x1='0' y1='1' x2='1' y2='0'><stop offset='0' stop-color='%2360a5fa'/><stop offset='1' stop-color='%2334d399'/></linearGradient></defs>"
        "<rect x='3' y='3' width='42' height='42' rx='12' fill='none' stroke='url(%23g)' stroke-width='4'/>"
        "<rect x='11' y='27' width='6' height='11' rx='2' fill='url(%23g)'/>"
        "<rect x='21' y='21' width='6' height='17' rx='2' fill='url(%23g)'/>"
        "<rect x='31' y='12' width='6' height='26' rx='2' fill='url(%23g)'/></svg>"))
    parts.append("<title>LLM benchmark-rapport</title>")
    parts.append("<link rel='icon' type='image/svg+xml' href=\"%s\">" % favicon)
    parts.append("<style>")
    parts.append("""
*{box-sizing:border-box}
:root{--bg:#0b1020;--bg2:#111827;--card:#151f32;--card2:#1b2640;--text:#e5e7eb;--muted:#94a3b8;--accent:#60a5fa;--accent2:#34d399;--danger:#f87171;--border:#26324a;--shadow:0 10px 30px rgba(0,0,0,.35)}
body.light{--bg:#f8fafc;--bg2:#eef2ff;--card:#ffffff;--card2:#f1f5f9;--text:#0f172a;--muted:#475569;--accent:#2563eb;--accent2:#059669;--danger:#dc2626;--border:#dbe3ef;--shadow:0 8px 24px rgba(15,23,42,.08)}
body{margin:0;padding:28px;font:15px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;background:radial-gradient(1200px 600px at 10% -10%,#1e3a8a33,transparent),radial-gradient(900px 500px at 100% 0%,#0ea5e922,transparent),var(--bg);color:var(--text);transition:background .25s,color .25s}
.topbar{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-bottom:22px}
.topbar-right{display:flex;align-items:center;gap:14px}
.logo{height:44px;width:44px;flex:none;filter:drop-shadow(0 0 8px rgba(96,165,250,.35))}
h1{font-size:34px;margin:0;letter-spacing:-.03em;background:linear-gradient(90deg,var(--accent),var(--accent2));-webkit-background-clip:text;background-clip:text;color:transparent}
h2{font-size:20px;margin:34px 0 12px;padding-top:10px;border-top:1px solid var(--border);color:var(--text)}
.meta{color:var(--muted);font-size:13px;margin-bottom:20px}
.toggle{border:1px solid var(--border);background:var(--card);color:var(--text);border-radius:999px;padding:8px 14px;cursor:pointer;font:600 13px/1 inherit;box-shadow:var(--shadow)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:14px;margin:18px 0 10px}
.stat{background:linear-gradient(180deg,var(--card),var(--card2));border:1px solid var(--border);border-radius:16px;padding:16px 18px;box-shadow:var(--shadow)}
.stat .label{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.08em;font-weight:700}
.stat .value{font-size:28px;font-weight:800;margin-top:6px}
.stat .sub{color:var(--muted);font-size:11px;margin-top:6px;line-height:1.4}
.rate-row{display:flex;justify-content:space-between;align-items:baseline;gap:14px;margin-top:6px;font-size:12.5px;color:var(--muted)}
.rate-row b{color:var(--text);font-weight:800;font-size:16px}
.running{background:var(--card);border:1px solid var(--accent);border-radius:14px;padding:12px 16px;margin:0 0 18px;box-shadow:var(--shadow)}
.running b{color:var(--text)}
.running ul{margin:8px 0 0;padding-left:20px}
.running li{margin:3px 0}
.running .dot{display:inline-block;width:10px;height:10px;border-radius:50%;background:var(--accent2);box-shadow:0 0 0 4px rgba(52,211,153,.2);margin-right:8px;vertical-align:middle}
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
.err{color:var(--danger);font-weight:800}
.skip{color:var(--muted)}
.badge.none{background:var(--card2);color:var(--muted)}
.badge.manual{background:#1e3a8a;color:#bfdbfe}
body.light .badge.ok{background:#dcfce7;color:#166534}
body.light .badge.fail{background:#fee2e2;color:#991b1b}
body.light .badge.none{background:#e5e7eb;color:#374151}
body.light .badge.manual{background:#dbeafe;color:#1d4ed8}
pre{white-space:pre-wrap;word-break:break-word;margin:10px 0;background:var(--card2);border:1px solid var(--border);border-radius:12px;padding:14px;font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
#testStatus.status-error{background:#7f1d1d;border-color:#ef4444;color:#fee2e2}
#testStatus.status-warn{background:#7c2d12;border-color:#f59e0b;color:#ffedd5}
.toggle:disabled{opacity:.45;cursor:not-allowed}
.dropdown{position:relative;display:inline-block;vertical-align:middle}
.dropdown-btn{border:1px solid var(--border);background:var(--card2);color:var(--text);border-radius:10px;padding:8px 28px 8px 10px;cursor:pointer;font:inherit;min-width:150px;text-align:left;position:relative}
.dropdown-btn:after{content:'▾';position:absolute;right:10px;top:50%;transform:translateY(-50%);color:var(--muted)}
.dropdown-btn.running{color:var(--accent2);font-weight:700}
.dropdown-list{position:absolute;z-index:40;top:100%;left:0;margin-top:4px;min-width:160px;background:var(--card);border:1px solid var(--border);border-radius:10px;box-shadow:var(--shadow);overflow:hidden}
.dropdown-item{padding:8px 12px;cursor:pointer;white-space:nowrap;color:var(--text)}
.dropdown-item:hover{background:var(--card2)}
.dropdown-item.selected{background:var(--card2);font-weight:700}
.dropdown-item.running{color:var(--accent2);font-weight:700}
.metrics{color:var(--muted);font-size:12.5px;margin-top:8px}
.metrics b{color:var(--text);font-weight:800}
.note{color:var(--text);font-size:13px;margin-top:8px}
details{margin-top:10px}
details summary{cursor:pointer;color:var(--accent);font-size:13px;font-weight:700}
details[open] summary{margin-bottom:10px}
.footer{margin-top:34px;color:var(--muted);font-size:12px;text-align:center}
dialog.test-dialog{background:var(--card);color:var(--text);border:1px solid var(--border);border-radius:16px;padding:0;width:min(900px,92vw);box-shadow:var(--shadow)}
dialog.test-dialog::backdrop{background:rgba(0,0,0,.6)}
.dialog-head{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:14px 18px;border-bottom:1px solid var(--border);background:var(--card)}
.dialog-head b{font-size:16px;word-break:break-word}
.dialog-body{padding:16px 18px;overflow:auto;max-height:75vh}
dialog.test-dialog h2{margin-top:18px}
dialog.test-dialog h2:first-child{margin-top:0}
#overviewTable tbody tr{cursor:pointer}
""")
    parts.append("</style></head><body>")
    parts.append("<div class='topbar'><h1>LLM benchmark-rapport</h1><div class='topbar-right'><button id='themeBtn' class='toggle' title='Thema wisselen' onclick='toggleTheme()'>☾</button><svg class='logo' viewBox='0 0 48 48' role='img' aria-label='LLM benchmark logo'><defs><linearGradient id='logoGrad' x1='0' y1='1' x2='1' y2='0'><stop offset='0' stop-color='var(--accent)'/><stop offset='1' stop-color='var(--accent2)'/></linearGradient></defs><rect x='3' y='3' width='42' height='42' rx='12' fill='none' stroke='url(#logoGrad)' stroke-width='3'/><rect x='11' y='27' width='6' height='11' rx='2' fill='url(#logoGrad)'/><rect x='21' y='21' width='6' height='17' rx='2' fill='url(#logoGrad)'/><rect x='31' y='12' width='6' height='26' rx='2' fill='url(#logoGrad)'/></svg></div></div>")
    parts.append("<div class='meta'>Gemaakt op %s &middot; resultaatbestanden: %d &middot; modellen: %d</div>" % (
        _esc(datetime.datetime.now().strftime("%Y-%m-%d %H:%M")), len(datasets), len(rows)))

    def _norm_name(value):
        return re.sub(r"[^a-z0-9]", "", (value or "").lower())

    all_names = set(device_infos.keys())
    for row in rows:
        all_names.add(_device_key(row["machine"].get("hostname")))
    norms = {}
    for name in sorted(all_names):
        norms.setdefault(_norm_name(name), name)

    def canon(name):
        key = _device_key(name)
        norm = _norm_name(key)
        if norm.startswith("mac") and norm[3:] in norms:
            return norms[norm[3:]]
        return key

    devices = {}
    for row in rows:
        hostname = canon(row["machine"].get("hostname"))
        devices.setdefault(hostname, []).append(row)
    merged_infos = {}
    for key, info in device_infos.items():
        merged_infos[canon(key)] = info
    device_infos = merged_infos
    worker_infos = {canon(k): v for k, v in load_workers().items()}

    parts.append("<div id='runningBar' class='running' style='display:%s'><span class='dot'></span><b>Nu bezig met testen</b><ul id='runningList'>" % ("block" if active else "none"))
    if active:
        for item in active:
            total = item.get("total") or 0
            done = item.get("done") or 0
            progress = ""
            if total:
                progress = " (%d/%d tests" % (done, total)
                if item.get("test_id"):
                    progress += ", nu test %s" % _esc(item["test_id"])
                progress += ")"
            elif item.get("test_id"):
                progress = " (nu test %s)" % _esc(item["test_id"])
            parts.append("<li><b>%s</b> op <b>%s</b>%s</li>" % (
                _esc(item.get("model") or "?"), _esc(item.get("device") or "?"), progress))
    parts.append("</ul></div>")

    total_tests = sum((row["total"] - row["errors"]) for row in rows)
    total_auto = sum(row["auto"] for row in rows)
    total_auto_pass = sum(row["auto_pass"] for row in rows)
    parts.append("<div class='stats'>")
    parts.append("<div class='stat'><div class='label'>Modellen</div><div class='value'>%s</div></div>" % _esc(len(rows)))
    parts.append("<div class='stat'><div class='label'>Tests</div><div class='value'>%s</div></div>" % _esc(total_tests))
    parts.append("<div class='stat'><div class='label'>Auto-checks</div><div class='value'>%s/%s</div></div>" % (_esc(total_auto_pass), _esc(total_auto)))
    per_device = {}
    for row in rows:
        hostname = canon(row["machine"].get("hostname"))
        rate = _avg(row["eval_rate"])
        if rate is not None:
            per_device.setdefault(hostname, []).append(rate)
    rates = []
    for hostname, values in per_device.items():
        values.sort(reverse=True)
        top3 = values[:3]
        rates.append((sum(top3) / len(top3), hostname))
    rates.sort(reverse=True)
    if rates:
        parts.append("<div class='stat'><div class='label'>Gem. tokens/s top 3</div>")
        for value, hostname in rates:
            parts.append("<div class='rate-row'><span>%s</span><b>%s</b></div>" % (_esc(hostname), _esc(_plain(value, 1))))
        parts.append("</div>")
    parts.append("</div>")

    parts.append("<h2>Model testen via API</h2>")
    parts.append("<div class='card'>")
    parts.append("<p>Met een draaiende centrale server (\"serve\") kan het rapport een model testen. Kies het toestel: de server voert de test zelf uit, of zet hem in de wachtrij voor een worker op dat toestel (start daar <code>python3 benchmark.py --central-url ... worker</code>).</p>")
    parts.append("<label style='color:var(--muted);font-weight:700;margin-right:8px'>Server-URL:</label>")
    local_device = canon(socket.gethostname())
    test_devices = []
    for name in list(devices.keys()) + list(device_infos.keys()):
        if name != local_device and name not in test_devices:
            test_devices.append(name)
    parts.append("<input id='serverUrl' type='text' value='http://127.0.0.1:8799' style='width:40%;max-width:320px;padding:8px 10px;border-radius:10px;border:1px solid var(--border);background:var(--card2);color:var(--text);font:inherit;margin-right:8px'>")
    parts.append("<br><br>")
    parts.append("<label style='color:var(--muted);font-weight:700;margin-right:8px'>Toestel:</label>")
    parts.append("<select id='testDevice' onchange='updateBackendColors()' style='padding:8px 10px;border-radius:10px;border:1px solid var(--border);background:var(--card2);color:var(--text);font:inherit;margin-right:8px'>")
    parts.append("<option value='__local__'>Server (%s)</option>" % _esc(local_device))
    for name in test_devices:
        w = worker_infos.get(canon(name))
        status = "worker online" if (w and w.get("online")) else "geen worker"
        parts.append("<option value='%s'>%s (%s)</option>" % (_esc(name), _esc(name), _esc(status)))
    parts.append("</select>")
    parts.append("<br><br>")
    parts.append("<label style='color:var(--muted);font-weight:700;margin-right:8px'>Platform:</label>")
    parts.append("<span class='dropdown'>")
    parts.append("<button type='button' id='testBackendBtn' class='dropdown-btn' onclick='toggleBackendList(event)' aria-haspopup='listbox' aria-expanded='false'>%s</button>" % _esc(BACKEND_LABELS[BACKENDS[0]]))
    parts.append("<div id='testBackendList' class='dropdown-list' role='listbox' style='display:none'>")
    for i, b in enumerate(BACKENDS):
        parts.append("<div class='dropdown-item%s' role='option' data-value='%s' onclick='pickBackend(this.dataset.value)'>%s</div>" % (
            " selected" if i == 0 else "", _esc(b), _esc(BACKEND_LABELS[b])))
    parts.append("</div></span>")
    parts.append("<input type='hidden' id='testBackend' value='%s'>" % _esc(BACKENDS[0]))
    parts.append(" <span id='strataControls' style='display:none;align-items:center;gap:8px;flex-wrap:wrap;margin-left:8px'>")
    parts.append("<button class='toggle' id='strataStart' onclick='strataStart()' disabled>Start</button>")
    parts.append("<button class='toggle' id='strataStop' onclick='strataStop()' disabled>Stop</button>")
    parts.append("</span>")
    parts.append("<br><br>")
    parts.append("<input id='testModel' type='text' placeholder='bijv. inkling-2-mini' style='width:60%;max-width:420px;padding:10px 12px;border-radius:10px;border:1px solid var(--border);background:var(--card2);color:var(--text);font:inherit'>")
    parts.append(" <button class='toggle' onclick='testModelViaApi()'>Test via API</button>")
    parts.append(" <button class='toggle' onclick='testModel()'>Kopieer commando</button>")
    parts.append("<pre id='testStatus'>Klaar.</pre>")
    parts.append("<pre id='testCommand'>python3 benchmark.py run --models &lt;model&gt;</pre>")
    parts.append("</div>")

    # Toestellen
    parts.append("<h2>Toestellen</h2>")
    parts.append("<table><thead><tr>")
    for head in ["Toestel", "CPU", "Cores", "RAM totaal", "CPU-load (gem.)", "RAM beschikbaar (gem.)", "Platforms", "Worker", "Modellen"]:
        cls = " class='num'" if head not in ("Toestel",) else ""
        parts.append("<th%s>%s</th>" % (cls, _esc(head)))
    parts.append("</tr></thead><tbody>")
    device_names = list(devices.keys())
    for name in device_infos:
        if name not in device_names:
            device_names.append(name)
    for hostname in device_names:
        device_rows = devices.get(hostname, [])
        machine = device_rows[0]["machine"] if device_rows else {}
        info = device_infos.get(hostname) or {}
        cpu_loads = [r["machine"].get("cpu_load_percent") for r in device_rows]
        ram_avails = [r["machine"].get("available_ram_gb") for r in device_rows]
        avg_cpu = sum(v for v in cpu_loads if v is not None) / len([v for v in cpu_loads if v is not None]) if any(v is not None for v in cpu_loads) else None
        avg_ram = sum(v for v in ram_avails if v is not None) / len([v for v in ram_avails if v is not None]) if any(v is not None for v in ram_avails) else None
        cpu = info.get("cpu") or machine.get("cpu")
        cores = info.get("cores") or machine.get("cores")
        ram = info.get("ram_gb") or machine.get("ram_gb")
        cpu_pct = info.get("cpu_load_percent")
        if cpu_pct is None:
            cpu_pct = avg_cpu
        ram_avail = info.get("available_ram_gb")
        if ram_avail is None:
            ram_avail = avg_ram
        parts.append("<tr>")
        parts.append("<td><b>%s</b></td>" % _esc(hostname))
        parts.append("<td>%s</td>" % _esc(cpu or "-"))
        parts.append("<td class='num'>%s</td>" % _esc(cores or "-"))
        parts.append("<td class='num'>%s GB</td>" % _esc(ram or "-"))
        parts.append("<td class='num'>%s%%</td>" % _esc("-" if cpu_pct is None else round(cpu_pct, 1)))
        parts.append("<td class='num'>%s GB</td>" % _esc("-" if ram_avail is None else round(ram_avail, 1)))
        ab = info.get("available_backends") or machine.get("available_backends") or []
        labels = [BACKEND_LABELS.get(b, b) for b in ab]
        parts.append("<td>%s</td>" % _esc(", ".join(labels) if labels else "-"))
        w = worker_infos.get(hostname)
        if w:
            online = w.get("online")
            parts.append("<td>%s</td>" % _badge("online" if online else "offline", "ok" if online else "fail"))
        else:
            parts.append("<td>-</td>")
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
    parts.append("<h2>Overzicht modellen</h2><table id='overviewTable'><thead><tr>")
    headers = ["Toestel", "Model", "Datum", "Parameters", "Tests", "Auto-check", "Totaal (s)", "Tokens/s", "Output-tokens",
               "Laadtijd (s)", "Correctheid (0-5)", "Volledigheid (0-5)", "Actie"]
    for head in headers:
        cls = " class='num'" if head not in ("Toestel", "Model") else ""
        parts.append("<th%s>%s</th>" % (cls, _esc(head)))
    parts.append("</tr></thead><tbody>")
    for row in rows:
        machine = row["machine"]
        valid = row["total"] - row["errors"]
        if row["total"] > 0:
            tests_text = str(valid)
            extras = []
            if row["errors"]:
                extras.append("<span class='err'>+%d fout</span>" % row["errors"])
            if row.get("skipped"):
                extras.append("<span class='skip'>%d overgeslagen</span>" % row["skipped"])
            if extras:
                tests_text += " (" + ", ".join(extras) + ")"
        elif row.get("skipped"):
            tests_text = "<span class='skip'>overgeslagen</span>"
        else:
            tests_text = "0"
        auto_text = "%d/%d" % (row["auto_pass"], row["auto"])
        if row["auto_fail"]:
            auto_text += " &middot; <span class='err'>%d fout</span>" % row["auto_fail"]
        hostname = canon(machine.get("hostname"))
        hidden_attr = " data-hidden='1'" if (valid == 0 and (row.get("skipped") or row["errors"])) else ""
        parts.append("<tr data-device='%s' data-model='%s' data-run='%s' title='Dubbelklik voor de testinhoud van deze datum'%s>" % (_esc(hostname), _esc(row["model"]), _esc(row.get("latest_run") or ""), hidden_attr))
        device_cell = "<b>%s</b>" % _esc(hostname)
        backend = machine.get("backend")
        if backend and backend != "ollama":
            device_cell += "<br><span class='host'>via %s op %s</span>" % (
                _esc(BACKEND_LABELS.get(backend, backend.capitalize())), _esc(machine.get("backend_url")))
        elif machine.get("ollama_local") is False:
            device_cell += "<br><span class='host'>via Ollama op %s</span>" % _esc(machine.get("ollama_url"))
        parts.append("<td>%s</td>" % device_cell)
        parts.append("<td><b>%s</b></td>" % _esc(row["model"]))
        latest = str(row.get("latest_at") or "").replace("T", " ")[:16]
        parts.append("<td class='num'>%s</td>" % _esc(latest or "-"))
        parts.append("<td class='num'>%s</td>" % _esc(row.get("params") or "-"))
        parts.append("<td class='num'>%s</td>" % tests_text)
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
            entries_by_test[test_id].append((data, machine, entry))

    for test_id in tests_order:
        items = entries_by_test[test_id]
        prompt = next((e.get("prompt") for _, _, e in items if e.get("prompt")), "")
        parts.append("<h2>%s</h2>" % _esc(test_id))
        parts.append("<div class='prompt'><span class='id'>Vraag</span>%s</div>" % _esc(prompt))
        for data, machine, entry in items:
            card_host = canon((machine.get("hostname") if isinstance(machine, dict) else None) or entry.get("device"))
            hidden_attr = " data-hidden='1'" if entry.get("error") else ""
            card_stamp = _run_key(data)
            parts.append("<div class='card' data-device='%s' data-model='%s' data-run='%s'%s><div class='head'>" % (_esc(card_host), _esc(entry.get("model")), _esc(card_stamp), hidden_attr))
            parts.append("<span class='model'>%s</span>" % _esc(entry.get("model")))
            if entry.get("model_params"):
                parts.append("<span class='host'>&middot; %s params</span>" % _esc(entry.get("model_params")))
            host_line = "op %s (%s)" % (
                _esc(machine.get("hostname") or entry.get("device") or "?"),
                _esc(machine_label(machine)))
            backend = machine.get("backend") or entry.get("backend")
            if backend and backend != "ollama":
                host_line += " via %s op %s" % (
                    _esc(BACKEND_LABELS.get(str(backend).lower(), str(backend).capitalize())), _esc(machine.get("backend_url")))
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

    device_backends = {}
    for name in [local_device] + test_devices:
        info = device_infos.get(name) or {}
        ab = info.get("available_backends")
        if ab is None:
            rows_for = devices.get(name) or []
            ab = rows_for[0]["machine"].get("available_backends") if rows_for else []
        device_backends[name] = ab or []
    parts.append("<dialog id='testDialog' class='test-dialog'><div class='dialog-head'><b id='testDialogTitle'></b><button class='toggle' type='button' onclick='closeTestDialog()'>Sluiten</button></div><div id='testDialogBody' class='dialog-body'></div></dialog>")
    parts.append("""<script>
function openTestDialog(device, model, run){
  var dlg=document.getElementById('testDialog');
  var body=document.getElementById('testDialogBody');
  var title=document.getElementById('testDialogTitle');
  if(!dlg||!body) return;
  if(title) title.textContent=model+' op '+device;
  body.innerHTML='';
  var heads=document.querySelectorAll('h2');
  var found=0;
  for(var i=0;i<heads.length;i++){
    var h=heads[i];
    var prompt=h.nextElementSibling;
    if(!prompt||!prompt.classList.contains('prompt')) continue;
    var cards=[];
    var el=prompt.nextElementSibling;
    while(el&&el.tagName!=='H2'){
      if(el.classList&&el.classList.contains('card')&&el.dataset.device===device&&el.dataset.model===model&&el.dataset.run===run){ cards.push(el); }
      el=el.nextElementSibling;
    }
    if(!cards.length) continue;
    found++;
    body.appendChild(h.cloneNode(true));
    body.appendChild(prompt.cloneNode(true));
    for(var j=0;j<cards.length;j++){
      var c=cards[j].cloneNode(true);
      c.style.display='';
      body.appendChild(c);
    }
  }
  if(!found){ body.innerHTML='<p>Geen testinhoud gevonden voor dit model op dit toestel.</p>'; }
  if(dlg.showModal){ if(!dlg.open) dlg.showModal(); } else { dlg.setAttribute('open',''); }
}
function closeTestDialog(){ var dlg=document.getElementById('testDialog'); if(!dlg) return; if(dlg.close) dlg.close(); else dlg.removeAttribute('open'); }
(function(){
  var table=document.getElementById('overviewTable');
  if(!table) return;
  table.addEventListener('dblclick',function(ev){
    if(ev.target.closest('button, a, input, select')) return;
    var tr=ev.target.closest('tr');
    if(!tr||!tr.dataset.model) return;
    openTestDialog(tr.dataset.device, tr.dataset.model, tr.dataset.run);
  });
  var dlg=document.getElementById('testDialog');
  if(dlg){ dlg.addEventListener('click',function(ev){ if(ev.target===dlg){ closeTestDialog(); } }); }
})();
</script>""")
    parts.append("<script>var DEVICE_BACKENDS = %s; var MANAGED_BACKENDS = %s; var BACKEND_LABELS = %s;</script>" % (
        json.dumps(device_backends), json.dumps(list(MANAGED_BACKENDS)), json.dumps(BACKEND_LABELS)))
    parts.append("<script>function toggleTheme(){var light=document.body.classList.toggle('light');localStorage.setItem('theme',light?'light':'dark');document.getElementById('themeBtn').textContent=light?'☼':'☾';}if(localStorage.getItem('theme')==='light'){document.body.classList.add('light');document.getElementById('themeBtn').textContent='☼';}function testModel(){var m=document.getElementById('testModel').value.trim();if(!m){alert('Vul een modelnaam in.');return;}var b=document.getElementById('testBackend').value;var base=(document.getElementById('serverUrl')||{}).value;if(base)base=base.trim().replace(/\\/$/,'');var cmd='python3 benchmark.py';if(base)cmd+=' --central-url '+base;cmd+=' run --models '+m+' --backend '+b;document.getElementById('testCommand').textContent=cmd;copyText(cmd).then(function(ok){setStatus((ok?'Commando gekopieerd: ':'Kopieer handmatig: ')+cmd, ok?'':'warn');});}function copyText(t){function legacy(){try{var ta=document.createElement('textarea');ta.value=t;ta.setAttribute('readonly','');ta.style.position='fixed';ta.style.left='-9999px';document.body.appendChild(ta);ta.select();ta.setSelectionRange(0,t.length);var ok=document.execCommand('copy');document.body.removeChild(ta);return ok;}catch(e){return false;}}if(navigator.clipboard&&navigator.clipboard.writeText){return navigator.clipboard.writeText(t).then(function(){return true;},function(){return legacy();});}return Promise.resolve(legacy());}function setStatus(t,k){var el=document.getElementById('testStatus');el.textContent=t;el.classList.remove('status-error','status-warn');if(k==='error')el.classList.add('status-error');else if(k==='warn')el.classList.add('status-warn');}function strataBase(){var b=(document.getElementById('serverUrl')||{value:''}).value.trim();while(b.slice(-1)==='/'){b=b.slice(0,-1);}return b;}function refreshStrata(){var base=strataBase();if(!base)return;var b=(document.getElementById('testBackend')||{value:'ollama'}).value;fetch(base+'/backend-status').then(function(r){return r.json();}).then(function(d){var s=(d||{})[b];if(!s)return;var sb=document.getElementById('strataStart');var pb=document.getElementById('strataStop');if(!sb||!pb)return;if(!s.managed){sb.textContent='Start';sb.disabled=true;pb.disabled=true;return;}if(s.running){sb.textContent='Herstart';sb.disabled=false;pb.disabled=false;}else{sb.textContent='Start';sb.disabled=false;pb.disabled=true;}}).catch(function(){});}function toggleStrataControls(){var box=document.getElementById('strataControls');if(!box)return;var sel=document.getElementById('testBackend');var b=sel?sel.value:'ollama';var managed=(typeof MANAGED_BACKENDS!=='undefined')&&MANAGED_BACKENDS.indexOf(b)>=0;box.style.display=managed?'inline-flex':'none';if(managed)refreshStrata();}function colorBackendOptions(available){var set={};(available||[]).forEach(function(b){set[b]=true;});window.BACKEND_RUNNING=set;var list=document.getElementById('testBackendList');if(list){var items=list.querySelectorAll('.dropdown-item');for(var i=0;i<items.length;i++){if(set[items[i].dataset.value]){items[i].classList.add('running');}else{items[i].classList.remove('running');}}}updateBackendButtonColor();}function updateBackendButtonColor(){var btn=document.getElementById('testBackendBtn');var hid=document.getElementById('testBackend');if(!btn||!hid)return;var set=window.BACKEND_RUNNING||{};if(set[hid.value]){btn.classList.add('running');}else{btn.classList.remove('running');}}function toggleBackendList(ev){if(ev)ev.stopPropagation();var list=document.getElementById('testBackendList');var btn=document.getElementById('testBackendBtn');if(!list)return;var open=list.style.display!=='none';list.style.display=open?'none':'block';if(btn)btn.setAttribute('aria-expanded',open?'false':'true');}function pickBackend(value){var hid=document.getElementById('testBackend');var btn=document.getElementById('testBackendBtn');var list=document.getElementById('testBackendList');if(hid)hid.value=value;if(list){list.style.display='none';var items=list.querySelectorAll('.dropdown-item');for(var i=0;i<items.length;i++){var it=items[i];var isSel=(it.dataset.value===value);if(isSel){it.classList.add('selected');if(btn)btn.textContent=it.textContent;}else{it.classList.remove('selected');}}}updateBackendButtonColor();toggleStrataControls();}function updateBackendColors(){var dev=document.getElementById('testDevice');var isLocal=!dev||dev.value==='__local__';if(isLocal){var base=strataBase();if(!base){colorBackendOptions([]);return;}fetch(base+'/backend-status').then(function(r){return r.json();}).then(function(d){var avail=[];for(var k in (d||{})){if(d[k]&&d[k].running)avail.push(k);}colorBackendOptions(avail);}).catch(function(){});}else{var map=(typeof DEVICE_BACKENDS!=='undefined')?DEVICE_BACKENDS:{};colorBackendOptions(map[dev.value]||[]);}}function backendLabel(b){return (typeof BACKEND_LABELS!=='undefined'&&BACKEND_LABELS[b])?BACKEND_LABELS[b]:b;}function strataStart(){var base=strataBase();if(!base)return;var b=(document.getElementById('testBackend')||{value:'ollama'}).value;var sb=document.getElementById('strataStart');if(sb)sb.disabled=true;setStatus(backendLabel(b)+' starten... (kan even duren)');fetch(base+'/backend/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({backend:b})}).then(function(r){return r.json().then(function(d){return {ok:r.ok,d:d};});}).then(function(res){if(!res.ok){throw new Error(res.d.error||'onbekende fout');}setStatus(res.d.message||(backendLabel(b)+' is gestart.'));refreshStrata();updateBackendColors();}).catch(function(e){var msg=String(e.message||e);if(msg.slice(-1)==='.'){msg=msg.slice(0,-1);}setStatus('Mislukt: '+msg+'.','error');refreshStrata();});}function strataStop(){var base=strataBase();if(!base)return;var b=(document.getElementById('testBackend')||{value:'ollama'}).value;setStatus(backendLabel(b)+' stoppen...');fetch(base+'/backend/stop',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({backend:b})}).then(function(r){return r.json().then(function(d){return {ok:r.ok,d:d};});}).then(function(res){if(!res.ok){throw new Error(res.d.error||'onbekende fout');}setStatus(res.d.message||(backendLabel(b)+' is gestopt.'));refreshStrata();updateBackendColors();}).catch(function(e){var msg=String(e.message||e);if(msg.slice(-1)==='.'){msg=msg.slice(0,-1);}setStatus('Mislukt: '+msg+'.','error');});}function initServerUrl(){var el=document.getElementById('serverUrl');if(el&&location.protocol.indexOf('http')===0){el.value=location.origin;}}function pollRun(base,m,n){fetch(base+'/active').then(function(r){return r.json();}).then(function(list){var me=(list||[]).filter(function(x){return x.model===m;})[0];if(me){setStatus('Bezig: '+m+' ('+(me.done||0)+'/'+(me.total||0)+' tests'+(me.test_id?', nu '+me.test_id:'')+')');setTimeout(function(){pollRun(base,m,n+1);},4000);}else if(n===0){setTimeout(function(){pollRun(base,m,n+1);},3000);}else{setStatus('Gestart: '+m+'. Ververs de pagina om het resultaat te zien.');}}).catch(function(e){setStatus('Status ophalen mislukt: '+e.message,'error');});}function testModelViaApi(){var m=document.getElementById('testModel').value.trim();if(!m){alert('Vul een modelnaam in.');return;}var base=document.getElementById('serverUrl').value.trim().replace(/\\/$/,'');setStatus('Bezig met starten...');fetch(base+'/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:m,backend:document.getElementById('testBackend').value,device:document.getElementById('testDevice').value})}).then(function(r){return r.text().then(function(t){return {ok:r.ok,status:r.status,text:t};});}).then(function(res){var d={};try{d=JSON.parse(res.text);}catch(e){}if(!res.ok){throw new Error('server antwoordde '+res.status+': '+(d.error||res.text||'?'));}setStatus((d.status==='queued'?'In wachtrij voor '+(d.device||'?')+'. ':'Gestart: ')+m+'. Test loopt...', d.status==='queued'?'warn':'');pollRun(base,m,0);}).catch(function(e){setStatus('Mislukt: '+String(e.message||e).replace(/\.$/,'')+'. Gebruik het commando hieronder of kijk in het serverlog.','error');});}function testModelWithName(m){document.getElementById('testModel').value=m;testModel();}function deleteModelViaApi(m){if(!confirm('Model '+m+' verwijderen van deze server?'))return;var base=document.getElementById('serverUrl').value.trim().replace(/\\/$/,'');setStatus('Bezig met verwijderen...');fetch(base+'/delete-model',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:m})}).then(function(r){return r.json();}).then(function(d){var ok=(d.status==='deleted'||d.status==='klaar');setStatus((d.status||'klaar')+': '+ (d.model||m) + (d.output?' - '+d.output:''), ok?'':'error');}).catch(function(e){setStatus('API mislukt: '+e,'error');});}function applyFilters(){var v=document.getElementById('deviceFilter').value;var showHidden=document.getElementById('showHidden').checked;document.querySelectorAll('tr[data-device], .card[data-device]').forEach(function(el){var okDevice=(v==='all'||el.dataset.device===v);var okHidden=showHidden||el.dataset.hidden!=='1';el.style.display=(okDevice&&okHidden)?'':'none';});}function filterDevice(){applyFilters();}function applyHidden(){applyFilters();}document.addEventListener('click',function(){var l=document.getElementById('testBackendList');if(l)l.style.display='none';});initServerUrl();applyFilters();toggleStrataControls();updateBackendColors();</script>")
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
    parts.append("""<script>
(function(){
  function esc(s){return String(s==null?'':s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
  function renderRunning(list){
    var bar=document.getElementById('runningBar');
    var ul=document.getElementById('runningList');
    if(!bar||!ul) return;
    if(!list||!list.length){ bar.style.display='none'; ul.innerHTML=''; return; }
    bar.style.display='block';
    var html='';
    for(var i=0;i<list.length;i++){
      var it=list[i]||{};
      var total=it.total||0, done=it.done||0, prog='';
      if(total){ prog=' ('+done+'/'+total+' tests'+(it.test_id?', nu '+esc(it.test_id):'')+')'; }
      else if(it.test_id){ prog=' (nu test '+esc(it.test_id)+')'; }
      html+='<li><b>'+esc(it.model||'?')+'</b> op <b>'+esc(it.device||'?')+'</b>'+prog+'</li>';
    }
    ul.innerHTML=html;
  }
  function pollRunning(){
    var base='';
    var el=document.getElementById('serverUrl');
    if(el) base=el.value.trim().replace(/\/$/,'');
    if(!base){ setTimeout(pollRunning,8000); return; }
    var wasActive=(document.getElementById('runningBar')||{}).style.display!=='none';
    fetch(base+'/active').then(function(r){return r.json();}).then(function(list){
      renderRunning(list);
      var nowActive=!!(list&&list.length);
      if(wasActive && !nowActive){ location.reload(); }
      setTimeout(pollRunning, (nowActive?4000:8000));
    }).catch(function(){ setTimeout(pollRunning,8000); });
  }
  if(document.getElementById('runningBar')){ pollRunning(); }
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
            models = list_models_openai(base, backend=backend)
        except RuntimeError as exc:
            raise SystemExit(str(exc))
        if not models:
            print("Geen modellen gevonden op %s." % base)
            return
        print("%-55s" % "MODEL")
        for name in models:
            print("%-55s" % name)


def cmd_device_info(args):
    info = collect_device_info(getattr(args, "device_name", None))
    print("Toestel: %s" % info["hostname"])
    print("Systeem: %s (%s)" % (info["os"], info["arch"]))
    print("CPU:     %s, %s cores, load %s%%" % (info["cpu"], info["cores"], info["cpu_load_percent"]))
    print("RAM:     %s GB totaal, %s GB beschikbaar" % (info["ram_gb"], info["available_ram_gb"]))
    send_device_info(info, getattr(args, "central_url", None), quiet=False)


def cmd_run(args):
    backend = getattr(args, "backend", "ollama") or "ollama"
    if backend == "ollama":
        base = normalize_url(args.ollama)
    else:
        base = normalize_url(getattr(args, "base_url", None),
                             default_port=BACKEND_DEFAULT_PORT[backend])
    if backend in MANAGED_BACKENDS and is_local_endpoint(base) and not is_backend_available(base, backend):
        print("%s is niet bereikbaar, proberen te starten..." % BACKEND_LABELS.get(backend, backend), flush=True)
        ok, msg = start_backend(backend)
        print(msg, flush=True)
    try:
        tests = load_tests(args.tests)
    except FileNotFoundError:
        raise SystemExit("Testbestand '%s' niet gevonden." % args.tests)
    try:
        if backend == "ollama":
            installed = [m["name"] for m in list_models(base)]
        else:
            installed = list_models_openai(base, backend=backend)
    except RuntimeError as exc:
        raise SystemExit(str(exc))

    if args.all:
        models = installed
    else:
        models = args.models or []
    if backend != "ollama" and installed:
        resolved = []
        for name in models:
            if name in installed:
                resolved.append(name)
            else:
                matches = [x for x in installed if x.startswith(name)]
                resolved.append(matches[0] if len(matches) == 1 else name)
        models = resolved
    if not models:
        raise SystemExit("Geef een of meer modellen op met --models, of gebruik --all.")
    if not models:
        raise SystemExit("Geen modellen opgegeven.")

    machine = machine_info(base, backend=backend, device_name=getattr(args, "device_name", None))
    remote = not machine.get("backend_local", True)
    active_id = uuid.uuid4().hex
    central_url = getattr(args, "central_url", None) or os.environ.get("BENCHMARK_CENTRAL_URL")
    try:
        send_device_info(collect_device_info(getattr(args, "device_name", None)), central_url, quiet=False)
    except Exception:
        pass

    def active_report(model_name, done, total, test_id=None, remove=False):
        payload = {
            "id": active_id, "model": model_name, "device": machine["hostname"],
            "done": done, "total": total, "test_id": test_id,
            "state": "done" if remove else "running",
        }
        if central_url:
            try:
                req = urllib.request.Request(
                    central_url.rstrip("/") + "/active",
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3) as resp:
                    resp.read()
            except Exception:
                pass
            return
        try:
            conn = get_db()
            if remove:
                conn.execute("DELETE FROM active_runs WHERE id = ?", (active_id,))
            else:
                now = time.time()
                conn.execute(
                    """INSERT INTO active_runs (id, model, device, done, total, test_id, started, updated)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET model=excluded.model, device=excluded.device,
                    done=excluded.done, total=excluded.total, test_id=excluded.test_id,
                    updated=excluded.updated""",
                    (active_id, model_name, machine["hostname"], done, total, test_id, now, now),
                )
            conn.commit()
            conn.close()
        except Exception:
            pass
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
            active_report(model, 0, len(tests))
            for test_idx, test in enumerate(tests):
                active_report(model, test_idx, len(tests), test["id"])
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
                        raw, wall = generate_openai(base, model, test["prompt"], args.temperature, args.timeout, backend=backend)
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
            active_report(model, len(tests), len(tests), remove=True)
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
    active_report("", 0, 0, remove=True)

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


STRATA_INSTALL_DIR = os.path.expanduser("~/.local/share/strata/install")
STRATA_CONFIG_FILE = os.path.join(STRATA_INSTALL_DIR, "strata-inkling-2-mini-sq-15.json")
STRATA_LOG_FILE = os.path.join(STRATA_INSTALL_DIR, "strata-serve.out")
OLLAMA_LAUNCH_AGENT = "be.dictus.ollama-serve"
OLLAMA_PLIST = os.path.expanduser("~/Library/LaunchAgents/be.dictus.ollama-serve.plist")
MANAGED_BACKENDS = ("ollama", "strata")


def _strata_cli():
    for candidate in (os.path.expanduser("~/.local/bin/strata"), shutil.which("strata")):
        if candidate and os.path.exists(candidate):
            return candidate
    return None


def _strata_pids():
    try:
        out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    pids = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        pid_text, cmd = parts
        if (("-m serve.server" in cmd and "--engine strata" in cmd)
                or ("serve/server.py" in cmd and "--engine strata" in cmd)
                or ("strata_control.runtime" in cmd and "launch-" in cmd)
                or ("/strata-inkling --serve" in cmd)):
            try:
                pids.append(int(pid_text))
            except ValueError:
                pass
    return pids


def _ollama_pids():
    try:
        out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    pids = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        pid_text, cmd = parts
        if "ollama serve" in cmd or "/Contents/MacOS/Ollama" in cmd:
            try:
                pids.append(int(pid_text))
            except ValueError:
                pass
    return pids


def _stop_ollama():
    try:
        subprocess.run(["osascript", "-e", 'tell application "Ollama" to quit'], capture_output=True, timeout=10)
    except Exception:
        pass
    uid = os.getuid()
    try:
        subprocess.run(["launchctl", "bootout", "gui/%d/%s" % (uid, OLLAMA_LAUNCH_AGENT)],
                       capture_output=True, timeout=15)
    except Exception:
        pass
    for pid in _ollama_pids():
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
    deadline = time.time() + 10
    while time.time() < deadline and _ollama_pids():
        time.sleep(0.5)
    for pid in _ollama_pids():
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
    deadline = time.time() + 10
    while time.time() < deadline and is_backend_available(BACKEND_DEFAULT_URL["ollama"], "ollama"):
        time.sleep(0.5)


def _start_ollama(wait_s=90):
    uid = os.getuid()
    domain = "gui/%d" % uid
    label = "%s/%s" % (domain, OLLAMA_LAUNCH_AGENT)
    try:
        loaded = subprocess.run(["launchctl", "print", label], capture_output=True).returncode == 0
        if loaded:
            subprocess.run(["launchctl", "kickstart", "-k", label], capture_output=True, timeout=15)
        elif os.path.exists(OLLAMA_PLIST):
            subprocess.run(["launchctl", "bootstrap", domain, OLLAMA_PLIST], capture_output=True, timeout=15)
        else:
            subprocess.run(["open", "-a", "Ollama"], capture_output=True, timeout=15)
    except Exception as exc:
        return False, "Ollama starten mislukt: %s" % exc
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if is_backend_available(BACKEND_DEFAULT_URL["ollama"], "ollama"):
            return True, "Ollama is gestart."
        time.sleep(1)
    return False, "Ollama is niet bereikbaar na starten."


def backend_status(backend):
    backend = (backend or "").lower()
    base = BACKEND_DEFAULT_URL.get(backend, "")
    running = bool(base) and is_backend_available(base, backend)
    return {"backend": backend, "running": running, "available": running,
            "managed": backend in MANAGED_BACKENDS}


def stop_backend(backend):
    backend = (backend or "").lower()
    if backend not in MANAGED_BACKENDS:
        return False, "Stoppen wordt niet beheerd voor %s." % backend
    if backend == "ollama":
        base = BACKEND_DEFAULT_URL.get(backend, "")
        if not _ollama_pids() and not is_backend_available(base, backend):
            return True, "Ollama draait niet."
        _stop_ollama()
        return True, "Ollama is gestopt."
    base = BACKEND_DEFAULT_URL.get(backend, "")
    if not _strata_pids() and not is_backend_available(base, backend):
        return True, "STRATA draait niet."
    cli = _strata_cli()
    if cli:
        try:
            subprocess.run([cli, "launch", "--stop"], capture_output=True, text=True, timeout=30)
        except Exception:
            pass
    deadline = time.time() + 10
    while time.time() < deadline and _strata_pids():
        for pid in _strata_pids():
            try:
                os.kill(pid, signal.SIGTERM)
            except Exception:
                pass
        time.sleep(0.5)
    for pid in _strata_pids():
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
    deadline = time.time() + 10
    while time.time() < deadline and is_backend_available(base, backend):
        time.sleep(0.5)
    return True, "STRATA is gestopt."


def start_backend(backend, wait_s=240, restart=False):
    backend = (backend or "").lower()
    if backend not in MANAGED_BACKENDS:
        return False, "Automatisch starten is niet ingesteld voor %s." % backend
    base = BACKEND_DEFAULT_URL.get(backend, "")
    if is_backend_available(base, backend):
        if not restart:
            return True, "%s draait al." % BACKEND_LABELS.get(backend, backend)
        stop_backend(backend)
    if backend == "ollama":
        return _start_ollama(min(wait_s, 90))
    cli = _strata_cli()
    if not cli:
        return False, "Het strata-commando is niet gevonden."
    cmd = [cli, "launch", "--family", "inkling-2-mini", "--model", "sq-15", "--no-tui", "--yes"]
    env = dict(os.environ)
    env["PATH"] = os.path.expanduser("~/.local/bin") + os.pathsep + os.environ.get("PATH", "")
    for attempt in range(2):
        if is_backend_available(base, backend):
            return True, "STRATA is gestart."
        try:
            log = open(STRATA_LOG_FILE, "ab")
            proc = subprocess.Popen(cmd, cwd=os.path.expanduser("~"), stdout=log, stderr=log,
                                    stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        except Exception as exc:
            return False, "STRATA starten mislukt: %s" % exc
        deadline = time.time() + wait_s
        while time.time() < deadline:
            if is_backend_available(base, backend):
                return True, "STRATA is gestart."
            if proc.poll() is not None:
                break
            time.sleep(1)
        if proc.poll() is not None and proc.returncode == 0:
            for _ in range(5):
                if is_backend_available(base, backend):
                    return True, "STRATA is gestart."
                time.sleep(1)
        stop_backend(backend)
        time.sleep(2)
    if is_backend_available(base, backend):
        return True, "STRATA is gestart."
    return False, "STRATA is niet bereikbaar na starten. Controleer %s." % STRATA_LOG_FILE


def _run_model_background(model, backend="ollama"):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--backend", backend, "run", "--models", model, "--no-report"]
    env = os.environ.copy()
    try:
        print("[%s] test starten: %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), model), flush=True)
        subprocess.Popen(cmd, cwd=str(Path(__file__).resolve().parent), env=env)
    except Exception as exc:
        print("[%s] test starten mislukt voor %s: %s" % (
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), model, exc), flush=True)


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
        elif self.path == "/active":
            self._send(200, load_active_runs())
        elif self.path == "/devices":
            self._send(200, load_device_infos())
        elif self.path.startswith("/backend-status"):
            self._send(200, {b: backend_status(b) for b in BACKENDS})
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
        if self.path == "/device-info":
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send(400, {"error": "invalid json"})
                return
            hostname = str(data.get("hostname") or "").strip()
            if not hostname or hostname == "?":
                self._send(400, {"error": "hostname ontbreekt"})
                return
            data["hostname"] = hostname
            try:
                save_device_info(data)
            except Exception as exc:
                self._send(500, {"error": str(exc)})
                return
            self._send(200, {"status": "ok", "hostname": hostname})
            return
        if self.path == "/active":
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send(400, {"error": "invalid json"})
                return
            try:
                conn = get_db()
                if data.get("state") == "done":
                    conn.execute("DELETE FROM active_runs WHERE id = ?", (str(data.get("id") or ""),))
                else:
                    now = time.time()
                    conn.execute(
                        """INSERT INTO active_runs (id, model, device, done, total, test_id, started, updated)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET model=excluded.model, device=excluded.device,
                        done=excluded.done, total=excluded.total, test_id=excluded.test_id,
                        updated=excluded.updated""",
                        (str(data.get("id") or uuid.uuid4().hex), str(data.get("model") or ""),
                         str(data.get("device") or ""), int(data.get("done") or 0), int(data.get("total") or 0),
                         data.get("test_id"), now, now),
                    )
                conn.commit()
                conn.close()
            except Exception as exc:
                self._send(500, {"error": str(exc)})
                return
            self._send(200, {"status": "ok"})
            return
        if self.path == "/jobs/claim":
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send(400, {"error": "invalid json"})
                return
            raw_device = str(data.get("device") or "")
            worker = str(data.get("worker") or "")
            device = _device_key(raw_device)
            try:
                conn = get_db()
                now = time.time()
                conn.execute(
                    """INSERT INTO workers (device, last_seen, worker) VALUES (?, ?, ?)
                    ON CONFLICT(device) DO UPDATE SET last_seen=excluded.last_seen, worker=excluded.worker""",
                    (raw_device, now, worker),
                )
                rows = conn.execute("SELECT * FROM jobs WHERE status = 'pending' ORDER BY id").fetchall()
                job = None
                for row in rows:
                    if _device_key(row["device"]) == device:
                        cur = conn.execute(
                            "UPDATE jobs SET status='running', claimed=?, worker=? WHERE id=? AND status='pending'",
                            (now, worker, row["id"]),
                        )
                        if cur.rowcount:
                            job = {"id": row["id"], "device": row["device"], "model": row["model"],
                                   "backend": row["backend"] or "ollama"}
                        break
                conn.commit()
                conn.close()
            except Exception as exc:
                self._send(500, {"error": str(exc)})
                return
            self._send(200, {"job": job})
            return
        if self.path == "/jobs/finish":
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send(400, {"error": "invalid json"})
                return
            try:
                conn = get_db()
                conn.execute(
                    "UPDATE jobs SET status='done', finished=?, error=? WHERE id=?",
                    (time.time(), data.get("error"), int(data.get("id") or 0)),
                )
                conn.commit()
                conn.close()
            except Exception as exc:
                self._send(500, {"error": str(exc)})
                return
            self._send(200, {"status": "ok"})
            return
        if self.path in ("/backend/start", "/backend/stop"):
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send(400, {"error": "invalid json"})
                return
            backend = str(data.get("backend") or "strata").strip().lower()
            if backend not in MANAGED_BACKENDS:
                self._send(400, {"error": "deze backend kan niet worden gestart of gestopt: %s" % backend})
                return
            if self.path == "/backend/start":
                ok, msg = start_backend(backend, restart=True)
            else:
                ok, msg = stop_backend(backend)
            if not ok:
                self._send(400, {"error": msg, "message": msg})
                return
            self._send(200, {"status": "ok", "message": msg, "backend": backend})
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
            backend = str(data.get("backend", "ollama")).strip().lower()
            if backend not in BACKENDS:
                self._send(400, {"error": "onbekende backend: %s" % backend})
                return
            device = str(data.get("device") or "").strip()
            local = device in ("", "__local__") or _device_key(device) == _device_key(socket.gethostname())
            if local:
                if not is_backend_available(BACKEND_DEFAULT_URL.get(backend, ""), backend):
                    if backend in MANAGED_BACKENDS:
                        ok, msg = start_backend(backend)
                        if not ok:
                            self._send(400, {"error": msg})
                            return
                    else:
                        self._send(400, {"error": "Backend %s is niet bereikbaar op %s. Start die eerst." % (
                            BACKEND_LABELS.get(backend, backend), BACKEND_DEFAULT_URL.get(backend))})
                        return
                threading.Thread(target=_run_model_background, args=(model,), kwargs={"backend": backend}, daemon=True).start()
                self._send(202, {"status": "started", "model": model, "backend": backend, "device": _device_key(socket.gethostname())})
                return
            try:
                conn = get_db()
                cur = conn.execute(
                    "INSERT INTO jobs (device, model, backend, status, created) VALUES (?, ?, ?, 'pending', ?)",
                    (device, model, backend, time.time()),
                )
                job_id = cur.lastrowid
                conn.commit()
                conn.close()
            except Exception as exc:
                self._send(500, {"error": str(exc)})
                return
            self._send(202, {"status": "queued", "model": model, "backend": backend, "device": device, "job_id": job_id})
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


def cmd_worker(args):
    central = getattr(args, "central_url", None) or os.environ.get("BENCHMARK_CENTRAL_URL")
    if not central:
        raise SystemExit("Geef --central-url op of zet BENCHMARK_CENTRAL_URL.")
    central = central.rstrip("/")
    raw = socket.gethostname()
    device = (getattr(args, "device_name", None) or os.environ.get("BENCHMARK_DEVICE_NAME")
              or ("pve3 - OpenCode" if raw == "OpenCode" else raw))
    interval = max(1, getattr(args, "interval", 3))
    print("Worker gestart voor toestel '%s'. Server: %s" % (device, central), flush=True)
    try:
        send_device_info(collect_device_info(device), central, quiet=False)
    except Exception:
        pass
    while True:
        job = None
        try:
            req = urllib.request.Request(
                central + "/jobs/claim",
                data=json.dumps({"device": device, "worker": raw}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                job = (json.loads(resp.read().decode("utf-8") or "{}") or {}).get("job")
        except Exception as exc:
            print("Kan geen taak ophalen: %s" % exc, flush=True)
        if not job:
            if getattr(args, "once", False):
                return
            time.sleep(interval)
            continue
        model = job.get("model")
        backend = job.get("backend") or "ollama"
        print("Taak: %s (backend %s)" % (model, backend), flush=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--backend", backend,
               "--central-url", central, "run", "--models", model, "--no-report",
               "--device-name", device]
        error = None
        try:
            rc = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent)).returncode
            if rc != 0:
                error = "exit %s" % rc
        except Exception as exc:
            error = str(exc)
        try:
            req = urllib.request.Request(
                central + "/jobs/finish",
                data=json.dumps({"id": job.get("id"), "error": error}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp.read()
        except Exception:
            pass
        if getattr(args, "once", False):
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
                        help="backend om te testen: ollama (standaard), llamacpp, strata of magnitude")
    parser.add_argument("--base-url", default=None,
                        help="basis-URL van de backend (llamacpp/strata: http://127.0.0.1:8080, "
                             "magnitude: http://127.0.0.1:10100)")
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

    p_info = sub.add_parser("device-info", help="haal toestelinfo (CPU, RAM, load) op en stuur die naar de server")
    p_info.add_argument("--device-name", default=None, help="naam van dit toestel (standaard: hostnaam; env: BENCHMARK_DEVICE_NAME)")
    p_info.set_defaults(func=cmd_device_info)

    p_worker = sub.add_parser("worker", help="luistert naar testtaken van de centrale server en voert ze lokaal uit")
    p_worker.add_argument("--device-name", default=None, help="naam van dit toestel (standaard: hostnaam; env: BENCHMARK_DEVICE_NAME)")
    p_worker.add_argument("--interval", type=int, default=3, help="seconden tussen controles (standaard: 3)")
    p_worker.add_argument("--once", action="store_true", help="een taak uitvoeren en stoppen")
    p_worker.set_defaults(func=cmd_worker)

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
