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


def machine_info(base, backend="ollama"):
    info = {
        "hostname": socket.gethostname(),
        "system": platform.system(),
        "release": platform.release(),
        "arch": platform.machine(),
        "cpu": _cpu_name(),
        "cores": os.cpu_count(),
        "ram_gb": _total_ram_gb(),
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
                    "auto": 0,
                    "auto_pass": 0,
                    "auto_fail": 0,
                    "total_s": [],
                    "load_s": [],
                    "eval_rate": [],
                    "eval_tokens": [],
                    "correctness": [],
                    "completeness": [],
                }
                groups[key] = group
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
body{margin:0;padding:24px;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;background:#f4f5f7;color:#1d2330}
h1{font-size:24px;margin:0 0 4px}
h2{font-size:18px;margin:32px 0 10px;padding-top:8px;border-top:2px solid #d9dde5}
.meta{color:#5b6474;font-size:13px;margin-bottom:18px}
table{border-collapse:collapse;width:100%;background:#fff;border-radius:8px;overflow:hidden;box-shadow:0 1px 2px rgba(0,0,0,.08);font-size:13.5px}
th,td{padding:8px 10px;text-align:left;border-bottom:1px solid #e6e9ef;vertical-align:top}
th{background:#eef1f5;font-weight:600;white-space:nowrap}
td.num,th.num{text-align:right;white-space:nowrap}
.prompt{background:#fff;border-left:4px solid #3b6fd8;padding:10px 14px;border-radius:0 6px 6px 0;margin:8px 0 12px;box-shadow:0 1px 2px rgba(0,0,0,.06)}
.prompt .id{font-size:12px;color:#5b6474;margin-right:8px;font-weight:600;text-transform:uppercase;letter-spacing:.03em}
.card{background:#fff;border-radius:8px;padding:12px 14px;margin-bottom:10px;box-shadow:0 1px 2px rgba(0,0,0,.08)}
.card .head{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:6px}
.model{font-weight:700}
.host{color:#5b6474;font-size:13px}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:600}
.badge.ok{background:#dff3e4;color:#146c2e}
.badge.fail{background:#fde3e3;color:#a01b1b}
.badge.none{background:#eceff4;color:#5b6474}
.badge.manual{background:#e4eafc;color:#27448f}
pre{white-space:pre-wrap;word-break:break-word;margin:6px 0 8px;background:#f7f8fa;border:1px solid #e6e9ef;border-radius:6px;padding:10px;font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.metrics{color:#5b6474;font-size:12.5px}
.metrics b{color:#1d2330;font-weight:600}
.note{color:#3a3f4b;font-size:13px;margin-top:4px}
details summary{cursor:pointer;color:#5b6474;font-size:13px}
""")
    parts.append("</style></head><body>")
    parts.append("<h1>LLM benchmark-rapport</h1>")
    created = ", ".join(sorted({str(d.get("created", "")) for d in datasets if d.get("created")}))
    parts.append("<div class='meta'>Gemaakt op %s &middot; resultaatbestanden: %d</div>" % (
        _esc(datetime.datetime.now().strftime("%Y-%m-%d %H:%M")), len(datasets)))

    # Samenvatting
    parts.append("<h2>Samenvatting</h2><table><thead><tr>")
    headers = ["Toestel", "Model", "Tests", "Auto-check", "Totaal (s)", "Tokens/s", "Output-tokens",
               "Laadtijd (s)", "Correctheid (0-5)", "Volledigheid (0-5)"]
    for head in headers:
        cls = " class='num'" if head not in ("Toestel", "Model") else ""
        parts.append("<th%s>%s</th>" % (cls, _esc(head)))
    parts.append("</tr></thead><tbody>")
    for row in rows:
        machine = row["machine"]
        tests_text = str(row["total"] - row["errors"])
        if row["errors"]:
            tests_text += " (+%d fout)" % row["errors"]
        auto_text = "%d/%d" % (row["auto_pass"], row["auto"])
        if row["auto_fail"]:
            auto_text += " &middot; %d fout" % row["auto_fail"]
        parts.append("<tr>")
        device_cell = "<b>%s</b><br><span class='host'>%s</span>" % (
            _esc(machine.get("hostname") or "?"), _esc(machine_label(machine)))
        backend = machine.get("backend")
        if backend and backend != "ollama":
            device_cell += "<br><span class='host'>via %s op %s</span>" % (
                _esc(backend.capitalize()), _esc(machine.get("backend_url")))
        elif machine.get("ollama_local") is False:
            device_cell += "<br><span class='host'>via Ollama op %s</span>" % _esc(machine.get("ollama_url"))
        parts.append("<td>%s</td>" % device_cell)
        parts.append("<td><b>%s</b></td>" % _esc(row["model"]))
        parts.append("<td class='num'>%s</td>" % _esc(tests_text))
        parts.append("<td class='num'>%s</td>" % auto_text)
        parts.append("<td class='num'>%s</td>" % _num(_avg(row["total_s"]), 1))
        parts.append("<td class='num'>%s</td>" % _num(_avg(row["eval_rate"]), 1))
        parts.append("<td class='num'>%s</td>" % _num(_avg(row["eval_tokens"]), 0))
        parts.append("<td class='num'>%s</td>" % _num(_avg(row["load_s"]), 2))
        parts.append("<td class='num'>%s</td>" % _num(_avg(row["correctness"]), 1))
        parts.append("<td class='num'>%s</td>" % _num(_avg(row["completeness"]), 1))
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
            parts.append("<div class='card'><div class='head'>")
            parts.append("<span class='model'>%s</span>" % _esc(entry.get("model")))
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
            parts.append("<pre>%s</pre>" % _esc(entry.get("answer")))
            metrics = entry.get("metrics") or {}
            parts.append(
                "<div class='metrics'>totaal <b>%s s</b> &middot; laden <b>%s s</b> &middot; "
                "prompt <b>%s tok</b> (%s tok/s) &middot; antwoord <b>%s tok</b> (%s tok/s) &middot; "
                "wandklok <b>%s s</b></div>" % (
                    _num(metrics.get("total_s"), 2), _num(metrics.get("load_s"), 3),
                    _esc(metrics.get("prompt_tokens")), _num(metrics.get("prompt_rate"), 1),
                    _esc(metrics.get("eval_tokens")), _num(metrics.get("eval_rate"), 1),
                    _num(metrics.get("wall_s"), 1)))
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

    machine = machine_info(base, backend=backend)
    remote = not machine.get("backend_local", True)
    settings = {
        "tests_file": str(args.tests),
        "temperature": args.temperature,
        "timeout_s": args.timeout,
        "backend": backend,
    }
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = Path(args.out) if args.out else Path(DEFAULT_RESULTS_DIR) / (
        "%s-%s.json" % (re.sub(r"[^A-Za-z0-9._-]+", "_", machine["hostname"]), stamp))
    data = new_result_file(machine, settings)
    save_json(out_path, data)
    print("Toestel: %s (%s)" % (machine["hostname"], machine_label(machine)))
    backend_name = backend.capitalize()
    print("%s:   %s (versie %s)" % (backend_name, base, machine.get("backend_version") or "?"))
    if remote:
        print("LET OP: %s draait op %s, niet op dit toestel." % (backend_name, base))
        print("        De tijd en tokens/s komen van die server. De hardware-info is van dit toestel.")
    print("Tests:   %d uit %s" % (len(tests), args.tests))
    print("Model:   %d" % len(models))
    print("Bestand: %s" % out_path)

    try:
        for model in models:
            print("\n=== %s ===" % model)
            if model not in installed:
                message = "Model '%s' staat niet op de %s-server. Beschikbaar: %s" % (
                    model, backend_name, ", ".join(installed) or "(geen)")
                print("  OVERGESLAGEN: " + message)
                for test in tests:
                    data["entries"].append({
                        "model": model, "device": machine["hostname"],
                        "backend": backend,
                        "test_id": test["id"], "prompt": test["prompt"],
                        "answer": None, "auto": None, "metrics": None,
                        "manual": {"correctness": None, "completeness": None, "note": ""},
                        "error": message,
                    })
                save_json(out_path, data)
                continue

            if backend == "ollama":
                unload_model(base, model)
            else:
                unload_model_openai(base, model)
            for test in tests:
                sys.stdout.write("  %-14s ... " % test["id"])
                sys.stdout.flush()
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
                    }
                    if thinking:
                        entry["thinking"] = thinking
                    metrics = entry["metrics"]
                    print("%s  %s s, %.1f tok/s, %s tok" % (
                        {True: "OK", False: "FAIL", None: "--"}[entry["auto"]["passed"]],
                        _plain(metrics["total_s"], 1), metrics["eval_rate"] or 0,
                        metrics["eval_tokens"]))
                except RuntimeError as exc:
                    entry = {
                        "model": model, "device": machine["hostname"],
                        "backend": backend,
                        "test_id": test["id"], "prompt": test["prompt"],
                        "answer": None, "auto": None, "metrics": None,
                        "manual": {"correctness": None, "completeness": None, "note": ""},
                        "error": str(exc),
                    }
                    print("FOUT: %s" % exc)
                data["entries"].append(entry)
                save_json(out_path, data)
            if backend == "ollama":
                unload_model(base, model)
            else:
                unload_model_openai(base, model)
    except KeyboardInterrupt:
        print("\nGestopt. Tot nu toe behaalde resultaten zijn bewaard.")
        save_json(out_path, data)

    print_summary([data])
    if not args.no_report:
        report_path = out_path.with_suffix(".html")
        render_report([data], report_path)
        print("\nRapport: %s" % report_path)
    print("Resultaten: %s" % out_path)
    print("Beoordeel antwoorden handmatig met: python3 %s review %s" % (
        os.path.basename(__file__), out_path))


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
    path = Path(args.results)
    data = load_result_file(path)
    entries = data["entries"]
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
            save_json(path, data)
        save_json(path, data)
        if stopped:
            print("\nGestopt. Beoordeelde antwoorden zijn bewaard.")
    report_path = Path(args.out) if args.out else path.with_suffix(".html")
    render_report([data], report_path)
    print_summary([data])
    print("\nRapport: %s" % report_path)


def cmd_report(args):
    datasets = [load_result_file(p) for p in args.results]
    out = Path(args.out) if args.out else Path("report.html")
    render_report(datasets, out)
    print_summary(datasets)
    print("\nRapport: %s" % out)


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
    sub = parser.add_subparsers(dest="command")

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
    p_run.set_defaults(func=cmd_run)

    p_review = sub.add_parser("review", help="beoordeel antwoorden handmatig")
    p_review.add_argument("results", help="resultaatbestand (.json)")
    p_review.add_argument("--all", action="store_true", help="ook al beoordeelde antwoorden opnieuw bekijken")
    p_review.add_argument("--out", help="pad voor het HTML-rapport")
    p_review.set_defaults(func=cmd_review)

    p_report = sub.add_parser("report", help="maak een HTML-rapport van resultaatbestanden")
    p_report.add_argument("results", nargs="+", help="een of meer resultaatbestanden (.json), van elk toestel")
    p_report.add_argument("--out", default="report.html", help="pad voor het HTML-rapport (standaard: report.html)")
    p_report.set_defaults(func=cmd_report)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
