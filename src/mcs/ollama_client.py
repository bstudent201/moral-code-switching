# Minimal Ollama HTTP client (stdlib only).

import json
import sys
import urllib.request

from . import config


def _post(path: str, body: dict, timeout: int = 3600):
    req = urllib.request.Request(
        config.OLLAMA_BASE + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def server_version() -> str:
    with urllib.request.urlopen(config.OLLAMA_BASE + "/api/version",
                                timeout=5) as r:
        return json.load(r)["version"]


def pull(model_tag: str) -> None:
    """Pull a model, streaming progress lines to stderr."""
    print(f"pulling {model_tag} ...", file=sys.stderr)
    last = ""
    with _post("/api/pull", {"model": model_tag}) as r:
        for raw in r:
            msg = json.loads(raw)
            status = msg.get("status", "")
            if "total" in msg and "completed" in msg:
                pct = 100 * msg["completed"] / max(msg["total"], 1)
                line = f"  {status} {pct:5.1f}%"
            else:
                line = f"  {status}"
            if line != last:
                print(line, file=sys.stderr)
                last = line
            if msg.get("error"):
                raise RuntimeError(msg["error"])
    print(f"  done: {model_tag}", file=sys.stderr)


def chat(model_tag: str, user_message: str, seed: int,
         gen: dict | None = None) -> tuple[str, str]:
    """One single-turn chat call. Returns (response_text, done_reason)."""
    g = dict(gen or config.GEN)
    options = {"temperature": g["temperature"], "top_p": g["top_p"],
               "num_predict": g["max_tokens"], "seed": seed}
    body = {"model": model_tag,
            "messages": [{"role": "user", "content": user_message}],
            "stream": False, "options": options}
    with _post("/api/chat", body) as r:
        resp = json.load(r)
    return (resp["message"]["content"] or "").strip(), resp.get("done_reason", "")
