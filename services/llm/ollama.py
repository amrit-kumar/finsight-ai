"""
The local language model (ADR-0003): Ollama's chat API over HTTP, and nothing more. Every call reports its tokens and
time, because a local model's price is paid in latency.
"""

import json
import os
import urllib.error
import urllib.request

OLLAMA = os.environ.get("FINSIGHT_OLLAMA", "http://127.0.0.1:11434")
MODEL = os.environ.get("FINSIGHT_LLM_MODEL", "qwen2.5:3b")


class Unavailable(Exception):
    """Ollama is not running, or the model has not been pulled."""


def chat(messages: list[dict], model: str = MODEL, tools: list[dict] | None = None, format: dict | None = None,
         timeout: float = 300) -> dict:
    """One chat turn, not streamed, at temperature 0 with a fixed seed - as repeatable as the runtime allows.
    `format` is a JSON schema the answer must follow, for callers that parse it."""
    body = {"model": model, "messages": messages, "stream": False, "options": {"temperature": 0, "seed": 7}}
    if tools:
        body["tools"] = tools
    if format:
        body["format"] = format
    request = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as refused:  # a 404 names a model that has not been pulled
        raise Unavailable(f"Ollama answered {refused.code}: {refused.read().decode(errors='replace')[:200]}") from refused
    except (urllib.error.URLError, TimeoutError) as down:
        raise Unavailable(f"Ollama is not reachable at {OLLAMA}: {down}") from down
    return {
        "content": reply["message"].get("content", ""),
        "tool_calls": reply["message"].get("tool_calls", []),
        "usage": {"model": reply.get("model", model), "prompt_tokens": reply.get("prompt_eval_count", 0),
                  "completion_tokens": reply.get("eval_count", 0), "seconds": reply.get("total_duration", 0) / 1e9},
    }
