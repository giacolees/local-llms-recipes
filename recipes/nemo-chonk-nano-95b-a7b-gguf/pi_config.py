#!/usr/bin/env python3
"""Add or update the nemo-chonk provider in Pi's models.json, leaving the rest untouched.

Usage: pi_config.py BASE_URL API_KEY_FILE [CONTEXT]

The GGUF builds of NemoChonk Nano are text-only. Upstream tested them up to
2048 tokens/sequence, but llama.cpp implements the model's DSA sparse attention
and only the attention layers keep KV cache, so the recipe runs 256K context
(2048 leaves Pi no room for its system prompt + tools). The default and any
CHONK_CTX override are encoded in the advertised limits. The chat template
renders low/high/max reasoning effort distinctly and rejects other values with
a 400, so off/minimal/medium stay hidden rather than mapped.
"""
import json
import os
import shlex
import sys
from pathlib import Path

if len(sys.argv) not in (3, 4):
    sys.exit("usage: pi_config.py BASE_URL API_KEY_FILE [CONTEXT]")
url, key_file = sys.argv[1:3]
try:
    context = int(sys.argv[3]) if len(sys.argv) == 4 else 262144
except ValueError:
    sys.exit("CONTEXT must be a positive integer")
if context <= 0:
    sys.exit("CONTEXT must be a positive integer")
path = Path(os.environ.get("PI_CODING_AGENT_DIR", Path.home() / ".pi/agent")) / "models.json"
try:
    config = json.loads(path.read_text()) if path.exists() else {}
    if not isinstance(config, dict):
        raise ValueError("top-level value must be an object")
    providers = config.setdefault("providers", {})
    if not isinstance(providers, dict):
        raise ValueError("providers must be an object")
except (ValueError, AttributeError, TypeError) as error:
    sys.exit(f"cannot parse {path}, left unchanged: {error}")

providers["nemo-chonk"] = {
    "baseUrl": url,
    "api": "openai-completions",
    # Pi runs this per request, so the key itself is not copied here.
    "apiKey": f"!cat {shlex.quote(key_file)}",
    "compat": {
        "supportsDeveloperRole": False,
        "supportsStore": False,
        "supportsReasoningEffort": True,
        "thinkingFormat": "openai",
        "maxTokensField": "max_tokens",
    },
    "models": [{
        "id": "nemo-chonk-nano-95b-a7b",
        "name": "Mistral 5 Nano 95B-A7B (local GGUF)",
        "reasoning": True,
        "input": ["text"],
        "contextWindow": context,
        "maxTokens": min(8192, context),
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        # The template renders low/high/max distinctly; anything else 400s.
        "thinkingLevelMap": {"off": None, "minimal": None, "low": "low", "medium": None,
                             "high": "high", "xhigh": "max", "max": "max"},
    }],
}
path.parent.mkdir(parents=True, exist_ok=True)
temporary = path.with_name(f"models.json.{os.getpid()}")
temporary.write_text(json.dumps(config, indent=2) + "\n")
temporary.replace(path)