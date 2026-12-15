#!/usr/bin/env python3
"""Add or update the qwen4 provider in Pi's models.json, leaving the rest untouched.

Usage: pi_config.py BASE_URL API_KEY_FILE
"""
import json
import os
import shlex
import sys
from pathlib import Path

url, key_file = sys.argv[1:]
path = Path(os.environ.get("PI_CODING_AGENT_DIR", Path.home() / ".pi/agent")) / "models.json"
try:
    config = json.loads(path.read_text()) if path.exists() else {}
    providers = config.setdefault("providers", {})
except (ValueError, AttributeError) as error:
    sys.exit(f"cannot parse {path}, left unchanged: {error}")

providers["qwen4"] = {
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
        "id": "qwen4-35b-a3b",
        "name": "Qwen4 35B-A3B (local)",
        "reasoning": True,
        "input": ["text", "image"],
        "contextWindow": 131072,
        "maxTokens": 32768,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        # The model knows off, low, high and xhigh.
        "thinkingLevelMap": {"off": "none", "minimal": None, "low": "low", "medium": None,
                             "high": "high", "xhigh": "xhigh"},
    }],
}
path.parent.mkdir(parents=True, exist_ok=True)
temporary = path.with_name(f"models.json.{os.getpid()}")
temporary.write_text(json.dumps(config, indent=2) + "\n")
temporary.replace(path)
