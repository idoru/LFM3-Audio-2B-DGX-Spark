"""The agent's tool schemas for engine warmup and standalone GPU checks."""

import json
from pathlib import Path

TOOLS = json.loads((Path(__file__).resolve().parents[1] / "agent/catalog.json").read_text(encoding="utf-8"))
