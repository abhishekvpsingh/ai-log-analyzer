from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field, field_validator

from .parsers import parse
from .providers import OllamaProvider, Provider


# ===================== Models =====================

class Fix(BaseModel):
    title: str
    steps: List[str] = Field(default_factory=list)

class Analysis(BaseModel):
    product: str
    error_type: str
    root_cause: str
    severity: str
    confidence: float = 0.0
    possible_fixes: List[Fix] = Field(default_factory=list)

    @field_validator("severity", mode="before")
    @classmethod
    def normalize_severity(cls, v: Any) -> str:
        if v is None:
            return "unknown"
        if isinstance(v, (int, float)):
            num = int(v)
            mapping = {
                0: "info",
                1: "low",
                2: "medium",
                3: "high",
                4: "critical",
                5: "critical",
            }
            return mapping.get(num, "unknown")
        lower = str(v).strip().lower()
        alias = {
            "err": "error",
            "error": "error",
            "fatal": "critical",
            "crit": "critical",
            "critical": "critical",
            "warn": "warning",
            "warning": "warning",
            "info": "info",
            "low": "low",
            "medium": "medium",
            "med": "medium",
            "high": "high",
            "severe": "high",
        }
        return alias.get(lower, lower)

    @field_validator("possible_fixes", mode="before")
    @classmethod
    def coerce_fixes(cls, v: Any) -> List[Dict[str, Any]]:
        if v is None:
            return []
        if isinstance(v, str):
            return [{"title": v, "steps": []}]
        if isinstance(v, dict):
            return [v]
        if isinstance(v, list):
            out: List[Dict[str, Any]] = []
            for item in v:
                if isinstance(item, str):
                    out.append({"title": item, "steps": []})
                elif isinstance(item, dict):
                    out.append(item)
            return out
        return []


# ===================== Prompt =====================

PROMPT = """You are an expert data engineer. Analyze the following {product} log snippet.

Error type: {error_type}
Message: {message}

Context:
{context}

Return ONLY a single JSON object with keys:
- product (string)
- error_type (string)
- root_cause (string)
- severity (string or integer severity level)
- confidence (0..1)
- possible_fixes (array of objects with title and steps[])

No extra text, no markdown, no code fences.
"""


# ===================== Parsing helpers =====================

_JSON_BLOCK_RE = re.compile(
    r"```(?:json)?\s*(?P<body>{.*?})\s*```",
    flags=re.DOTALL | re.IGNORECASE,
)

def _strip_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```") and s.endswith("```"):
        # keep inner content only if triple-fenced
        lines = s.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return s

def _try_yaml(s: str) -> Optional[Dict[str, Any]]:
    try:
        data = yaml.safe_load(s)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return None

def _json_relax(s: str) -> Optional[Dict[str, Any]]:
    """Attempt to coerce slightly-invalid JSON to valid JSON."""
    t = s.strip()
    if not t:
        return None
    # If keys/values are single-quoted, try converting to double quotes (naive)
    if "'" in t and '"' not in t:
        t = re.sub(r"(?P<pre>[\{\s,])'(?P<key>[^']+?)'\s*:", r'\g<pre>"\g<key>":', t)
        t = re.sub(r":\s*'(?P<val>[^']*?)'(?P<post>[,\}\s])", r': "\g<val>"\g<post>', t)
    # Remove trailing commas
    t = re.sub(r",(\s*[}\]])", r"\1", t)
    try:
        return json.loads(t)
    except Exception:
        return None

def parse_llm_output(raw: str) -> Dict[str, Any]:
    """
    Robustly parse LLM output:
    - direct JSON
    - fenced ```json blocks
    - JSON object embedded in prose
    - relaxed JSON (single quotes/trailing commas)
    - YAML fallback
    """
    raw = (raw or "").strip()
    if not raw:
        raise ValueError("Empty model output")

    # 1) direct JSON
    try:
        return json.loads(raw)
    except Exception:
        pass

    # 2) fenced block
    m = _JSON_BLOCK_RE.search(raw)
    if m:
        body = m.group("body")
        try:
            return json.loads(body)
        except Exception:
            data = _json_relax(body)
            if data is not None:
                return data

    # 3) first {...} occurrence
    s, e = raw.find("{"), raw.rfind("}")
    if s != -1 and e != -1 and e > s:
        candidate = raw[s : e + 1]
        try:
            return json.loads(candidate)
        except Exception:
            data = _json_relax(candidate)
            if data is not None:
                return data

    # 4) YAML fallback
    data = _try_yaml(raw)
    if isinstance(data, dict):
        return data

    raise ValueError("Could not parse model output as JSON or YAML")


# ===================== Fallback heuristics =====================

def _heuristic_analysis(pr) -> Analysis:
    """
    Deterministic backup when the model output is unparseable.
    Uses the parsed fields from your log regexes.
    """
    product = pr.product or "unknown"
    error_type = pr.error_type or "UnknownError"
    message = (pr.message or "").strip()
    ctx = (pr.context or "")[:500]

    # quick severity heuristics
    sev = "high"
    msg_low = message.lower()
    if any(k in msg_low for k in ["oom", "outofmemory", "gc overhead"]):
        sev = "high"
    elif any(k in msg_low for k in ["warn", "warning"]):
        sev = "warning"
    elif any(k in msg_low for k in ["info"]):
        sev = "info"

    fixes: List[Fix] = []
    if product.lower() == "spark" and ("outofmemory" in msg_low or "gc overhead" in msg_low or "oom" in msg_low):
        fixes = [
            Fix(title="Increase executor memory", steps=[
                "Raise --conf spark.executor.memory and spark.executor.memoryOverhead.",
                "Check container memory limits on the cluster manager."
            ]),
            Fix(title="Reduce shuffle pressure", steps=[
                "Repartition to fewer/wider partitions.",
                "Use map-side combine for wide aggregations.",
                "Cache only when necessary and unpersist aggressively."
            ]),
        ]
    elif product.lower() == "airflow" and ("no module named" in msg_low or "importerror" in msg_low):
        missing = None
        m = re.search(r"no module named ([\w\-\.]+)", msg_low)
        if m:
            missing = m.group(1)
        title = f"Install missing Python module{f' ({missing})' if missing else ''}"
        fixes = [Fix(title=title, steps=[
            "Activate the Airflow env/venv.",
            f"pip install {missing or '<module>'}",
            "Restart the scheduler/webserver."
        ])]

    return Analysis(
        product=product,
        error_type=error_type,
        root_cause=message or "See context for details",
        severity=sev,
        confidence=0.40,
        possible_fixes=fixes,
    )


# ===================== Analyzer =====================

class Analyzer:
    def __init__(self, provider: Optional[Provider] = None, max_ctx: int = 6000):
        self.provider = provider or OllamaProvider()
        self.max_ctx = max_ctx

    def explain(self, text: str) -> Analysis:
        pr = parse(text)
        ctx = pr.context[: self.max_ctx]
        prompt = PROMPT.format(
            product=pr.product, error_type=pr.error_type, message=pr.message, context=ctx
        )

        # 1) first try
        raw = (self.provider.explain(prompt) or "").strip()
        try:
            data = parse_llm_output(raw)
        except Exception:
            # 2) repair round: ask model to convert its previous output to strict JSON
            repaired = (self.provider.reformat_to_json(raw) or "").strip()
            try:
                data = parse_llm_output(repaired)
            except Exception:
                # 3) last resort: deterministic heuristic analysis (no model JSON needed)
                return _heuristic_analysis(pr)

        # accept 'fixes' alias
        if "possible_fixes" not in data and "fixes" in data:
            data["possible_fixes"] = data.pop("fixes")

        # Build pydantic model (handles severity normalization, fixes coercion)
        return Analysis(**data)
