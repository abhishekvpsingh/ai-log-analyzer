
import re
from dataclasses import dataclass
from typing import Tuple

@dataclass
class ParseResult:
    product: str
    error_type: str
    message: str
    context: str

SPARK_HINTS = ["org.apache.spark", "SparkContext", "ExecutorLostFailure", "Py4JJavaError"]
AIRFLOW_HINTS = ["airflow.", "DAG", "TaskInstance", "dagbag.py", "ImportError", "ModuleNotFoundError"]
EMR_HINTS = ["EMR", "Step failed", "YARN", "Hadoop"]

SPARK_PATTERNS = [
    (r"ExecutorLostFailure", "ExecutorLostFailure"),
    (r"OutOfMemoryError|GC overhead limit exceeded", "OutOfMemory"),
    (r"Task not serializable", "NotSerializable"),
    (r"Py4JJavaError", "Py4JJavaError"),
]

AIRFLOW_PATTERNS = [
    (r"ImportError: (.+)", "ImportError"),
    (r"ModuleNotFoundError: (.+)", "ModuleNotFoundError"),
    (r"TaskTimeout", "TaskTimeout"),
    (r"SQLAlchemyError", "SQLAlchemyError"),
]

EMR_PATTERNS = [
    (r"Step .*FAILED|FAILED with exit code", "StepFailure"),
]


def _product(text: str) -> str:
    t = text
    if any(h in t for h in SPARK_HINTS):
        return "spark"
    if any(h in t for h in AIRFLOW_HINTS):
        return "airflow"
    if any(h in t for h in EMR_HINTS):
        return "emr"
    return "generic"


def _classify(text: str, patterns: list[tuple[str, str]]) -> tuple[str, int]:
    for pat, label in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            # return start index to extract context window near the match
            return label, m.start()
    return "Unknown", max(0, len(text) - 1)


def parse(text: str) -> ParseResult:
    prod = _product(text)
    pats = {
        "spark": SPARK_PATTERNS,
        "airflow": AIRFLOW_PATTERNS,
        "emr": EMR_PATTERNS,
        "generic": [],
    }[prod]
    label, pos = _classify(text, pats)
    lines = text.splitlines()
    # find line index around the position
    char_count = 0
    line_idx = 0
    for i, line in enumerate(lines):
        char_count += len(line) + 1
        if char_count >= pos:
            line_idx = i
            break
    start = max(0, line_idx - 8)
    end = min(len(lines), line_idx + 16)
    window = "\n".join(lines[start:end])
    message = lines[line_idx] if lines else text[:200]
    return ParseResult(product=prod, error_type=label, message=message, context=window)