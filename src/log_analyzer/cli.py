import argparse, os, glob, json, sys
from rich.console import Console
from rich.panel import Panel
from .analyzer import Analyzer

console = Console()

def analyze_path(path: str, az: Analyzer):
    if path == "-":
        text = sys.stdin.read()
    else:
        with open(path, "r", errors="ignore") as f:
            text = f.read()
    return az.explain(text)

def main():
    ap = argparse.ArgumentParser(prog="ai-log-analyzer")
    ap.add_argument("path", help="file or directory; use '-' for stdin")
    ap.add_argument("--json", action="store_true", help="print JSON output")
    ap.add_argument("--recursive", action="store_true")
    args = ap.parse_args()

    az = Analyzer()
    paths = []
    if os.path.isdir(args.path):
        patterns = ["*.log", "*.out", "*.txt"]
        for pat in patterns:
            paths.extend(glob.glob(os.path.join(args.path, "**", pat), recursive=args.recursive))
    else:
        paths = [args.path]

    results = []
    for p in paths:
        result = analyze_path(p, az)
        if args.json:
            results.append(result.model_dump())
        else:
            console.print(Panel.fit(
                f"[bold]{p}[/bold]\n"
                f"Product: {result.product}\n"
                f"Error: {result.error_type}\n"
                f"Root cause: {result.root_cause}\n"
                f"Severity: {result.severity}\n"
                f"Confidence: {result.confidence:.2f}\n"
                f"Fixes: " + "; ".join(f.title for f in result.possible_fixes)
            ))
    if args.json:
        print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()