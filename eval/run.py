"""Run the eval: python -m eval.run [--model M] [--cases id ...] [--out eval/results]

Needs GROQ_API_KEY. Runs the structured per-file analyzer on every case in eval/cases/,
scores the findings (see eval/metrics.py) and writes results/<timestamp>_<model>.json and .md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from autoreview.analyzer import analyze_file
from autoreview.llm import MissingAPIKeyError, default_model, get_llm

from .dataset import CASES_DIR, Case, load_cases
from .metrics import aggregate, score_case, to_markdown

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run_eval(cases: list[Case], llm, model: str = "", tolerance: int = 2, log=print) -> dict:
    results = []
    for case in cases:
        start = time.perf_counter()
        review = analyze_file(case.as_file(), llm)
        latency = time.perf_counter() - start
        result = score_case(case, review.findings, latency, error=review.error, tolerance=tolerance)
        result["parse_mode"] = review.parse_mode
        results.append(result)
        status = "clean" if case.clean else f"{result['caught']}/{result['bugs']} caught"
        log(f"  {case.id:<28} {status:<12} {result['findings']} finding(s)  {latency:.1f}s")
    meta = {
        "model": model,
        "tolerance": tolerance,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return {"meta": meta, "summary": aggregate(results), "results": results}


def write_report(report: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = report["meta"]["timestamp"].replace(":", "").replace("-", "")
    slug = re.sub(r"[^A-Za-z0-9.]+", "-", report["meta"]["model"] or "model").strip("-")
    json_path = out_dir / f"{stamp}_{slug}.json"
    md_path = json_path.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(to_markdown(report["summary"], report["results"], report["meta"]), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="python -m eval.run", description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=None, help=f"Groq model (default {default_model()}).")
    parser.add_argument("--cases", nargs="*", help="Only these case ids (default: all).")
    parser.add_argument("--cases-dir", default=str(CASES_DIR))
    parser.add_argument("--tolerance", type=int, default=2, help="Line tolerance for a match (default 2).")
    parser.add_argument("--out", default=str(RESULTS_DIR), help="Output directory.")
    args = parser.parse_args(argv)

    model = args.model or default_model()
    try:
        llm = get_llm(model)
    except MissingAPIKeyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    cases = load_cases(args.cases_dir, only=args.cases)
    if not cases:
        print("error: no cases found", file=sys.stderr)
        return 2

    print(f"Running {len(cases)} case(s) with {model} ...")
    report = run_eval(cases, llm, model=model, tolerance=args.tolerance)
    json_path, md_path = write_report(report, Path(args.out))
    print()
    print(md_path.read_text(encoding="utf-8"))
    print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
