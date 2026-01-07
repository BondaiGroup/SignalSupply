"""
eval_harness.py
JSON in -> scores out

What it does:
- Loads eval cases from a JSON file
- Runs your prompt + each test input through a model runner
- Scores outputs via:
  (A) deterministic checks (required strings, max length, JSON validity, etc.)
  (B) optional LLM-judge scoring
- Writes a scores JSON file + a compact summary

Usage:
  python eval_harness.py --cases eval_cases.json --out scores.json --runs 3

Environment:
  ANTHROPIC_API_KEY - Required for model calls
  EVAL_MODEL - Override default model (default: claude-sonnet-4-20250514)
  JUDGE_MODEL - Override judge model (default: claude-sonnet-4-20250514)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

try:
    import anthropic
except ImportError:
    print("Error: anthropic package not installed. Run: pip install anthropic")
    sys.exit(1)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv is optional


# ----------------------------
# Configuration
# ----------------------------

DEFAULT_MODEL = os.getenv("EVAL_MODEL", "claude-sonnet-4-20250514")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "claude-sonnet-4-20250514")
MAX_TOKENS = 4096


# ----------------------------
# Data structures / schemas
# ----------------------------

@dataclass
class CheckResult:
    name: str
    passed: bool
    score: float  # 0..1
    notes: str = ""


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# ----------------------------
# Deterministic checks
# ----------------------------

def check_max_chars(text: str, max_chars: int) -> CheckResult:
    ok = len(text) <= max_chars
    return CheckResult(
        name=f"max_chars<={max_chars}",
        passed=ok,
        score=1.0 if ok else max(0.0, 1.0 - (len(text) - max_chars) / max_chars),
        notes=f"len={len(text)}"
    )


def check_required_substrings(text: str, required: List[str]) -> CheckResult:
    missing = [s for s in required if s not in text]
    ok = len(missing) == 0
    return CheckResult(
        name="required_substrings",
        passed=ok,
        score=1.0 if ok else max(0.0, 1.0 - len(missing) / max(1, len(required))),
        notes=("missing=" + repr(missing)) if missing else "all present"
    )


def check_forbidden_substrings(text: str, forbidden: List[str]) -> CheckResult:
    found = [s for s in forbidden if s in text]
    ok = len(found) == 0
    return CheckResult(
        name="forbidden_substrings",
        passed=ok,
        score=1.0 if ok else 0.0,
        notes=("found=" + repr(found)) if found else "none found"
    )


def check_regex_match(text: str, pattern: str, must_match: bool = True) -> CheckResult:
    matched = re.search(pattern, text, flags=re.MULTILINE) is not None
    ok = matched if must_match else (not matched)
    return CheckResult(
        name=f"regex_{'must' if must_match else 'must_not'}_match",
        passed=ok,
        score=1.0 if ok else 0.0,
        notes=f"pattern={pattern!r}, matched={matched}"
    )


def check_valid_json(text: str) -> CheckResult:
    try:
        json.loads(text)
        return CheckResult(name="valid_json", passed=True, score=1.0, notes="parsed OK")
    except Exception as e:
        return CheckResult(name="valid_json", passed=False, score=0.0, notes=str(e))


def run_deterministic_checks(output_text: str, checks_spec: Dict[str, Any]) -> List[CheckResult]:
    """
    checks_spec example:
      {
        "max_chars": 1200,
        "required_substrings": ["## Purpose", "## Headline Takeaway"],
        "forbidden_substrings": ["vibes", "ASAP"],
        "regex_must_match": ["^# ", "\\bLegend\\b"],
        "regex_must_not_match": ["\\bASAP\\b"],
        "must_be_json": false
      }
    """
    results: List[CheckResult] = []

    if not checks_spec:
        return results

    if "max_chars" in checks_spec:
        results.append(check_max_chars(output_text, int(checks_spec["max_chars"])))

    if "required_substrings" in checks_spec:
        results.append(check_required_substrings(output_text, list(checks_spec["required_substrings"])))

    if "forbidden_substrings" in checks_spec:
        results.append(check_forbidden_substrings(output_text, list(checks_spec["forbidden_substrings"])))

    for pat in checks_spec.get("regex_must_match", []) or []:
        results.append(check_regex_match(output_text, pat, must_match=True))

    for pat in checks_spec.get("regex_must_not_match", []) or []:
        results.append(check_regex_match(output_text, pat, must_match=False))

    if checks_spec.get("must_be_json", False):
        results.append(check_valid_json(output_text))

    return results


def aggregate_check_score(checks: List[CheckResult]) -> Tuple[float, bool]:
    """
    Returns: (score_0_to_1, all_passed)
    Score is average of check scores. If no checks, returns (1.0, True).
    """
    if not checks:
        return 1.0, True
    score = sum(c.score for c in checks) / len(checks)
    all_passed = all(c.passed for c in checks)
    return score, all_passed


# ----------------------------
# LLM Judge
# ----------------------------

def build_judge_prompt(rubric: Dict[str, Any]) -> str:
    """
    rubric example:
      {
        "dimensions": [
          {"name":"accuracy", "description":"No invented facts; marks uncertainty", "weight": 0.35},
          {"name":"structure", "description":"Follows required formatting", "weight": 0.25},
          {"name":"usefulness", "description":"Actionable and executive-ready", "weight": 0.25},
          {"name":"consistency", "description":"Stable across runs", "weight": 0.15}
        ],
        "scale": {"min": 1, "max": 5}
      }
    """
    dims = rubric.get("dimensions", [])
    scale = rubric.get("scale", {"min": 1, "max": 5})
    lines = [
        "You are a strict evaluation judge. Score the model output against the rubric.",
        f"Use integer scores in the range {scale['min']}..{scale['max']}.",
        "Return ONLY valid JSON with keys: scores (object), overall (number), notes (string).",
        "overall must be the weighted average of dimension scores as a float.",
        "Be terse and specific in notes: name failure modes.",
        "",
        "Rubric dimensions:"
    ]
    for d in dims:
        lines.append(f"- {d['name']}: {d.get('description', '').strip()} (weight {d.get('weight', 1.0)})")
    return "\n".join(lines)


def normalize_score(value: float, min_v: float, max_v: float) -> float:
    if max_v <= min_v:
        return 0.0
    return max(0.0, min(1.0, (value - min_v) / (max_v - min_v)))


# ----------------------------
# Anthropic API Client
# ----------------------------

_client: Optional[anthropic.Anthropic] = None


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            print("Error: ANTHROPIC_API_KEY environment variable not set")
            print("Set it in your environment or create a .env file")
            sys.exit(1)
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


# ----------------------------
# Model runner
# ----------------------------

def run_model(prompt: str, user_input: str, meta: Dict[str, Any]) -> str:
    """
    Runs the prompt + user_input through Claude and returns the response.

    Args:
        prompt: The system prompt / base prompt
        user_input: The user's input for this test case
        meta: Additional metadata (can be used to customize behavior)

    Returns:
        The model's response text
    """
    client = get_client()
    model = meta.get("model", DEFAULT_MODEL)
    max_tokens = meta.get("max_tokens", MAX_TOKENS)

    # Build the message
    messages = [{"role": "user", "content": user_input}]

    try:
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=prompt,
            messages=messages,
        )

        # Extract text from response
        text_parts = []
        for block in response.content:
            if hasattr(block, "text"):
                text_parts.append(block.text)

        return "\n".join(text_parts)

    except anthropic.APIError as e:
        return f"[API ERROR: {e}]"


def run_judge(judge_prompt: str, judge_input: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Runs an LLM-based judge to score the output.

    Args:
        judge_prompt: The judging instructions
        judge_input: Dict with case_id, input, output, meta, rubric

    Returns:
        Dict like {"scores": {...}, "overall": 4.35, "notes": "..."}
        or None on failure
    """
    client = get_client()

    # Format the input for the judge
    user_message = f"""Evaluate this model output:

**Input given to model:**
{judge_input['input']}

**Model output:**
{judge_input['output']}

Return your evaluation as JSON only."""

    try:
        response = client.messages.create(
            model=JUDGE_MODEL,
            max_tokens=1024,
            system=judge_prompt,
            messages=[{"role": "user", "content": user_message}],
        )

        # Extract text
        text = ""
        for block in response.content:
            if hasattr(block, "text"):
                text += block.text

        # Parse JSON from response (handle markdown code blocks)
        text = text.strip()
        if text.startswith("```"):
            # Remove markdown code block
            lines = text.split("\n")
            text = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])

        result = json.loads(text)
        return result

    except (json.JSONDecodeError, anthropic.APIError) as e:
        print(f"  [Judge error: {e}]")
        return None


# ----------------------------
# Harness logic
# ----------------------------

def evaluate_case(
    base_prompt: str,
    case: Dict[str, Any],
    runs: int,
    use_judge: bool,
    verbose: bool = False,
) -> Dict[str, Any]:
    case_id = case.get("id", "unknown")
    user_input = case.get("input", "")
    meta = case.get("meta", {}) or {}
    checks_spec = case.get("checks", {}) or {}
    rubric = case.get("rubric", None)

    run_results: List[Dict[str, Any]] = []

    judge_prompt = build_judge_prompt(rubric) if (use_judge and rubric) else None

    for r in range(runs):
        if verbose:
            print(f"  Run {r + 1}/{runs}...", end=" ", flush=True)

        output = run_model(base_prompt, user_input, meta)

        checks = run_deterministic_checks(output, checks_spec)
        check_score_01, all_passed = aggregate_check_score(checks)

        judge_result = None
        judge_score_01 = None

        if judge_prompt:
            judge_input = {
                "case_id": case_id,
                "input": user_input,
                "output": output,
                "meta": meta,
                "rubric": rubric
            }
            judge_result = run_judge(judge_prompt, judge_input)

            if judge_result is not None:
                scale = (rubric or {}).get("scale", {"min": 1, "max": 5})
                overall_raw = float(judge_result.get("overall", float("nan")))
                judge_score_01 = normalize_score(overall_raw, float(scale["min"]), float(scale["max"]))

        # Combined score: average of check_score and judge_score if judge is present
        if judge_score_01 is None:
            combined = check_score_01
        else:
            combined = (check_score_01 + judge_score_01) / 2.0

        if verbose:
            status = "PASS" if all_passed else "FAIL"
            print(f"{status} (score={combined:.3f})")

        run_results.append({
            "run_index": r,
            "output": output,
            "deterministic_checks": [c.__dict__ for c in checks],
            "checks_score_0_1": check_score_01,
            "checks_all_passed": all_passed,
            "judge": judge_result,
            "judge_score_0_1": judge_score_01,
            "combined_score_0_1": combined
        })

    combined_scores = [rr["combined_score_0_1"] for rr in run_results]
    mean = statistics.mean(combined_scores) if combined_scores else float("nan")
    stdev = statistics.pstdev(combined_scores) if len(combined_scores) > 1 else 0.0

    return {
        "id": case_id,
        "meta": meta,
        "input": user_input,
        "runs": run_results,
        "summary": {
            "mean_combined_score_0_1": mean,
            "stdev_combined_score_0_1": stdev,
            "min_combined_score_0_1": min(combined_scores) if combined_scores else float("nan"),
            "max_combined_score_0_1": max(combined_scores) if combined_scores else float("nan"),
        }
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Prompt evaluation harness")
    ap.add_argument("--cases", required=True, help="Path to eval_cases.json")
    ap.add_argument("--out", required=True, help="Path to write scores.json")
    ap.add_argument("--runs", type=int, default=3, help="Number of runs per case (default: 3)")
    ap.add_argument("--use-judge", action="store_true", help="Enable LLM judge scoring")
    ap.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    args = ap.parse_args()

    print(f"Loading cases from: {args.cases}")
    payload = load_json(args.cases)

    base_prompt = payload.get("prompt", "")
    cases = payload.get("cases", []) or []

    print(f"Evaluating {len(cases)} case(s) with {args.runs} run(s) each...")
    print(f"Model: {DEFAULT_MODEL}")
    if args.use_judge:
        print(f"Judge: {JUDGE_MODEL}")
    print()

    results = []
    for i, case in enumerate(cases):
        case_id = case.get("id", f"case_{i}")
        print(f"[{i + 1}/{len(cases)}] {case_id}")
        results.append(evaluate_case(
            base_prompt=base_prompt,
            case=case,
            runs=args.runs,
            use_judge=args.use_judge,
            verbose=args.verbose,
        ))

    overall_mean = statistics.mean([r["summary"]["mean_combined_score_0_1"] for r in results]) if results else float("nan")

    out_obj = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "model": DEFAULT_MODEL,
        "runs_per_case": args.runs,
        "use_judge": bool(args.use_judge),
        "overall": {
            "mean_case_score_0_1": overall_mean,
            "num_cases": len(results),
        },
        "results": results
    }

    save_json(args.out, out_obj)

    # Console summary
    print()
    print("=" * 50)
    print(f"Results written to: {args.out}")
    print(f"Cases: {len(results)} | Runs/case: {args.runs} | Overall mean: {overall_mean:.3f}")
    print()
    print("Per-case scores (sorted by mean):")
    for r in sorted(results, key=lambda x: x["summary"]["mean_combined_score_0_1"]):
        s = r["summary"]
        print(f"  {r['id']}: mean={s['mean_combined_score_0_1']:.3f} stdev={s['stdev_combined_score_0_1']:.3f}")


if __name__ == "__main__":
    main()
