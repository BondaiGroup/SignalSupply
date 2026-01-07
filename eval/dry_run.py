#!/usr/bin/env python3
"""
dry_run.py - Test the harness without making API calls.

This script validates your eval cases JSON and shows what would be tested,
without actually calling the Claude API. Useful for:
- Validating JSON structure
- Reviewing test case coverage
- Testing the harness locally without API costs

Usage:
  python eval/dry_run.py eval/examples/simple_test.json
"""

import argparse
import json
import sys
from typing import Any, Dict, List


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_case(case: Dict[str, Any], index: int) -> List[str]:
    """Validate a single test case, return list of warnings/errors."""
    issues = []
    case_id = case.get("id", f"case_{index}")

    if "id" not in case:
        issues.append(f"[{case_id}] Missing 'id' field")

    if "input" not in case:
        issues.append(f"[{case_id}] Missing 'input' field")
    elif not case["input"].strip():
        issues.append(f"[{case_id}] Empty 'input' field")

    checks = case.get("checks", {})
    if checks:
        if "max_chars" in checks:
            try:
                int(checks["max_chars"])
            except (ValueError, TypeError):
                issues.append(f"[{case_id}] 'max_chars' must be an integer")

        for field in ["required_substrings", "forbidden_substrings"]:
            if field in checks and not isinstance(checks[field], list):
                issues.append(f"[{case_id}] '{field}' must be a list")

        for field in ["regex_must_match", "regex_must_not_match"]:
            if field in checks:
                if not isinstance(checks[field], list):
                    issues.append(f"[{case_id}] '{field}' must be a list")
                else:
                    import re
                    for pattern in checks[field]:
                        try:
                            re.compile(pattern)
                        except re.error as e:
                            issues.append(f"[{case_id}] Invalid regex '{pattern}': {e}")

    rubric = case.get("rubric")
    if rubric:
        dims = rubric.get("dimensions", [])
        if not dims:
            issues.append(f"[{case_id}] Rubric has no dimensions")
        else:
            total_weight = sum(d.get("weight", 0) for d in dims)
            if abs(total_weight - 1.0) > 0.01:
                issues.append(f"[{case_id}] Rubric weights sum to {total_weight:.2f}, should be ~1.0")

    return issues


def main():
    parser = argparse.ArgumentParser(description="Dry run - validate eval cases without API calls")
    parser.add_argument("cases", help="Path to eval_cases.json")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show full case details")
    args = parser.parse_args()

    print(f"Loading: {args.cases}")
    print()

    try:
        payload = load_json(args.cases)
    except json.JSONDecodeError as e:
        print(f"ERROR: Invalid JSON - {e}")
        sys.exit(1)
    except FileNotFoundError:
        print(f"ERROR: File not found - {args.cases}")
        sys.exit(1)

    # Validate structure
    if "prompt" not in payload:
        print("WARNING: No 'prompt' field in payload")

    cases = payload.get("cases", [])
    if not cases:
        print("ERROR: No 'cases' array found")
        sys.exit(1)

    print(f"System prompt: {payload.get('prompt', '(none)')[:80]}...")
    print(f"Total cases: {len(cases)}")
    print()

    all_issues = []
    for i, case in enumerate(cases):
        issues = validate_case(case, i)
        all_issues.extend(issues)

        case_id = case.get("id", f"case_{i}")
        checks = case.get("checks", {})
        rubric = case.get("rubric")

        print(f"[{i+1}] {case_id}")
        print(f"    Input: {case.get('input', '')[:60]}...")

        if checks:
            check_types = []
            if "max_chars" in checks:
                check_types.append(f"max_chars={checks['max_chars']}")
            if "required_substrings" in checks:
                check_types.append(f"required={len(checks['required_substrings'])}")
            if "forbidden_substrings" in checks:
                check_types.append(f"forbidden={len(checks['forbidden_substrings'])}")
            if checks.get("must_be_json"):
                check_types.append("json_valid")
            if checks.get("regex_must_match"):
                check_types.append(f"regex_match={len(checks['regex_must_match'])}")
            if checks.get("regex_must_not_match"):
                check_types.append(f"regex_not={len(checks['regex_must_not_match'])}")
            print(f"    Checks: {', '.join(check_types)}")
        else:
            print("    Checks: (none)")

        if rubric:
            dims = rubric.get("dimensions", [])
            dim_names = [d["name"] for d in dims]
            print(f"    Rubric: {', '.join(dim_names)}")
        else:
            print("    Rubric: (none - judge disabled for this case)")

        if args.verbose:
            print(f"    Meta: {json.dumps(case.get('meta', {}))}")

        print()

    # Summary
    print("=" * 50)
    if all_issues:
        print(f"VALIDATION ISSUES ({len(all_issues)}):")
        for issue in all_issues:
            print(f"  - {issue}")
        sys.exit(1)
    else:
        print("VALIDATION: OK")
        print()
        print("To run this eval:")
        print(f"  python eval/eval_harness.py --cases {args.cases} --out scores.json --runs 3 -v")


if __name__ == "__main__":
    main()
