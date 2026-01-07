#!/usr/bin/env python3
"""
run_example.py - Demonstrates the eval harness with a simple example.

This script:
1. Creates a minimal test case in memory
2. Runs it through the harness
3. Displays results

Usage:
  python eval/run_example.py

Requirements:
  - ANTHROPIC_API_KEY set in environment or .env file
"""

import json
import sys
import os

# Add parent dir to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_harness import (
    run_model,
    run_deterministic_checks,
    aggregate_check_score,
    build_judge_prompt,
    run_judge,
    normalize_score,
)


def main():
    print("=" * 60)
    print("Eval Harness - Working Example")
    print("=" * 60)
    print()

    # Example 1: Simple deterministic check
    print("Example 1: Deterministic Checks Only")
    print("-" * 40)

    prompt = "You are a helpful assistant. Answer questions accurately and concisely."
    user_input = "What is the capital of Japan?"

    print(f"Prompt: {prompt}")
    print(f"Input: {user_input}")
    print()

    print("Running model...")
    output = run_model(prompt, user_input, {})
    print(f"Output: {output[:200]}..." if len(output) > 200 else f"Output: {output}")
    print()

    # Define checks
    checks_spec = {
        "required_substrings": ["Tokyo"],
        "forbidden_substrings": ["I don't know", "I'm not sure"],
        "max_chars": 300,
    }

    print(f"Checks: {json.dumps(checks_spec, indent=2)}")
    print()

    # Run checks
    results = run_deterministic_checks(output, checks_spec)
    score, all_passed = aggregate_check_score(results)

    print("Results:")
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"  [{status}] {r.name}: {r.notes} (score={r.score:.2f})")

    print()
    print(f"Overall: {'PASS' if all_passed else 'FAIL'} (score={score:.3f})")
    print()

    # Example 2: With LLM Judge
    print("=" * 60)
    print("Example 2: With LLM Judge")
    print("-" * 40)

    prompt2 = "You are a technical writer. Explain concepts clearly for a general audience."
    user_input2 = "Explain what an API is in 2-3 sentences."

    print(f"Prompt: {prompt2}")
    print(f"Input: {user_input2}")
    print()

    print("Running model...")
    output2 = run_model(prompt2, user_input2, {})
    print(f"Output: {output2}")
    print()

    # Define rubric for judge
    rubric = {
        "dimensions": [
            {"name": "clarity", "description": "Easy to understand by non-technical readers", "weight": 0.4},
            {"name": "accuracy", "description": "Technically correct explanation", "weight": 0.4},
            {"name": "conciseness", "description": "Appropriate length, no fluff", "weight": 0.2},
        ],
        "scale": {"min": 1, "max": 5}
    }

    print("Rubric dimensions:")
    for d in rubric["dimensions"]:
        print(f"  - {d['name']} (weight={d['weight']}): {d['description']}")
    print()

    print("Running LLM judge...")
    judge_prompt = build_judge_prompt(rubric)
    judge_input = {
        "case_id": "api_explanation",
        "input": user_input2,
        "output": output2,
        "meta": {},
        "rubric": rubric,
    }

    judge_result = run_judge(judge_prompt, judge_input)

    if judge_result:
        print("Judge scores:")
        for dim, score_val in judge_result.get("scores", {}).items():
            print(f"  - {dim}: {score_val}/5")
        print(f"  Overall (raw): {judge_result.get('overall', 'N/A')}")

        # Normalize to 0-1
        normalized = normalize_score(
            float(judge_result.get("overall", 0)),
            float(rubric["scale"]["min"]),
            float(rubric["scale"]["max"])
        )
        print(f"  Overall (0-1): {normalized:.3f}")
        print()
        print(f"Judge notes: {judge_result.get('notes', 'N/A')}")
    else:
        print("Judge returned no result (check API key and connection)")

    print()
    print("=" * 60)
    print("Done! To run full evals, use:")
    print("  python eval/eval_harness.py --cases eval/examples/simple_test.json --out scores.json --runs 1 -v")
    print("=" * 60)


if __name__ == "__main__":
    main()
