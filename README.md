# SignalSupply Eval Harness

A prompt evaluation harness for testing and scoring LLM outputs.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set up your API key
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY

# Run a simple test
python eval/eval_harness.py \
  --cases eval/examples/simple_test.json \
  --out scores.json \
  --runs 1 \
  --verbose
```

## How It Works

1. **Load test cases** from a JSON file
2. **Run each case** through Claude (configurable model)
3. **Score outputs** using:
   - Deterministic checks (required strings, max length, regex, JSON validity)
   - Optional LLM judge (qualitative scoring with rubrics)
4. **Output results** as JSON + console summary

## Eval Cases Format

```json
{
  "prompt": "System prompt for the model",
  "cases": [
    {
      "id": "unique_case_id",
      "input": "User input to test",
      "meta": {
        "category": "optional metadata"
      },
      "checks": {
        "max_chars": 500,
        "required_substrings": ["must", "contain", "these"],
        "forbidden_substrings": ["not", "these"],
        "regex_must_match": ["^# "],
        "regex_must_not_match": ["\\bASAP\\b"],
        "must_be_json": false
      },
      "rubric": {
        "dimensions": [
          {"name": "accuracy", "description": "...", "weight": 0.5},
          {"name": "clarity", "description": "...", "weight": 0.5}
        ],
        "scale": {"min": 1, "max": 5}
      }
    }
  ]
}
```

## CLI Usage

```bash
python eval/eval_harness.py --cases <path> --out <path> [options]

Required:
  --cases PATH    Path to eval cases JSON file
  --out PATH      Path to write results JSON

Options:
  --runs N        Number of runs per case (default: 3)
  --use-judge     Enable LLM judge scoring (requires rubric in cases)
  --verbose, -v   Show detailed progress
```

## Examples

### Run summarization eval (3 runs, no judge)
```bash
python eval/eval_harness.py \
  --cases eval/examples/summarization_cases.json \
  --out scores_summarization.json \
  --runs 3 \
  --verbose
```

### Run with LLM judge
```bash
python eval/eval_harness.py \
  --cases eval/examples/summarization_cases.json \
  --out scores_with_judge.json \
  --runs 2 \
  --use-judge \
  --verbose
```

### Run JSON extraction eval
```bash
python eval/eval_harness.py \
  --cases eval/examples/json_output_cases.json \
  --out scores_json.json \
  --runs 3
```

## Deterministic Checks

| Check | Description |
|-------|-------------|
| `max_chars` | Output must be ≤ N characters |
| `required_substrings` | Output must contain all listed strings |
| `forbidden_substrings` | Output must not contain any listed strings |
| `regex_must_match` | Output must match all regex patterns |
| `regex_must_not_match` | Output must not match any regex patterns |
| `must_be_json` | Output must be valid JSON |

## Scoring

- **Deterministic score**: Average of all check scores (0-1)
- **Judge score**: Weighted average of rubric dimensions, normalized to 0-1
- **Combined score**: Average of deterministic and judge scores (if judge enabled)

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `ANTHROPIC_API_KEY` | Your Anthropic API key | Required |
| `EVAL_MODEL` | Model for evaluation | claude-sonnet-4-20250514 |
| `JUDGE_MODEL` | Model for LLM judge | claude-sonnet-4-20250514 |

## Output Format

```json
{
  "generated_at": "2024-01-15T10:30:00Z",
  "model": "claude-sonnet-4-20250514",
  "runs_per_case": 3,
  "use_judge": false,
  "overall": {
    "mean_case_score_0_1": 0.85,
    "num_cases": 5
  },
  "results": [
    {
      "id": "case_id",
      "summary": {
        "mean_combined_score_0_1": 0.9,
        "stdev_combined_score_0_1": 0.05
      },
      "runs": [...]
    }
  ]
}
```

## Project Structure

```
SignalSupply/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
└── eval/
    ├── eval_harness.py      # Main harness script
    └── examples/
        ├── simple_test.json         # Quick sanity check
        ├── summarization_cases.json # Business summary evals
        └── json_output_cases.json   # JSON extraction evals
```
