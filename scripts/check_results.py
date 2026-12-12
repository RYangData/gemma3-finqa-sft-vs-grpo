#!/usr/bin/env python3
"""Re-score the saved predictions in data/evaluation_outputs/ and print the results table.

No GPU, no model, standard library only. For each run it:
  * re-extracts the answer from the raw model output where it was saved (runs 2-4),
  * re-applies that run's own matcher to the saved answers,
  * checks the per-example verdicts and the saved summary agree with the re-score,
  * prints the README results table.

  python3 scripts/check_results.py                   # print the table
  python3 scripts/check_results.py --check-readme    # also fail if README.md's table differs
"""

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "evaluation_outputs"
README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"
NUM = r"-?[\d,]*\.\d+%?|-?\d+%?"


# Matcher from eval_notebooks/Gemma3_(4B)_eval_answer_only.ipynb (run 1):
# the whole answer must parse as a number; % within 0.2 points, otherwise within 1% relative.
def match_answer_only(expected, generated):
    try:
        e = float(expected.strip("%")) if "%" in expected else float(expected)
        g = float(generated.strip("%")) if "%" in generated else float(generated)
    except ValueError:
        return False
    if ("%" in expected) != ("%" in generated):
        return False
    if "%" in expected:
        return abs(e - g) <= 0.2
    return abs(e - g) / max(abs(e), 0.0001) < 0.01


# Matcher from eval_notebooks/Gemma3_(4B)_eval_program_full.py (runs 2 and 3):
# compares the last number in each answer; both % within 0.2 points, otherwise within 1% relative.
def match_program(expected, generated):
    e, g = re.findall(NUM, expected), re.findall(NUM, generated)
    if not e or not g:
        return False
    ef = float(e[-1].replace("%", "").replace(",", ""))
    gf = float(g[-1].replace("%", "").replace(",", ""))
    if e[-1].endswith("%") and g[-1].endswith("%"):
        return abs(ef - gf) <= 0.2
    return abs(ef - gf) / max(abs(ef), 0.0001) < 0.01


# Answer extraction from eval_notebooks/Gemma3_(4B)_eval_program_full.py (runs 2 and 3).
def extract_final_answer(text):
    if "Final Answer:" in text:
        answer = text.split("Final Answer:")[1].strip()
    elif "final answer:" in text.lower():
        answer = text.split("final answer:", 1)[1].strip()
    else:
        answer = text.split(".")[-1].strip()
    answer = re.sub(r"\s+", " ", answer).strip()
    return re.sub(r"[,.;:]$", "", answer).strip()


def load_jsonl(name):
    with open(OUT / name) as f:
        return [json.loads(line) for line in f]


def score(pairs, matcher):
    exact = numeric = 0
    for expected, answer in pairs:
        if answer is None:
            continue
        if answer.lower() == expected.lower():
            exact += 1
        elif matcher(expected, answer):
            numeric += 1
    return exact, numeric


def load_grpo_script():
    path = ROOT / "eval_notebooks" / "Gemma3_(4B)_eval_program_grpo_eval.py"
    spec = importlib.util.spec_from_file_location("grpo_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-readme", action="store_true")
    args = ap.parse_args()
    problems = []

    def expect(label, got, want):
        if got != want:
            problems.append(f"{label}: re-scored {got}, saved {want}")

    rows = []
    sft_runs = [
        ("1. SFT, answer only", "r=4", "final_answer_predictions.jsonl",
         "final_answer_evaluation_results.json", match_answer_only),
        ("2. SFT, program steps", "r=4", "all_predictions.jsonl",
         "evaluation_results_program.json", match_program),
        ("3. SFT, program steps", "r=16", "all_predictions_program_full.jsonl",
         "evaluation_results_program_full.json", match_program),
    ]
    for name, rank, preds_file, results_file, matcher in sft_runs:
        preds = load_jsonl(preds_file)
        if "full_model_output" in preds[0]:  # runs 2 and 3 keep the raw output: re-extract the answer
            reextracted = sum(extract_final_answer(p["full_model_output"]) == p["model_answer"] for p in preds)
            expect(f"{name} re-extracted answers", reextracted, len(preds))
        exact, numeric = score([(p["expected_answer"], p["model_answer"]) for p in preds], matcher)
        saved = json.loads((OUT / results_file).read_text())["summary"]
        tally = [p["match_status"] for p in preds]
        expect(f"{name} exact vs summary", exact, saved["exact_match_count"])
        expect(f"{name} numeric vs summary", numeric, saved["numeric_match_count"])
        expect(f"{name} exact vs per-example", exact, tally.count("exact"))
        expect(f"{name} numeric vs per-example", numeric, tally.count("numeric"))
        rows.append((name, rank, len(preds), exact, numeric, f"{saved['avg_generation_time']:.1f} s", "strict"))

    # Run 4: the GRPO eval script's own extractor and matcher, applied to the raw model output.
    grpo = load_grpo_script()
    preds = load_jsonl("all_predictions_grpo.jsonl")
    answers = [grpo.extract_solution(p["full_model_output"]) for p in preds]
    answers = [a.strip() if a else a for a in answers]
    pairs = list(zip([p["expected_answer"] for p in preds], answers))
    exact, numeric = score(pairs, grpo.is_numeric_match)
    saved = json.loads((OUT / "evaluation_results_grpo.json").read_text())["summary"]
    expect("4. GRPO exact vs summary", exact, saved["exact_match_count"])
    expect("4. GRPO numeric vs summary", numeric, saved["numeric_match_count"])
    rows.append(("4. GRPO, natural-language reasoning", "r=16", len(preds), exact, numeric, "not recorded", "lenient"))
    # Same GRPO answers, scored with the strict matcher used for runs 2 and 3.
    exact_s, numeric_s = score(pairs, match_program)
    rows.append(("4. GRPO, same answers, strict matcher", "r=16", len(preds), exact_s, numeric_s, "not recorded", "strict"))

    tags = ["<start_working_out>", "<end_working_out>", "<SOLUTION>", "</SOLUTION>"]
    outputs = [p["full_model_output"] for p in preds]
    all_tags = sum(all(t in o for t in tags) for o in outputs)
    solution_pair = sum("<SOLUTION>" in o and "</SOLUTION>" in o for o in outputs)
    lenient_format = sum(bool(grpo.format_check(o)) for o in outputs)
    expect("4. GRPO lenient format count vs summary", lenient_format, saved["format_match_count"])

    lines = [
        START,
        "| Run | LoRA rank | n | Exact match | Numeric-only match | Total correct | Matcher | Avg. generation time |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, rank, n, exact, numeric, gen_time, matcher in rows:
        total = 100 * (exact + numeric) / n
        lines.append(f"| {name} | {rank} | {n} | {exact} | {numeric} | **{total:.0f}%** | {matcher} | {gen_time} |")
    lines += [
        "",
        f"GRPO output format: {all_tags} of {len(outputs)} outputs contain all four required tags; "
        f"{solution_pair} contain both `<SOLUTION>` and `</SOLUTION>`; "
        f"{lenient_format} pass the eval script's lenient format check.",
        END,
    ]
    table = "\n".join(lines)
    print(table)

    if args.check_readme:
        text = README.read_text()
        if START not in text or END not in text:
            problems.append("README.md has no results block")
        else:
            block = text[text.index(START):text.index(END) + len(END)]
            if block != table:
                problems.append("README.md results table differs from the re-score (paste the output above)")

    if problems:
        print("\nFAILED:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    print("\nOK: re-scored counts match the saved results" + (" and README.md" if args.check_readme else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
