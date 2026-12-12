[![CI](https://github.com/RYangData/gemma3-finqa-sft-vs-grpo/actions/workflows/ci.yml/badge.svg)](https://github.com/RYangData/gemma3-finqa-sft-vs-grpo/actions/workflows/ci.yml)

# Gemma 3 4B on financial QA: SFT vs GRPO

A personal project comparing ways of fine-tuning a small open model (Gemma 3 4B, LoRA on a 4-bit base via [Unsloth](https://github.com/unslothai/unsloth)) to answer numerical questions over financial reports from the public ConvFinQA dataset. Three supervised fine-tuning (SFT) runs are compared with one reinforcement-learning run using GRPO (Group Relative Policy Optimization). The question was how much a 4B model gains from writing out its calculation steps, and what GRPO's rule-based rewards do to the answers. Every number below is re-scored from the predictions committed in `data/evaluation_outputs/`, on CPU, in CI.

## Results

First 100 questions of the processed ConvFinQA dev split, same 100 for every run, one training run each.

<!-- results:start -->
| Run | LoRA rank | n | Exact match | Numeric-only match | Total correct | Matcher | Avg. generation time |
|---|---|---|---|---|---|---|---|
| 1. SFT, answer only | r=4 | 100 | 16 | 7 | **23%** | strict | 1.2 s |
| 2. SFT, program steps | r=4 | 100 | 40 | 13 | **53%** | strict | 9.9 s |
| 3. SFT, program steps | r=16 | 100 | 39 | 17 | **56%** | strict | 11.2 s |
| 4. GRPO, natural-language reasoning | r=16 | 100 | 10 | 36 | **46%** | lenient | not recorded |
| 4. GRPO, same answers, strict matcher | r=16 | 100 | 10 | 25 | **35%** | strict | not recorded |

GRPO output format: 1 of 100 outputs contain all four required tags; 22 contain both `<SOLUTION>` and `</SOLUTION>`; 98 pass the eval script's lenient format check.
<!-- results:end -->

- **Writing out the calculation helps most.** Training the model to emit program steps (`subtract(a, b) = c`, then `Final Answer:`) more than doubled accuracy over predicting the answer directly (53-56% against 23%), at about 8x the generation time.
- **LoRA rank 16 vs 4 made no clear difference.** 56% against 53% on 100 questions is within noise.
- **GRPO did not beat SFT, and its headline number flatters it.** Its own eval script finds an answer with fallbacks (down to "the last number in the final 30% of the text") and accepts numbers within 7% (10% for percentages). Scored with the same strict matcher as runs 2 and 3, the same answers give 35%, not 46%. Only 1 output in 100 contained all four required tags, so the format was not learned either (the generation settings for this eval are not in the repo, so some outputs may be truncated).

Quickstart (Python 3.11+, no GPU, about one second):

```bash
git clone https://github.com/RYangData/gemma3-finqa-sft-vs-grpo.git
cd gemma3-finqa-sft-vs-grpo
python3 scripts/check_results.py                              # prints the table above; stdlib only
python3 "eval_notebooks/Gemma3_(4B)_eval_program_grpo_eval.py" # the original GRPO re-score; rewrites evaluation_results_grpo.json byte-for-byte
```

## Architecture

```mermaid
flowchart TD
    DL["scripts/download_data.sh"]:::code --> RAW[("data/raw/<br/>ConvFinQA train.json, dev.json")]:::store
    RAW --> PRE["data/0_pre_processing.ipynb<br/>flatten text, table, question;<br/>one row per turn"]:::code
    PRE --> FA[("finqa_final_answer_*.jsonl")]:::store
    PRE --> PA[("finqa_program_answer_*.jsonl")]:::store
    PA --> CONV["data/convert_finqa_to_reasoning.py"]:::code
    CONV --> RS[("finqa_reasoning_*.jsonl")]:::store
    subgraph GPU["GPU notebooks, Colab A100 (not re-run here)"]
        BASE["Gemma 3 4B instruct, 4-bit"]:::agent
        T1["train_answer_only.ipynb<br/>SFTTrainer, run 1"]:::code
        T2["train_program_full_FT.ipynb<br/>SFTTrainer, runs 2-3"]:::code
        T4["finqa_gemma3_grpo.ipynb<br/>GRPOTrainer, run 4"]:::code
        LORA[("LoRA adapters<br/>not committed")]:::store
        GEN["generate on first 100 dev questions<br/>SFT eval notebooks; GRPO generation code not in repo"]:::agent
    end
    FA --> T1
    PA --> T2
    RS --> T4
    BASE --> T1 & T2 & T4
    T1 & T2 & T4 --> LORA
    LORA --> GEN
    GEN --> PRED[("data/evaluation_outputs/<br/>per-example predictions + summaries")]:::store
    subgraph CPU["CPU checks, run in CI"]
        GRE["eval_program_grpo_eval.py<br/>rewrites GRPO results file"]:::code
        CHK["scripts/check_results.py<br/>re-extract, re-score, compare"]:::code
    end
    PRED --> GRE --> PRED
    PRED --> CHK --> TAB[("README results table")]:::store
    classDef code fill:#e6f4f1,stroke:#0f766e,color:#15171c;
    classDef agent fill:#fdf1e3,stroke:#b45309,color:#15171c;
    classDef store fill:#eef1f5,stroke:#475569,color:#15171c;
    classDef human fill:#e8eefc,stroke:#1d4ed8,color:#15171c;
```

Data preparation and the final checks are plain CPU code; only training and generation need a GPU, and those notebooks are not re-run here. The fine-tuned adapters are not committed, so the saved predictions in `data/evaluation_outputs/` are the hand-off point: everything below them runs in CI. The GRPO predictions were generated by code that is not in the repo.

## Workflow: training routes and scoring

```mermaid
flowchart TD
    R{"Training target?"}
    R -- "bare answer" --> S1["SFT run 1, LoRA r=4<br/>loss on response tokens, 1 epoch"]:::code
    R -- "program steps" --> S2["SFT runs 2-3, LoRA r=4 / r=16<br/>think steps + Final Answer"]:::code
    R -- "reasoning tags" --> G["GRPO run 4, LoRA r=16<br/>200 steps, 4 completions per prompt"]:::code
    G --> RW["5 rewards summed per completion:<br/>exact format +3, each tag +/-0.5,<br/>answer up to +3, number +1.5,<br/>calculation steps up to +1.5"]:::code
    S1 & S2 & RW --> GEN["Generate on first 100 dev questions"]:::agent
    GEN --> X{"Which run?"}
    X -- "run 1" --> E1["answer = whole output"]:::code
    X -- "runs 2-3" --> E2["extract_final_answer:<br/>text after 'Final Answer:'"]:::code
    X -- "run 4" --> E4["extract_solution:<br/>SOLUTION tags, then 7 fallbacks"]:::code
    E1 & E2 & E4 --> NONE{"answer found?"}
    NONE -- no --> WR["not correct"]:::code
    NONE -- yes --> EX{"equals gold,<br/>case-insensitive?"}
    EX -- yes --> EM["exact match"]:::code
    EX -- no --> M{"Matcher?"}
    M -- "strict: runs 1-3,<br/>run 4 re-score" --> ST{"% within 0.2 points,<br/>else under 1% relative?"}
    M -- "lenient: run 4" --> LE{"at or below 1: within 0.07;<br/>%: 1 point or 10%;<br/>else within 7%?"}
    ST -- yes --> NM["numeric-only match"]:::code
    LE -- yes --> NM
    ST -- no --> WR
    LE -- no --> WR
    classDef code fill:#e6f4f1,stroke:#0f766e,color:#15171c;
    classDef agent fill:#fdf1e3,stroke:#b45309,color:#15171c;
    classDef store fill:#eef1f5,stroke:#475569,color:#15171c;
    classDef human fill:#e8eefc,stroke:#1d4ed8,color:#15171c;
```

The three training routes differ only in the target text and the trainer; all start from the same 4-bit Gemma 3 4B instruct model. Scoring is exact match first, then a numeric matcher, and the GRPO run's own matcher (right branch) is much looser than the one used for the SFT runs, which is why the table shows GRPO under both. A GRPO answer can come from any of seven fallbacks in `extract_solution`, down to the last number in the final 30% of the text.

## How it works

1. **Data.** `data/0_pre_processing.ipynb` flattens each ConvFinQA example into one prompt: `pre_text`, the table as `|`-separated rows, `post_text`, and the question. Each turn of a multi-turn conversation becomes its own row (3,965 train, 542 dev). It writes two targets: the answer alone, or the gold program as numbered steps inside `<think>...</think>` followed by `Final Answer: ...`.
2. **Reasoning data for GRPO.** `data/convert_finqa_to_reasoning.py` turns each gold program into templated natural-language working inside `<start_working_out>...<end_working_out>`, with the answer inside `<SOLUTION>...</SOLUTION>`.
3. **SFT (runs 1-3).** `training_notebooks/Gemma3_(4B)_train_answer_only.ipynb` and `Gemma3_(4B)_train_program_full_FT.ipynb` (plus a `.py` export): TRL `SFTTrainer`, loss on response tokens only, 1 epoch, learning rate 2e-4, batch 2 x 4 accumulation steps. LoRA r=4/alpha=4 for runs 1-2 (0.19% of parameters trainable), r=16/alpha=32 for run 3 (0.75%). The committed program-step notebook and its export are set to r=16 (run 3); run 2 used the same notebook at r=4, a setting not saved as its own file.
4. **GRPO (run 4).** `training_notebooks/finqa_gemma3_grpo.ipynb`: TRL `GRPOTrainer` on the base instruct model, LoRA r=16, 200 steps, 4 sampled completions per prompt, learning rate 5e-6. No reward model and no preference pairs; completions are compared with each other under five rule-based rewards: exact tag format (+3), approximate format (+/-0.5 per tag), answer check (+3 exact, +1.5 after whitespace, +0.5/+0.25 within 10%/20%, otherwise a penalty), numeric equality (+1.5), and a bonus of up to +1.5 for written calculation steps.

## Key decisions

- **Program steps as the SFT target, not the bare answer.** ConvFinQA ships the gold calculation program, so the model can be taught to show its arithmetic. The answer-only run is kept as the baseline that shows what this buys.
- **Rule-based GRPO rewards instead of a learned reward model.** The answer can be checked mechanically, so a reward model would add cost and another source of error. The weakness shows in the results: format rewards (up to +5 combined) outweighed the exact-answer reward (+3).
- **Score from saved predictions.** Generation needs a GPU; scoring should not. Every run's per-example predictions are committed, and `scripts/check_results.py` re-applies each eval's own matcher to them, so the table can be checked without retraining.

## Evaluation method

- **Exact match:** the extracted answer equals the gold answer, case-insensitive.
- **Numeric-only match, strict matcher** (runs 1-3, and the last row): percentages within 0.2 points, other numbers within 1% relative. Run 1 parses the whole answer as a number; runs 2-3 compare the last number in each answer. This is the code in the two SFT eval notebooks, copied into `scripts/check_results.py`.
- **Numeric-only match, lenient matcher** (run 4 only): the GRPO eval script's `is_numeric_match`, which allows 7% relative difference (for percentages: 1 point at or below 10%, else 10% relative; 0.07 absolute when both values are at or below 1).
- **Total correct** is exact plus numeric-only, out of 100.
- `scripts/check_results.py` re-extracts answers from the raw output where it was saved (runs 2-4), re-scores them, fails if the counts differ from the saved per-example verdicts or summary files, and with `--check-readme` fails if this README's table differs from its output.

## Limits and next steps

- One training run per configuration and 100 test questions, so a few points between runs is noise.
- Only the final answer is scored; the reasoning steps are not.
- GRPO started from the base model, not the best SFT checkpoint, and its format rewards outweighed correctness. The obvious next run starts from the run 3 adapter and weights the answer reward higher.
- The code that generated the GRPO predictions is not in the repo (the GRPO eval notebook was empty and has been removed), and its generation length is unknown, so truncation may explain some missing closing tags.
- The trained adapters are not included; reproducing generation means retraining.
- Notebook output was trimmed (install logs, environment paths). Training logs and eval summary prints are kept.

## Status

- **Re-run here:** `scripts/check_results.py --check-readme`, the GRPO re-score script, nbformat validation of all six notebooks, and compile checks of the standalone scripts (all in CI).
- **Not re-run here:** dataset download, preprocessing, training and generation. These need the dataset and a GPU (the notebooks were written for Colab on one A100 with Google Drive mounted at `/content/drive/MyDrive/2025_ConvFinQA_SFT_Agentic/`; change `base_dir` to match your setup).

To rebuild from scratch:

```bash
./scripts/download_data.sh                                    # ConvFinQA train.json and dev.json into data/raw/
jupyter nbconvert --to notebook --execute data/0_pre_processing.ipynb
python3 data/convert_finqa_to_reasoning.py                    # GRPO reasoning-format files
# then open training_notebooks/ and eval_notebooks/ on a GPU
```

## Repo layout

```
data/
  0_pre_processing.ipynb          builds the answer-only and program-step datasets
  convert_finqa_to_reasoning.py   program steps -> natural-language reasoning (GRPO data)
  evaluation_outputs/             saved predictions and scores for the four runs
training_notebooks/               SFT (answer only, program steps) and GRPO training
eval_notebooks/                   SFT generation + scoring notebooks, GRPO re-score script
scripts/
  check_results.py                CPU re-score of every run; prints the results table
  validate_notebooks.py           nbformat check used in CI
  download_data.sh                fetches ConvFinQA into data/raw/
```

## Credits

- **Dataset:** ConvFinQA, Chen et al., "ConvFinQA: Exploring the Chain of Numerical Reasoning in Conversational Finance Question Answering", EMNLP 2022, https://github.com/czyssrs/ConvFinQA. It builds on FinQA (Chen et al., EMNLP 2021). The dataset is not redistributed here, apart from the question and answer text inside the saved prediction files.
- **Training code:** adapted from Unsloth's Gemma 3 SFT and GRPO example notebooks.
- **Base model:** Google's Gemma 3, used under the Gemma terms of use.

Code in this repo is MIT-licensed (see `LICENSE`).
