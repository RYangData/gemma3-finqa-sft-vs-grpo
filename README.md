# Gemma 3 4B on financial QA: SFT vs GRPO

A personal project comparing ways of fine-tuning a small open model (Gemma 3 4B) to answer numerical questions about financial reports. The data is the public ConvFinQA dataset: a question, the text around a table, and the table itself. I compared three supervised fine-tuning (SFT) setups with a reinforcement-learning run using GRPO (Group Relative Policy Optimization). The aim was to see how much a 4B model gains from writing out its calculation steps, and what GRPO's reward design does to the answers.

All training ran in Google Colab on one A100, using [Unsloth](https://github.com/unslothai/unsloth) with LoRA adapters on a 4-bit quantised base model (`unsloth/gemma-3-4b-it-unsloth-bnb-4bit`).

## Results

The test set is the first 100 examples of the processed dev split (542 questions built from the 421 ConvFinQA dev documents). Every model was scored on the same 100 examples.

| Run | LoRA rank (trainable params) | Exact match | Numeric-only match | Total correct | Avg. generation time |
|---|---|---|---|---|---|
| 1. SFT, answer only | r=4 (0.19%) | 16% | 7% | **23%** | 1.2 s |
| 2. SFT, program steps | r=4 | 40% | 13% | **53%** | 9.9 s |
| 3. SFT, program steps | r=16 (0.75%) | 39% | 17% | **56%** | 11.2 s |
| 4. GRPO, natural-language reasoning | r=16 | 10% | 36% | **46%** | not recorded |

GRPO outputs followed the required tag format in 98 of 100 cases.

How the numbers were measured:

- **Exact match** means the answer string equals the gold answer.
- **Numeric-only match** covers answers that are not an exact string match but are numerically equal after normalisation and rounding. An answer counts if any rounding of the prediction (for example 24.69 → 25, 24.7, 24.69) equals any rounding of the gold answer. `%` signs are ignored.
- **Total correct** is exact plus numeric-only.
- Rows 1–3 come from the saved results files in `data/evaluation_outputs/` (`final_answer_*`, `evaluation_results_program.json` and `evaluation_results_program_full.json`) and from the printed summaries in the eval notebooks.
- Row 4 can be re-scored without a GPU from the saved predictions:

  ```bash
  python3 "eval_notebooks/Gemma3_(4B)_eval_program_grpo_eval.py"
  ```

  This reproduces the GRPO row exactly from `data/evaluation_outputs/all_predictions_grpo.jsonl`.

These are small-sample numbers from one training run each, with no repeats. With n=100, a few points of difference between runs 2 and 3 is within noise.

### What the results say

- **Writing out the calculation helps most.** Training the model to emit program steps (`subtract(a, b) = c`, then the final answer) more than doubled accuracy over predicting the answer directly: 53–56% against 23%. It also makes generation about 8× slower.
- **A higher LoRA rank made only a small difference.** r=16 scored 56% against 53% for r=4, which is within the noise of a 100-question test.
- **GRPO learned the format faster than the arithmetic.** Its outputs almost always used the required tags, and many answers were numerically right but written differently, which is why its numeric-only count is high. Overall it scored below the program-step SFT models. The reward functions (listed below) give up to +5 for format and +3 for an exact answer, so format was the easiest reward to collect. A next run would weight correctness more heavily and start from the SFT checkpoint rather than the base model.

## How it works

1. **Data.** `data/0_pre_processing.ipynb` flattens each ConvFinQA example into a prompt containing `pre_text`, the table rendered as `|`-separated rows, `post_text` and the question. Each turn of a multi-turn example becomes its own row (3,965 train and 542 dev rows). It writes two target formats:
   - *Answer only:* just the final answer.
   - *Program steps:* the gold program as numbered steps inside `<think>…</think>`, followed by `Final Answer: …`.
2. **Reasoning data for GRPO.** `data/convert_finqa_to_reasoning.py` turns each program into templated natural-language working, for example "First, I need to find the difference between 206588 and 181001…". The working goes inside `<start_working_out>…<end_working_out>` and the answer inside `<SOLUTION>…</SOLUTION>`.
3. **SFT runs (1–3).** `training_notebooks/Gemma3_(4B)_train_answer_only.ipynb` and `Gemma3_(4B)_train_program_full_FT.ipynb` (with a `.py` copy):
   - Unsloth with TRL's `SFTTrainer`.
   - Loss on the response tokens only.
   - 1 epoch, learning rate 2e-4.
   - Batch size 2 × 4 gradient-accumulation steps.
   - LoRA r=4 / alpha=4 for runs 1–2; r=16 / alpha=32 for run 3. Only the r=16 version of the program-steps notebook is kept; run 2 used the same setup with r=4.
4. **GRPO run (4).** `training_notebooks/finqa_gemma3_grpo.ipynb`:
   - TRL's `GRPOTrainer` on the base instruct model with LoRA r=16.
   - 200 steps, 4 sampled completions per prompt, learning rate 5e-6.
   - There is no separate reward model and no preference pairs. GRPO compares the sampled completions with each other, using five rule-based reward functions:
     - exact tag format: +3
     - approximate tag format: ±0.5 per tag
     - answer check: +3 exact, +1.5 equal after whitespace, +0.5 / +0.25 within 10% / 20%, otherwise a penalty
     - numeric equality: +1.5
     - a small bonus for written calculation steps: up to +1.5
5. **Evaluation.** The `eval_notebooks/` notebooks generate answers for the first 100 dev examples and score them with the rounding-tolerant matcher described above.

## Run it

The training and eval notebooks expect a GPU and were written for Colab with Google Drive mounted. Their paths point at `/content/drive/MyDrive/2025_ConvFinQA_SFT_Agentic/`; change `base_dir` to match your setup.

```bash
# 1. Get the public dataset into data/raw/
./scripts/download_data.sh

# 2. Build the training files (run the notebook from the repo root)
jupyter nbconvert --to notebook --execute data/0_pre_processing.ipynb
python3 data/convert_finqa_to_reasoning.py   # reasoning-format files for GRPO

# 3. Train and evaluate: open the notebooks in training_notebooks/ and eval_notebooks/ in Colab

# Re-score the saved GRPO predictions (no GPU needed)
python3 "eval_notebooks/Gemma3_(4B)_eval_program_grpo_eval.py"
```

## Repo layout

```
data/
  0_pre_processing.ipynb          builds the answer-only and program-step datasets
  convert_finqa_to_reasoning.py   program steps -> natural-language reasoning (GRPO data)
  evaluation_outputs/             saved predictions and scores for the four runs
training_notebooks/               SFT (answer only, program steps) and GRPO training
eval_notebooks/                   generation + scoring notebooks, GRPO re-scoring script
scripts/download_data.sh          fetches ConvFinQA into data/raw/
```

## Limits

- Each configuration was trained once and tested on 100 dev examples, so the differences between close runs are not significant.
- Only final-answer accuracy is measured. The quality of the reasoning steps is not scored.
- GRPO started from the base model rather than the best SFT checkpoint, and its reward weights favour format over correctness.
- The trained adapters are not included. To reproduce the numbers you have to retrain.
- Training output was trimmed from the notebooks (install logs and environment paths). The training logs and the summary prints from the evals are kept.

## Credits

- **Dataset:** ConvFinQA, Chen et al., "ConvFinQA: Exploring the Chain of Numerical Reasoning in Conversational Finance Question Answering", EMNLP 2022. Available from https://github.com/czyssrs/ConvFinQA. It builds on FinQA (Chen et al., EMNLP 2021). The dataset is not redistributed here, apart from the question and answer text inside the saved prediction files.
- **Training code:** adapted from Unsloth's Gemma 3 SFT and GRPO example notebooks.
- **Base model:** Google's Gemma 3, used under the Gemma terms of use.

Code in this repo is MIT-licensed (see `LICENSE`).
