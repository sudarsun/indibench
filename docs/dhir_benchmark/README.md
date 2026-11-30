# Dhīr 2B / 5B: independent Tamil benchmark (November 2026)

Results of evaluating Dhīr 2B and Dhīr 5B (ZenteiQ, IndiaAI Mission) in Tamil, with English as a baseline,
next to Agaram 2.5B (Instruct and Base), Sarvam-1, Gemma 3 1B / 4B and Gemma 4 E2B / E4B.
Produced with the lm-evaluation-harness rig in [`lm_eval_rig/`](../../lm_eval_rig/):
9 models × 19 tests, all runs completed, on one NVIDIA A40 in bfloat16.

| File | What it is |
|---|---|
| [`Dhir_Tamil_Benchmark_Report.pdf`](Dhir_Tamil_Benchmark_Report.pdf) | 5-page report: method, validation, all results, caveats |
| [`Dhir_benchmark_scores.csv`](Dhir_benchmark_scores.csv) | Every score: one row per test, one column per model |

## Main findings

- **Tamil understanding:** Dhīr 5B is in the top group (Belebele 65.9%, level with Gemma 3 4B), ahead of
  Sarvam-1 (55.8%) and Agaram (about 27%, near chance).
- **Translation:** Dhīr 2B is level with the best models tested; **Dhīr 5B is 1.8 to 3.6 chrF below Dhīr 2B on
  all six translation tests** (paired bootstrap: every gap is real), although it is better than 2B at English
  knowledge, maths and Tamil reading.
- **Instruction following:** Dhīr (IFEval about 71%) is far ahead of Agaram and Sarvam-1 (12 to 21%).
- **English and maths:** Gemma 3 4B leads; Dhīr 5B is second tier.

## How it was checked

The rig reproduces an earlier, independent Agaram reproduction notebook within 0.21 chrF on 12 translation
comparisons, and matches the published Agaram and Sarvam-1 numbers on Belebele, Tamil MMLU, INCLUDE and
MultiBLiMP within about two standard errors. Every model received identical prompts (checked per task).

## Caveats

- All models were prompted **without their chat template**. This suits base models but makes Gemma 4 collapse
  (7 to 10% of its translations degenerate into repetition), so the **Gemma 4 numbers here understate it**;
  indibench, which uses chat-style prompts, scores Gemma 4 much higher.
- Accuracy only: speed, safety, robustness and bias are not measured. Tamil HellaSwag was dropped (its dataset
  has blank answer options that make lm-eval fail for every model). Three Tamil knowledge tests are
  machine-translated from English.
