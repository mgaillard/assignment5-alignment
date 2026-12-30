#!/usr/bin/env bash
# GRPO sweep: 3 prompt strategies x 4 seeds. View results with `tensorboard --logdir runs/`.
# No `set -e`: a failed run does not prevent the remaining runs from starting.
set -u
cd "$(dirname "$0")"

uv run python scripts/grpo.py --prompt-strategy QUESTION_ONLY --seed 42 --run-name question_only_seed42
uv run python scripts/grpo.py --prompt-strategy QUESTION_ONLY --seed 43 --run-name question_only_seed43
uv run python scripts/grpo.py --prompt-strategy QUESTION_ONLY --seed 44 --run-name question_only_seed44
uv run python scripts/grpo.py --prompt-strategy QUESTION_ONLY --seed 45 --run-name question_only_seed45

uv run python scripts/grpo.py --prompt-strategy R1_ZERO --seed 42 --run-name r1_zero_seed42
uv run python scripts/grpo.py --prompt-strategy R1_ZERO --seed 43 --run-name r1_zero_seed43
uv run python scripts/grpo.py --prompt-strategy R1_ZERO --seed 44 --run-name r1_zero_seed44
uv run python scripts/grpo.py --prompt-strategy R1_ZERO --seed 45 --run-name r1_zero_seed45

uv run python scripts/grpo.py --prompt-strategy R1_ZERO_THREE_SHOT --seed 42 --run-name r1_zero_three_shot_seed42
uv run python scripts/grpo.py --prompt-strategy R1_ZERO_THREE_SHOT --seed 43 --run-name r1_zero_three_shot_seed43
uv run python scripts/grpo.py --prompt-strategy R1_ZERO_THREE_SHOT --seed 44 --run-name r1_zero_three_shot_seed44
uv run python scripts/grpo.py --prompt-strategy R1_ZERO_THREE_SHOT --seed 45 --run-name r1_zero_three_shot_seed45
