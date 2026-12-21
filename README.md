# CS336 Spring 2026 Assignment 5: Alignment

For a full description of the assignment, see the assignment handout at
[cs336_spring2026_assignment5_alignment.pdf](./cs336_spring2026_assignment5_alignment.pdf)

We will include a supplemental (and completely optional) assignment on safety alignment, instruction tuning, and RLHF at [cs336_spring2026_assignment5_supplement_safety_rlhf.pdf](./cs336_spring2026_assignment5_supplement_safety_rlhf.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## Setup

As in previous assignments, we use `uv` to manage dependencies.

1. Install all packages except `flash-attn`, then all packages (`flash-attn` is weird)
```
uv sync --no-install-package flash-attn
uv sync
```

2. Run the required unit tests:

``` sh
uv run pytest tests/test_grpo.py
```

Initially, all tests should fail with `NotImplementedError`s.
To connect your implementation to the tests, complete the
functions in [./tests/adapters.py](./tests/adapters.py).

## Evaluation results for vanilla `OLMo-2-0425-1B`

Evaluation of `OLMo-2-0425-1B` performance on GSM8K using three different prompt strategies.

### Question only
Evaluation summary | Total examples: 1319
- Good reward: 9/1319 (0.68%)
- Good format_reward: 637/1319 (48.29%)
- Good answer_reward: 9/1319 (0.68%)

**Note: this prompt tends to have answers that repeat "Please put your final answer within \\boxed{{}}" from the question.**

### R1 zero
Evaluation summary | Total examples: 1319
- Good reward: 2/1319 (0.15%)
- Good format_reward: 584/1319 (44.28%)
- Good answer_reward: 2/1319 (0.15%)

**Note: this prompt tends to write more than the answer in the tags, for example <answer> Jeff gets 25 dollars. </answer>.**

### R1 zero with three examples
Evaluation summary | Total examples: 1319
- Good reward: 294/1319 (22.29%)
- Good format_reward: 1249/1319 (94.69%)
- Good answer_reward: 294/1319 (22.29%)

**Note: by far, this looks like the best prompt strategy.**

## Running GRPO on `OLMo-2-0425-1B`

To improve `OLMo-2-0425-1B` on GSM8K (Grade School Math 8K) with GRPO, run the following command:

```bash
# On a Mac laptop
uv run python scripts/grpo.py --policy-device mps --prompt-strategy R1_ZERO_THREE_SHOT

# On a CUDA device with 2 GPUs
uv run python scripts/grpo.py --prompt-strategy R1_ZERO_THREE_SHOT
```

Note that we use the `R1_ZERO_THREE_SHOT` prompt strategy because it's easier to improve a policy that already works some of the time. In comparison, a prompting strategy like `R1_ZERO` would be more difficult to improve with reinforcement learning because at the beginning it's only right 0.15% of the time; there is almost nothing to reinforce.

## Evaluation results for `OLMo-2-0425-1B` after GRPO

### R1 zero with three examples (after 50 training steps)

Evaluation summary | Total examples: 1319
- Good reward: 610/1319 (46.25%)
- Good format_reward: 1234/1319 (93.56%)
- Good answer_reward: 610/1319 (46.25%)
