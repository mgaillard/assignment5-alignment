"""
Use OLMo-2-0425-1B to evaluate GSM8K predictions.

Running:

```
python scripts/evaluate_gsm8k.py \
    --input-path <path_to_gsm8k_dataset.jsonl> \
    --model-name-or-path "allenai/OLMo-2-0425-1B" \
    --prompt-strategy QUESTION_ONLY \
    --num-examples 32 \
    --output-path <path_to_write_output.jsonl>
```

The output JSONL contains question, ground_truth, response, format_reward,
answer_reward, and reward for each evaluated example. A progress bar tracks
generation batches of at most 32 prompts, and the final log summary reports counts and percentages
for positive (> 0) rewards.
The ground truth is extracted from the text after the last #### in the
dataset answer.

--model-name-or-path also accepts a local checkpoint saved by scripts/grpo.py
(e.g. runs/<run>/checkpoints/step_0050 or runs/<run>/final_model). Use the
--prompt-strategy the policy was trained with (scripts/grpo.py defaults to R1_ZERO).
"""
import argparse
import json
import logging

from dataclasses import asdict

from tqdm import tqdm

from cs336_alignment.vllm_utils import VLLMServer
from cs336_alignment.gsm8k import (
    PromptStrategy,
    convert_gsm8k_example_to_prompt,
    create_sampling_parameters,
    extract_ground_truth,
    grade_answer_from_model,
    read_prompts_from_gsm8k,
)

logger = logging.getLogger(__name__)

GENERATION_BATCH_SIZE = 32


def main(input_path, model_name_or_path, prompt_strategy: PromptStrategy, output_path, num_examples: int = 5):
    if num_examples <= 0:
        raise ValueError("num_examples must be a positive integer")
    logger.info("Reading GSM8K dataset from %s", input_path)
    gsm8k_dataset = read_prompts_from_gsm8k(input_path)
    gsm8k_dataset = gsm8k_dataset[:num_examples]

    logger.info("Starting VLLM server...")
    server = VLLMServer(
        model_id=model_name_or_path,
        gpu_memory_utilization=0.5
    )
    server.start()
    logger.info("VLLM server started.")

    total_examples = 0
    good_rewards = {"reward": 0, "format_reward": 0, "answer_reward": 0}
    try:
        sampling_params = create_sampling_parameters(prompt_strategy)
        prompts = [convert_gsm8k_example_to_prompt(example, prompt_strategy) for example in gsm8k_dataset]
        output = []
        for start in tqdm(
            range(0, len(prompts), GENERATION_BATCH_SIZE),
            desc="Generating completions",
            unit="batch",
        ):
            output.extend(server.generate_completions(
                prompts=prompts[start:start + GENERATION_BATCH_SIZE],
                sampling_params=sampling_params,
            ))

        with open(output_path, "w", encoding="utf-8") as fout:
            for example, completion in zip(gsm8k_dataset, output, strict=True):
                ground_truth = extract_ground_truth(example.answer)
                grade = grade_answer_from_model(completion.text, ground_truth, prompt_strategy)
                rewards = asdict(grade)
                fout.write(json.dumps({
                    "question": example.question,
                    "ground_truth": ground_truth,
                    "response": completion.text,
                    **rewards,
                }) + "\n")
                total_examples += 1
                for name, value in rewards.items():
                    good_rewards[name] += int(value > 0.0)

    finally:
        server.stop()
        logger.info("VLLM server stopped.")

    logger.info("Evaluation summary | Total examples: %d", total_examples)
    for name, count in good_rewards.items():
        percentage = 100.0 * count / total_examples if total_examples else 0.0
        logger.info("Good %s: %d/%d (%.2f%%)", name, count, total_examples, percentage)
    logger.info("Predictions written to %s", output_path)


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(module)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-path",
        default="data/gsm8k/test.jsonl",
        help="Path to the GSM8K dataset (JSONL format with question and answer keys)",
    )
    parser.add_argument(
        "--model-name-or-path",
        default="allenai/OLMo-2-0425-1B",
        help="HF name or path of the model to use",
    )
    parser.add_argument(
        "--prompt-strategy",
        choices=[strategy.name for strategy in PromptStrategy],
        default=PromptStrategy.R1_ZERO_THREE_SHOT.name,
        help="Prompt strategy to use for evaluation",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=32,
        help="Evaluate only the first N examples (positive integer; default: 32)",
    )
    parser.add_argument(
        "--output-path",
        default="gsm8k_evaluation.jsonl",
        help="Path to write JSONL predictions with ground truth and per-example rewards",
    )
    args = parser.parse_args()

    main(
        input_path=args.input_path,
        model_name_or_path=args.model_name_or_path,
        prompt_strategy=PromptStrategy[args.prompt_strategy],
        output_path=args.output_path,
        num_examples=args.num_examples,
    )
