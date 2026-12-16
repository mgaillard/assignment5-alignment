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
"""
import argparse
import json
import logging
import sys

from dataclasses import asdict, dataclass
from enum import Enum

from tqdm import tqdm

from cs336_alignment.vllm_utils import VLLMServer
from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn

logger = logging.getLogger(__name__)

GENERATION_BATCH_SIZE = 32


class PromptStrategy(Enum):
    QUESTION_ONLY = 1
    R1_ZERO = 2
    R1_ZERO_THREE_SHOT = 3


@dataclass
class GSM8KExample:
    question: str
    answer: str


@dataclass
class RewardOutput:
    format_reward: float
    answer_reward: float
    reward: float


def create_sampling_parameters(prompt_strategy: PromptStrategy) -> dict:
    sampling_params = {"temperature": 1.0, "max_tokens": 512, "n": 1, "seed": 42}
    if prompt_strategy == PromptStrategy.R1_ZERO or prompt_strategy == PromptStrategy.R1_ZERO_THREE_SHOT:
        # R1_ZERO and R1_ZERO_THREE_SHOT both ask the model to end its answer with the string </answer>
        sampling_params['stop'] = ["</answer>"]
        sampling_params['include_stop_str_in_output'] = True
    return sampling_params


def read_prompts_from_gsm8k(input_path) -> list[GSM8KExample]:
    prompts = []
    with open(input_path, "r") as f:
        for line in f:
            data = json.loads(line)
            prompts.append(GSM8KExample(question=data["question"], answer=data["answer"]))
    return prompts


def extract_ground_truth(answer: str) -> str:
    _, separator, ground_truth = answer.rpartition("####")
    if not separator or not ground_truth.strip():
        raise ValueError("GSM8K answer must contain a non-empty ground truth after ####")
    return ground_truth.strip()


def convert_gsm8k_example_to_prompt(example: GSM8KExample, prompt_strategy: PromptStrategy) -> str:
    if prompt_strategy == PromptStrategy.QUESTION_ONLY:
        # Just asking the question without providing any reasoning steps
        return example.question + " Please put your final answer within \\boxed{{}}."
    elif prompt_strategy == PromptStrategy.R1_ZERO:
        # Instructions for the model
        prompt = "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n"
        prompt += "User: "
        prompt += example.question
        prompt += "\nAssistant: <think>"
        return prompt
    elif prompt_strategy == PromptStrategy.R1_ZERO_THREE_SHOT:
        # Instructions and three examples to teach the model
        prompt = "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n"
        prompt += "User: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
        prompt += "Assistant: <think> There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. So the answer is 6. </think> <answer> 6 </answer>\n"
        prompt += "User: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
        prompt += "Assistant: <think> There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. So the answer is 5. </think> <answer> 5 </answer>\n"
        prompt += "User: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
        prompt += "Assistant: <think> Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. So the answer is 39. </think> <answer> 39 </answer>\n"
        prompt += "User: "
        prompt += example.question
        prompt += "\nAssistant: <think>"
        return prompt
    else:
        raise ValueError(f"Unknown prompt strategy: {prompt_strategy}")


def grade_answer_from_model(response, ground_truth, prompt_strategy: PromptStrategy):
    if prompt_strategy == PromptStrategy.QUESTION_ONLY:
        reward_output = question_only_reward_fn(response, ground_truth)
    elif prompt_strategy == PromptStrategy.R1_ZERO or prompt_strategy == PromptStrategy.R1_ZERO_THREE_SHOT:
        reward_output = r1_zero_reward_fn(response, ground_truth)
    else:
        raise ValueError(f"Unknown prompt strategy: {prompt_strategy}")
    
    return RewardOutput(
        format_reward=reward_output["format_reward"],
        answer_reward=reward_output["answer_reward"],
        reward=reward_output["reward"]
    )


def main(input_path, model_name_or_path, prompt_strategy: PromptStrategy, output_path, num_examples: int = 5):
    if num_examples <= 0:
        raise ValueError("num_examples must be a positive integer")
    logger.info("Reading GSM8K dataset from %s", input_path)
    gsm8k_dataset = read_prompts_from_gsm8k(input_path)
    gsm8k_dataset = gsm8k_dataset[:num_examples]

    logger.info("Starting VLLM server...")
    server = VLLMServer(
        model_id=model_name_or_path,
        gpu_memory_utilization=0.125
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
