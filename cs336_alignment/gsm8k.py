"""
GSM8K helpers shared by the evaluation and training scripts: dataset loading, prompt construction,
sampling parameters and grading.
"""
import json

from dataclasses import dataclass
from enum import Enum
from typing import Callable

from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn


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


def create_sampling_parameters(
    prompt_strategy: PromptStrategy,
    temperature: float = 1.0,
    max_tokens: int = 512,
    n: int = 1,
    seed: int = 42,
) -> dict:
    sampling_params = {"temperature": temperature, "max_tokens": max_tokens, "n": n, "seed": seed}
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


def get_reward_fn(prompt_strategy: PromptStrategy) -> Callable[[str, str], dict[str, float]]:
    if prompt_strategy == PromptStrategy.QUESTION_ONLY:
        return question_only_reward_fn
    elif prompt_strategy == PromptStrategy.R1_ZERO or prompt_strategy == PromptStrategy.R1_ZERO_THREE_SHOT:
        return r1_zero_reward_fn
    else:
        raise ValueError(f"Unknown prompt strategy: {prompt_strategy}")


def grade_answer_from_model(response, ground_truth, prompt_strategy: PromptStrategy) -> RewardOutput:
    reward_output = get_reward_fn(prompt_strategy)(response, ground_truth)
    return RewardOutput(
        format_reward=reward_output["format_reward"],
        answer_reward=reward_output["answer_reward"],
        reward=reward_output["reward"]
    )
