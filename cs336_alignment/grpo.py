from typing import Callable
import torch

def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    ) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Compute rewards for a list of rollout responses, along with metadata for the reward components.

    Args:
        reward_fn (Callable[[str, str], dict[str, float]]): Scores the rollout responses against the ground truths, producing a dict with keys "reward", "format_reward", and "answer_reward".
        rollout_responses (list[str]): Rollouts from the policy. The length of this list is rollout_batch_size = n_prompts_per_rollout_batch * group_size.
        repeated_ground_truths (list[str]): The ground truths for the examples. The length of this list is rollout_batch_size, because the ground truth for each example is repeated group_size times.

    Returns:
        tuple[torch.Tensor, dict[str, float]]: A tuple containing:
            - raw_rewards (torch.Tensor): shape (rollout_batch_size,). Unnormalized rewards for each rollout response.
            - metadata (dict[str, float]): Reward statistics to log. At minimum, include the mean total and format rewards over the rollout batch.
    """
    raw_rewards = []
    total_reward = 0.0
    format_reward = 0.0
    answer_reward = 0.0

    for response, ground_truth in zip(rollout_responses, repeated_ground_truths):
        rewards = reward_fn(response, ground_truth)
        raw_rewards.append(rewards["reward"])
        total_reward += rewards["reward"]
        format_reward += rewards["format_reward"]
        answer_reward += rewards["answer_reward"]

    raw_rewards = torch.tensor(raw_rewards)
    metadata = {
        "mean_total_reward": total_reward / len(rollout_responses),
        "mean_format_reward": format_reward / len(rollout_responses),
        "mean_answer_reward": answer_reward / len(rollout_responses),
    }

    return raw_rewards, metadata
