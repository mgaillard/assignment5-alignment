from typing import Callable, Literal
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


def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    ):
    """
    Compute advantages by applying the requested baseline and normalization within each group.

    Args:
        raw_rewards (torch.Tensor): shape (rollout_batch_size,). Unnormalized rewards for each rollout response, where rollout_batch_size = n_prompts_per_rollout_batch * group_size.
        group_size (int): Number of responses per question (group).
        baseline (Literal["mean", "none"]): For this problem, support mean, which subtracts the per-group mean reward. Later, none will mean no baseline subtraction.
        advantage_eps (float): Small constant to avoid division by zero in normalization.
        advantage_normalizer (Literal["std", "none", "mean"]): For this problem, support std, which divides by the per-group standard deviation. Later, none will mean no normalization and mean will mean divide by the per-group mean reward.

    Returns:
        tuple[torch.Tensor, dict[str, float]]: A tuple containing:
            - advantages (torch.Tensor): shape (rollout_batch_size,). Group-normalized rewards for each rollout response.
            - metadata (dict[str, float]): Your choice of other statistics to log (e.g. mean, std, max/min of rewards).
    """
    if baseline not in ["mean", "none"]:
        raise NotImplementedError("Only 'mean' and 'none' baselines are supported")
    if advantage_normalizer not in ["std", "none"]:
        raise NotImplementedError("Only 'std' and 'none' advantage normalizers are supported")

    rollout_batch_size = raw_rewards.shape[0]

    if rollout_batch_size % group_size != 0:
        raise ValueError("rollout_batch_size must be divisible by group_size")

    raw_rewards = raw_rewards.view(-1, group_size)

    if baseline == "mean":
        group_means = raw_rewards.mean(dim=1, keepdim=True)
        raw_rewards = raw_rewards - group_means

    if advantage_normalizer == "std":
        group_stds = raw_rewards.std(dim=1, keepdim=True)
        raw_rewards = raw_rewards / (group_stds + advantage_eps)

    advantages = raw_rewards.view(-1)
    metadata = {
        "min_advantage": advantages.min().item(),
        "max_advantage": advantages.max().item(),
        "mean_advantage": advantages.mean().item(),
        "std_advantage": advantages.std().item(),
    }

    return advantages, metadata
    

def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Compute the policy-gradient loss at every token, where raw_rewards_or_advantages is either the raw reward or an already-normalized advantage.

    Args:
        raw_rewards_or_advantages: torch.Tensor
            Shape (batch_size,) or (batch_size, 1), scalar reward/advantage for each rollout response.
        policy_log_probs: torch.Tensor
            Shape (batch_size, sequence_length), logprobs for each token.
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]
            "none": no importance reweighting; "noclip": apply importance
            reweighting without clipping; "grpo": do PPO/GRPO-style
            token-level reweighting and clipping; "gspo": do GSPO-style
            sequence-level reweighting and clipping.
        old_log_probs: torch.Tensor | None
            Required unless importance_reweighting_method = "none"; shape
            (batch_size, sequence_length).
        cliprange: float | None = None
            Clip parameter epsilon, required when importance_reweighting_method
            is "grpo" or "gspo".
        response_mask: torch.Tensor | None = None
            Optional shape (batch_size, sequence_length) mask over response
            tokens. Required for GSPO implementations that average the
            sequence-level log-ratio over response tokens only.

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]].
            per_token_policy_gradient_loss
                Shape (batch_size, sequence_length), the per-token
                policy-gradient loss (to be aggregated across the batch and
                sequence dimensions in the training loop).
            metadata
                Statistics from the underlying loss call, such as
                clip-fraction components.
    """
    if importance_reweighting_method not in ["none"]:
        raise NotImplementedError(f"Importance reweighting method '{importance_reweighting_method}' is not implemented. Only 'none' is currently supported.")

    per_token_policy_gradient_loss = -raw_rewards_or_advantages * policy_log_probs
    
    metadata = {}
    return per_token_policy_gradient_loss, metadata


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
    ) -> torch.Tensor:
    """
    Aggregate the per-token policy-gradient loss according to the response mask and loss-normalization strategy.

    Args:
        per_token_policy_gradient_loss: torch.Tensor
            Shape (batch_size, sequence_length), the per-token policy-gradient
            loss (to be aggregated across the batch and sequence dimensions in
            the training loop).
        mask: torch.Tensor
            Shape (batch_size, sequence_length), denoting which positions should
            be included in the loss.
        loss_normalization: Literal["sequence", "constant"] = "sequence"
            "sequence": average loss over each sequence, then average over
            sequences; "constant": normalize total loss by a constant.
        normalization_constant: int | None = None
            The constant to divide total loss by; required if
            loss_normalization = "constant".

    Returns:
        loss: torch.Tensor
            A scalar containing the aggregated loss.
    """
    if loss_normalization not in ["sequence"]:
        raise NotImplementedError(f"Loss normalization method '{loss_normalization}' is not implemented. Only 'sequence' is currently supported.")
    
    # Apply the mask to the per-token loss
    masked_loss = per_token_policy_gradient_loss * mask

    if loss_normalization == "sequence":
        # Average over each sequence, then average over sequences
        sequence_lengths = mask.sum(dim=1)
        sequence_loss = masked_loss.sum(dim=1) / sequence_lengths
        loss = sequence_loss.mean()

    return loss
