import logging
from typing import Callable, Literal

from transformers import PreTrainedTokenizer, PreTrainedModel
import torch

from cs336_alignment.model import tokenize_prompt_and_output, get_response_log_probs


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
    device: torch.device | str | None = None,
    ):
    """
    Compute advantages by applying the requested baseline and normalization within each group.

    Args:
        raw_rewards (torch.Tensor): shape (rollout_batch_size,). Unnormalized rewards for each rollout response, where rollout_batch_size = n_prompts_per_rollout_batch * group_size.
        group_size (int): Number of responses per question (group).
        baseline (Literal["mean", "none"]): For this problem, support mean, which subtracts the per-group mean reward. Later, none will mean no baseline subtraction.
        advantage_eps (float): Small constant to avoid division by zero in normalization.
        advantage_normalizer (Literal["std", "none", "mean"]): For this problem, support std, which divides by the per-group standard deviation. Later, none will mean no normalization and mean will mean divide by the per-group mean reward.
        device (torch.device | str | None): Device of the returned advantages, e.g. the policy's device so they can be combined with its log-probs. Defaults to the device of raw_rewards.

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

    if device is not None:
        advantages = advantages.to(device)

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

    if raw_rewards_or_advantages.ndim == 1:
        raw_rewards_or_advantages = raw_rewards_or_advantages.unsqueeze(1)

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


def grpo_train_step(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    # Reward normalization
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    # Importance reweighting and clipping
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    # Loss normalization
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
    # Memory
    pad_to_multiple_of: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """
    Execute forward-and-backward passes, with gradient_accumulation_steps microbatches.

    Args:
        model: PreTrainedModel
            HuggingFace model to train.
        tokenizer: PreTrainedTokenizer
            Tokenizer to use for tokenization.
        optimizer: Optimizer
            Optimizer for the model.
        gradient_accumulation_steps: int
            Number of microbatches per optimizer step.
        max_grad_norm: float | None
            If not None, clip the gradient norm to this value before calling
            optimizer.step().
        reward_fn: Callable[[str, str], dict[str, float]]
            Scores the rollout responses against the ground truths, producing
            a dict with keys "reward", "format_reward", and "answer_reward".
        repeated_prompts: list[str]
            The prompts for the examples. The length of this list is
            rollout_batch_size, because the prompt for each example is repeated
            group_size times.
        rollout_responses: list[str]
            Rollouts from the policy. The length of this list is
            rollout_batch_size = n_prompts_per_rollout_batch * group_size.
        repeated_ground_truths: list[str]
            The ground truths for the examples. The length of this list is
            rollout_batch_size, because the ground truth for each example is
            repeated group_size times.
        group_size: int
            Number of responses per question (group).
        baseline: Literal["mean", "none"]
            If mean, subtract the per-group mean reward; if none, do nothing.
        advantage_eps: float
            Small constant to avoid division by zero in normalization.
        advantage_normalizer: Literal["std", "none", "mean"]
            If std, divide by the per-group standard deviation; if none, do
            nothing; if mean, divide by the per-group mean reward.
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]
            "none": no importance reweighting; "noclip": apply importance
            reweighting without clipping; "grpo": do PPO/GRPO-style token-level
            reweighting and clipping; "gspo": do GSPO-style sequence-level
            reweighting and clipping.
        old_log_probs: torch.Tensor | None
            Required unless importance_reweighting_method = "none"; shape
            (batch_size, sequence_length).
        cliprange: float | None = None
            Clip parameter epsilon, required when importance_reweighting_method
            is "grpo" or "gspo".
        loss_normalization: Literal["sequence", "constant"] = "sequence"
            "sequence": average loss over each sequence, then average over
            sequences; "constant": normalize total loss by a constant (fixed
            for all of training).
        normalization_constant: int | None = None
            The constant to divide total loss by; required if
            loss_normalization = "constant".
        pad_to_multiple_of: int | None = None
            If set, right-pad each micro-batch so its sequence length is a
            multiple of this value (masked out, does not change the loss).
            Bounds the number of distinct shapes, which keeps MPS memory bounded.

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]].
            loss
                scalar tensor. The batch loss, adjusted for gradient
                accumulation. We return this so we can log it.
            metadata
                Dict with metadata from the underlying loss call, gradient norm
                before clipping, and any other statistics you might want to log.
    """
    if baseline not in ["mean", "none"]:
        raise NotImplementedError("Only 'mean' and 'none' baselines are supported")
    if advantage_normalizer not in ["std", "none"]:
        raise NotImplementedError("Only 'std' and 'none' advantage normalizers are supported")
    if importance_reweighting_method not in ["none"]:
        raise NotImplementedError("Only 'none' importance reweighting method is supported")
    if loss_normalization not in ["sequence"]:
        raise NotImplementedError("Only 'sequence' loss normalizations is supported")

    device = model.device
    total_loss = torch.zeros((), device=device)

    # Statistics accumulated over micro-batches, then averaged (micro-batches all have the same size).
    accumulated_metadata: dict[str, float] = {}

    def accumulate(stats: dict[str, float]) -> None:
        for key, value in stats.items():
            accumulated_metadata[key] = accumulated_metadata.get(key, 0.0) + float(value)

    # Compute batch size, and micro batch size for gradient accumulation
    batch_size = len(repeated_prompts)
    micro_batch_size = batch_size // gradient_accumulation_steps
    num_batches = batch_size // micro_batch_size

    for i in range(0, batch_size, micro_batch_size):
        repeated_prompts_microbatch = repeated_prompts[i:i+micro_batch_size]
        rollout_responses_microbatch = rollout_responses[i:i+micro_batch_size]
        repeated_ground_truths_microbatch = repeated_ground_truths[i:i+micro_batch_size]

        # Forward pass.
        tokenizer_response = tokenize_prompt_and_output(
            repeated_prompts_microbatch, rollout_responses_microbatch, tokenizer, pad_to_multiple_of=pad_to_multiple_of
        )
        inputs_ids = tokenizer_response["input_ids"].to(device)
        labels = tokenizer_response["labels"].to(device)
        response_mask = tokenizer_response["response_mask"].to(device)
        response_outputs = get_response_log_probs(model, inputs_ids, labels, return_token_entropy=True)
        response_log_probs = response_outputs['log_probs']

        # Compute the loss based on the rewards
        rewards, rewards_metadata = compute_rollout_rewards(reward_fn, rollout_responses_microbatch, repeated_ground_truths_microbatch)
        advantages, advantages_metadata = compute_group_normalized_rewards(rewards, group_size, baseline, advantage_eps, advantage_normalizer, device=device)
        per_token_policy_gradient_loss, policy_gradient_metadata = compute_policy_gradient_loss(advantages, response_log_probs, importance_reweighting_method)
        loss = aggregate_loss_across_microbatch(per_token_policy_gradient_loss, response_mask, loss_normalization, normalization_constant)

        # Averaging the micro-batch losses makes the accumulated gradient that of the full batch
        loss = loss / num_batches
        total_loss += loss.detach()

        # Backward pass.
        loss.backward()

        # Mean entropy of the next-token distribution over response tokens.
        token_entropy = (response_outputs["token_entropy"] * response_mask).sum() / response_mask.sum().clamp(min=1)
        accumulate(rewards_metadata)
        accumulate(advantages_metadata)
        accumulate({key: value.mean().item() for key, value in policy_gradient_metadata.items()})
        accumulate({"token_entropy": token_entropy.item()})

    metadata: dict[str, torch.Tensor | float] = {
        key: value / num_batches for key, value in accumulated_metadata.items()
    }

    # Clip gradients (an infinite max norm only computes the norm)
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_grad_norm if max_grad_norm is not None else float("inf")
    )
    grad_clipped = max_grad_norm is not None and grad_norm.item() > max_grad_norm

    if grad_clipped:
        logging.debug(
            f"Gradient norm {grad_norm:.2f} exceeds max_grad_norm {max_grad_norm}. Clipping applied."
        )

    metadata["grad_norm"] = grad_norm.item()
    metadata["grad_clipped"] = float(grad_clipped)

    # Update weights once across entire batch.
    optimizer.step()
    # Zero gradients once across entire batch.
    optimizer.zero_grad()

    return total_loss, metadata
