import torch
from transformers import PreTrainedTokenizer, PreTrainedModel

def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizer,
    pad_to_multiple_of: int | None = None,
    ) -> dict[str, torch.Tensor]:
    """
    Tokenizes the given prompt and output strings separately using the provided tokenizer.
    Prompts and outputs are tokenized separately, concatenated without inserting special tokens between them.

    Example:
        prompt_strs = ["Hello World", "This is a test."]
        output_strs = ["Hello World", "This is a test."]
        input_ids = [[3, 2, 4, 2, 3, 2, 4, 2, 0], [5, 6, 7, 8, 2, 5, 6, 7, 8]]
        labels = [[2, 4, 2, 3, 2, 4, 2, 0, 0], [6, 7, 8, 2, 5, 6, 7, 8, 2]]
        response_mask = [[0, 0, 0, 1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1, 1]]

    Args:
        prompt_strs (list[str]): List of prompt strings.
        output_strs (list[str]): List of output strings.
        tokenizer (PreTrainedTokenizer): Tokenizer to use for tokenization.
        pad_to_multiple_of (int | None): If set, right-pad so that the sequence length of the returned tensors
            is a multiple of this value. Padding is masked out of response_mask. Limiting the number of distinct
            shapes avoids unbounded memory growth on MPS, which caches compiled graphs per tensor shape.

    Returns:
        dict[str, torch.Tensor]: Dictionary containing 
            "input_ids" (torch.Tensor):
                The tokenized prompt and output strings, with the final token sliced off.
                Shape is (batch_size, max(prompt_and_output_lens) - 1).

            "labels" (torch.Tensor):
                Shifted input ids, i.e., the input ids without the first token.
                Shape is (batch_size, max(prompt_and_output_lens) - 1).

            "response_mask" (torch.Tensor):
                A mask aligned with labels, with value 1 where the corresponding label token is part of the response and 0 otherwise.
                Shape is (batch_size, max(prompt_and_output_lens) - 1).
    """
    assert len(prompt_strs) == len(output_strs), "Prompt and output lists must have the same batch size."
    assert tokenizer.pad_token_id is not None, "Tokenizer must have a pad token."

    prompt_encodings = tokenizer(prompt_strs, add_special_tokens=False, padding=True, truncation=True, return_tensors="pt")
    output_encodings = tokenizer(output_strs, add_special_tokens=False, padding=True, truncation=True, return_tensors="pt")

    # Concatenate prompt and output encodings without inserting special tokens between them, also padding is concatenated.
    input_ids = torch.cat([prompt_encodings["input_ids"], output_encodings["input_ids"]], dim=1)
    attention_mask = torch.cat([prompt_encodings["attention_mask"], output_encodings["attention_mask"]], dim=1)
    is_from_output = torch.cat([torch.zeros_like(prompt_encodings["attention_mask"]), output_encodings["attention_mask"]], dim=1)

    # Sort tokens by attention mask to move padding to the end for each sequence in the batch.
    order = attention_mask.argsort(dim=1, descending=True, stable=True)

    mask = attention_mask.gather(1, order)  # 1s for valid tokens, 0s for right padding
    ids = input_ids.gather(1, order).masked_fill(mask == 0, tokenizer.pad_token_id) # ensure padding uses pad_id
    is_from_output = is_from_output.gather(1, order)  # Align the output mask with the sorted input ids

    if pad_to_multiple_of is not None and pad_to_multiple_of > 1:
        # Returned tensors have length ids.shape[1] - 1 (shifted inputs/labels).
        extra = -(ids.shape[1] - 1) % pad_to_multiple_of
        ids = torch.nn.functional.pad(ids, (0, extra), value=tokenizer.pad_token_id)
        is_from_output = torch.nn.functional.pad(is_from_output, (0, extra), value=0)

    return {
        "input_ids": ids[:, :-1], # Exclude the last token for input_ids to align with shifted labels
        "labels": ids[:, 1:],
        "response_mask": is_from_output[:, 1:],
    }

def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
    ) -> dict[str, torch.Tensor]:
    """
    Compute the per-token conditional log-probabilities (given the previous tokens) from a causal language model, and optionally the entropy of the model's next-token distribution.

    Args:
        model (PreTrainedModel): HuggingFace model used for scoring (placed on the correct device and in inference mode if gradients should not be computed).
        input_ids (torch.Tensor): shape (batch_size, sequence_length), concatenated prompt + response tokens.
        labels (torch.Tensor): shape (batch_size, sequence_length), labels.
        return_token_entropy (bool, optional): Whether to return the entropy of the next-token distribution. Defaults to False.

    Returns:
        dict[str, torch.Tensor]: Dictionary containing:
            "log_probs" (torch.Tensor): shape (batch_size, sequence_length), the per-token log-probabilities.
            "token_entropy" (torch.Tensor, optional): shape (batch_size, sequence_length), the entropy of the next-token distribution, if return_token_entropy is True.
    """
    logits = model(input_ids).logits
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    result = {"log_probs": log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)}
    if return_token_entropy:
        # Entropy is only used for logging, keep it out of the autograd graph to save memory.
        with torch.no_grad():
            token_entropy = -(log_probs * log_probs.exp()).sum(dim=-1)
        result["token_entropy"] = token_entropy
    return result
