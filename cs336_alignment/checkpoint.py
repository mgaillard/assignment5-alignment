import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def get_attn_implementation(device: str) -> str:
    device_type = torch.device(device).type
    if device_type == "cuda":
        return "flash_attention_2"
    if device_type == "mps":
        return "sdpa"
    return "eager"


def get_model_and_tokenizer(model_id_or_dir: str, device: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_dir,
        device_map=device,
        torch_dtype=torch.bfloat16,
        attn_implementation=get_attn_implementation(device),
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir)
    return model, tokenizer
