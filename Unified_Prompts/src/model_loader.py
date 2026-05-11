"""Singleton loader for the shared Llama-3-8B-Instruct model.

All four agents share this one model instance. KV caches are tied to specific
(W_K, W_V) matrices, so multiple instances would be incompatible.
"""
from functools import lru_cache
from typing import Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_CURRENT_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
_CURRENT_DEVICE = "cuda:3"


def set_model_id(model_id: str):
    global _CURRENT_MODEL_ID
    _CURRENT_MODEL_ID = model_id


def set_device(device: str):
    global _CURRENT_DEVICE
    _CURRENT_DEVICE = device


@lru_cache(maxsize=1)
def get_model_and_tokenizer(
    model_id: str = None,
    dtype: str = "bfloat16",
    device_map: str = None,
    load_in_4bit: bool = False,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load an LLM once and cache it.

    SDPA attention (not FlashAttention-2) - FA2 has rough edges around custom
    past_key_values injection that we rely on.
    """
    if model_id is None:
        model_id = _CURRENT_MODEL_ID
    if device_map is None:
        device_map = _CURRENT_DEVICE

    # Let Transformers handle the model_id directly
    pass

    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    except OSError:
        print(f"DEBUG: Model not found locally, downloading {model_id}...")
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]

    kwargs = dict(
        torch_dtype=torch_dtype,
        device_map=device_map,
        attn_implementation="sdpa",
    )
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        kwargs.pop("torch_dtype")

    print(f"DEBUG: CUDA available in process: {torch.cuda.is_available()}")
    print(f"DEBUG: Loading model {model_id} on {device_map} with dtype {torch_dtype}")
    
    # If device_map is a string like 'cuda:3', use it. 
    # Transformers handles it, but sometimes we want to be explicit.
    if "cuda:" in str(device_map):
        gpu_id = int(device_map.split(":")[-1])
        kwargs["device_map"] = {"": gpu_id}
    else:
        kwargs["device_map"] = device_map

    print(f"DEBUG: Loading model {model_id}...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            local_files_only=True,
            **kwargs
        )
    except OSError:
        print(f"DEBUG: Weights not found locally, downloading {model_id}...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            local_files_only=False,
            **kwargs
        )
    print(f"DEBUG: Model loaded on device: {model.device}")
    model.eval()
    return model, tok


def model_kv_dims(model) -> dict:
    cfg = model.config
    return {
        "n_layers": cfg.num_hidden_layers,
        "n_kv_heads": cfg.num_key_value_heads,
        "head_dim": cfg.hidden_size // cfg.num_attention_heads,
    }
