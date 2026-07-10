"""Singleton loader for the shared Llama-3-8B-Instruct model.

All four agents share this one model instance. KV caches are tied to specific
(W_K, W_V) matrices, so multiple models would be incompatible.
"""
from functools import lru_cache
from typing import Tuple
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_CURRENT_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
_CURRENT_DEVICE = "cuda:0"
_CURRENT_LOAD_IN_4BIT = False
_CURRENT_ATTN_IMPL = "sdpa"


def set_model_id(model_id: str):
    global _CURRENT_MODEL_ID
    _CURRENT_MODEL_ID = model_id


def set_attn_implementation(impl: str):
    """'sdpa' (default, fast) or 'eager' (required for output_attentions).

    Must be called BEFORE the first get_model_and_tokenizer() — the loader is
    an lru_cache singleton, so a later change won't reload the model.
    """
    global _CURRENT_ATTN_IMPL
    if impl not in {"sdpa", "eager"}:
        raise ValueError(f"attn implementation must be 'sdpa' or 'eager', got {impl!r}")
    _CURRENT_ATTN_IMPL = impl


def set_device(device: str):
    global _CURRENT_DEVICE
    _CURRENT_DEVICE = device


def set_load_in_4bit(load_in_4bit: bool):
    global _CURRENT_LOAD_IN_4BIT
    _CURRENT_LOAD_IN_4BIT = load_in_4bit


@lru_cache(maxsize=1)
def get_model_and_tokenizer(
    model_id: str = None,
    dtype: str = "bfloat16",
    device_map: str = None,
    load_in_4bit: bool = None,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load an LLM once and cache it."""
    if model_id is None:
        model_id = _CURRENT_MODEL_ID
    if device_map is None:
        device_map = _CURRENT_DEVICE
    if load_in_4bit is None:
        load_in_4bit = _CURRENT_LOAD_IN_4BIT

    token = os.environ.get("HF_TOKEN")

    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True, token=token)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=False, token=token)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    torch_dtype = torch.bfloat16 # Default to bfloat16 for modern GPUs

    kwargs = dict(
        torch_dtype=torch_dtype,
        device_map=device_map,
        attn_implementation=_CURRENT_ATTN_IMPL,
        token=token,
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

    # Force specific GPU if requested
    if isinstance(device_map, str) and "cuda:" in device_map:
        gpu_id = int(device_map.split(":")[-1])
        kwargs["device_map"] = {"": gpu_id}

    print(f"DEBUG: Loading {model_id} on {kwargs['device_map']} (4bit={load_in_4bit})")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            local_files_only=True,
            **kwargs
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            local_files_only=False,
            **kwargs
        )
    model.eval()
    return model, tok

def model_kv_dims(model) -> dict:
    cfg = model.config
    return {
        "n_layers": cfg.num_hidden_layers,
        "n_kv_heads": getattr(cfg, "num_key_value_heads", cfg.num_attention_heads),
        "head_dim": cfg.hidden_size // cfg.num_attention_heads,
    }
