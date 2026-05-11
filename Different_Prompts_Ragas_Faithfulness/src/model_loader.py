"""Singleton loader for the shared Llama-3-8B-Instruct model.

All four agents share this one model instance. KV caches are tied to specific
(W_K, W_V) matrices, so multiple instances would be incompatible.
"""
from functools import lru_cache
from typing import Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"


@lru_cache(maxsize=1)
def get_model_and_tokenizer(
    dtype: str = "bfloat16",
    device_map: str = "cuda:0",
    load_in_4bit: bool = False,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load Llama-3-8B-Instruct once and cache it.

    SDPA attention (not FlashAttention-2) — FA2 has rough edges around custom
    past_key_values injection that we rely on.
    """
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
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

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)
    model.eval()
    return model, tok


def model_kv_dims(model) -> dict:
    cfg = model.config
    return {
        "n_layers": cfg.num_hidden_layers,
        "n_kv_heads": cfg.num_key_value_heads,
        "head_dim": cfg.hidden_size // cfg.num_attention_heads,
    }
