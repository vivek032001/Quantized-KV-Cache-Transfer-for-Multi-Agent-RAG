"""Manual greedy/sampling decode loop that plays nicely with hand-spliced caches.

Don't use model.generate when you've already manipulated past_key_values —
generate's internal cache management will fight you.
"""
from typing import Optional

import torch
from transformers import DynamicCache

from src.kv_cache.injector import make_decode_position_ids
from src.kv_cache.shapes import cache_total_len


def _build_stop_ids(tok, eos_token_id: int) -> set:
    """Build a set of stop token IDs that works across model architectures."""
    stop = {eos_token_id}
    # Try common end-of-turn tokens for various architectures
    for special in ["<|eot_id|>", "<|im_end|>", "<end_of_turn>", "</s>"]:
        tid = tok.convert_tokens_to_ids(special)
        if tid is not None and tid != tok.unk_token_id:
            stop.add(tid)
    return stop


@torch.inference_mode()
def greedy_continue(
    model,
    tok,
    cache: DynamicCache,
    max_new_tokens: int,
    eos_token_id: Optional[int] = None,
    temperature: float = 0.0,
) -> str:
    """Continue decoding from the current state of `cache`.

    The cache must already include the assistant header tokens. We feed one
    token at a time, appending its KV to `cache` via use_cache=True.
    """
    if eos_token_id is None:
        eos_token_id = tok.eos_token_id
    stop_ids = _build_stop_ids(tok, eos_token_id)

    device = model.device
    # Seed the loop by greedily picking the first token from the last logits
    # already produced when the prefix was prefilled. The caller is responsible
    # for having prefilled the assistant header; we re-run the LAST cached
    # position-id token to get its logits cheaply by feeding a 1-token forward.
    # Simpler: caller hands us a cache whose last forward output included logits
    # for the last assistant-header token; we don't have that here, so we
    # bootstrap with a single forward over a dummy "next" position.
    out_ids = []
    for _ in range(max_new_tokens):
        total_len = cache_total_len(cache)
        # Always take logits for the last position the model just saw. We feed
        # the previously sampled token (or, on first iter, we need a token to
        # feed — caller's contract is to leave the cache ending right after
        # the assistant header, so we sample from logits of the most recently
        # appended token by replaying via a 1-token forward of the last token.
        if not out_ids:
            # First step: peek logits by re-feeding the last cached token. The
            # caller's last forward already populated logits for that token in
            # its return value, but we don't carry that across. Cheapest fix:
            # do a single 1-token forward of `tok.bos_token_id`-equivalent
            # placeholder is wrong. Instead: caller must pass us the logits of
            # the last prefill step. See run_evaluator below for the pattern.
            raise RuntimeError(
                "greedy_continue requires bootstrap_logits; use greedy_continue_from_logits"
            )
        next_id = out_ids[-1]
        if next_id in stop_ids:
            break
        pos = make_decode_position_ids(total_len, device)
        out = model(
            input_ids=torch.tensor([[next_id]], device=device),
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
        )
        logits = out.logits[0, -1]
        if temperature == 0.0:
            nxt = int(torch.argmax(logits).item())
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = int(torch.multinomial(probs, 1).item())
        out_ids.append(nxt)
    return tok.decode(out_ids, skip_special_tokens=True)


@torch.inference_mode()
def greedy_continue_from_logits(
    model,
    tok,
    layers: tuple,
    bootstrap_logits: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
) -> str:
    """Greedy/sampling decode given the logits from the last prefill step.

    `bootstrap_logits` is the (vocab_size,) logits tensor of the LAST token
    that was just prefilled into `cache`. We sample the first new token from
    these, append it to the cache via a 1-token forward, then loop.
    """
    eos = tok.eos_token_id
    stop_ids = _build_stop_ids(tok, eos)
    device = model.device

    if temperature == 0.0:
        first = int(torch.argmax(bootstrap_logits).item())
    else:
        first = int(torch.multinomial(torch.softmax(bootstrap_logits / temperature, dim=-1), 1).item())

    # We keep track of the total sequence length manually since we are using raw tuples
    current_len = layers[0][0].shape[2]
    
    out_ids = [first]
    if first in stop_ids:
        return ""

    for _ in range(max_new_tokens - 1):
        pos = make_decode_position_ids(current_len, device)
        mask = torch.ones((1, current_len + 1), device=device, dtype=torch.long)
        out = model(
            input_ids=torch.tensor([[out_ids[-1]]], device=device),
            position_ids=pos,
            attention_mask=mask,
            past_key_values=layers,
            use_cache=True,
        )
        layers = out.past_key_values # Model returns updated tuples
        current_len += 1
        logits = out.logits[0, -1]
        if temperature == 0.0:
            nxt = int(torch.argmax(logits).item())
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = int(torch.multinomial(probs, 1).item())
        if nxt in stop_ids:
            break
        out_ids.append(nxt)

    return tok.decode(out_ids, skip_special_tokens=True)
