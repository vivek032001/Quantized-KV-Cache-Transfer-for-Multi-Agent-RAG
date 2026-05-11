"""Canary Test: Verify KV cache injection by feeding a blank text prompt + a hijacked cache.
"""
import torch
from transformers import DynamicCache
from src.agents.evaluator import run_evaluator
from src.agents.retriever import run_retriever
from src.model_loader import get_model_and_tokenizer

def test_canary():
    print("Setting up Canary Test...")
    model, tok = get_model_and_tokenizer()
    
    # 1. Create the 'Secret' document
    secret_doc = "The secret fruit of the ancient mountains is the Purple Apple. It tastes like starlight."
    query = "What is the secret fruit?"
    
    # 2. Run Retriever to get the KV cache of this secret doc
    print("Extracting 'Apple' KV cache from Retriever...")
    doc_slice, _ = run_retriever(query, [secret_doc])
    
    # 2. Run a TEXT baseline and CAPTURE its cache
    print("Running TEXT Baseline and capturing 'Honest' cache...")
    from src.agents.evaluator import _eval_prefix, _eval_tail
    model, tok = get_model_and_tokenizer()
    
    # Manually build the full honest prompt
    docs_block = f"[1] {secret_doc}"
    full_prompt = _eval_prefix(query) + docs_block + _eval_tail()
    enc = tok(full_prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    
    honest_cache = DynamicCache()
    with torch.inference_mode():
        _ = model(**enc, past_key_values=honest_cache, use_cache=True)
    
    # 3. Run Retriever to get the 'Injected' cache
    print("\nExtracting 'Injected' KV cache from Retriever...")
    doc_slice, _ = run_retriever(query, [secret_doc])
    
    # 4. Mathematical Comparison
    print("\n--- CACHE FINGERPRINT ANALYSIS ---")
    eval_prefix_str = _eval_prefix(query)
    prefix_len = len(tok(eval_prefix_str, add_special_tokens=False).input_ids)
    doc_len = len(tok(docs_block, add_special_tokens=False).input_ids)
    
    print(f"Evaluator Prefix Len: {prefix_len}")
    honest_slice = honest_cache.key_cache[0][:, :, prefix_len:prefix_len+doc_len, :]
    injected_slice = doc_slice.keys[0]
    
    print(f"Honest Slice Shape: {honest_slice.shape}")
    print(f"Injected Slice Shape: {injected_slice.shape}")
    
    mse = torch.mean((honest_slice - injected_slice)**2).item()
    print(f"Layer 0 Key MSE: {mse:.8f}")
    
    if mse < 1e-4:
        print("FINGERPRINT MATCH! The tensors are identical. The model is just ignoring them.")
    else:
        print("FINGERPRINT MISMATCH! The injected memory is mathematically different from a fresh reading.")
    print("Running Evaluator with INJECTED cache...")
    result = run_evaluator(
        query=query,
        doc_slice=doc_slice,
        mode="fp16",
        max_new_tokens=32
    )
    
    print(f"KV-INJECTED Response: '{result['raw']}'")
    
    if "Purple" in result['raw']:
        print("\n[SUCCESS] Canary Test Passed! The Evaluator successfully read the 'Apple' memory from the injected KV cache.")
    else:
        print("\n[FAILURE] Canary Test Failed. The Evaluator did not see the 'Apple' in the injected cache.")

if __name__ == "__main__":
    test_canary()
