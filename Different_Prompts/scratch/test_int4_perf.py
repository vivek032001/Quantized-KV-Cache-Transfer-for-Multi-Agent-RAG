import time
import torch
from src.kv_cache.extractor import KVSlice
from src.kv_cache.injector import rerotate_slice
from src.model_loader import get_model_and_tokenizer

def test():
    print("Testing Rerotate Performance...")
    device = "cuda:0"
    model, tok = get_model_and_tokenizer()
    
    n_layers = 32
    n_heads = 32
    seq_len = 100
    head_dim = 128
    
    # Create dummy KV tensors
    keys = [torch.randn(1, n_heads, seq_len, head_dim, device=device, dtype=torch.bfloat16) for _ in range(n_layers)]
    values = [torch.randn(1, n_heads, seq_len, head_dim, device=device, dtype=torch.bfloat16) for _ in range(n_layers)]
    
    doc = KVSlice(keys=keys, values=values, span_len=seq_len, dtype=torch.bfloat16, device=torch.device(device))
    
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    
    # Simulate a shift from 100 to 150
    aligned = rerotate_slice(doc, 100, 150, model)
    
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    
    print(f"Rerotate: {t1 - t0:.4f}s")

if __name__ == "__main__":
    test()
