from src.model_loader import get_model_and_tokenizer
model, tok = get_model_and_tokenizer()

DOC_OPEN = "\n###DOC_START###\n"
open_ids = tok(DOC_OPEN, add_special_tokens=False).input_ids

full = f"Query: what is the weather?\n {DOC_OPEN}hello"
full_ids = tok(full, add_special_tokens=False).input_ids

print("open_ids:", open_ids)
print("full_ids:", full_ids)

open_ids_no_newline = tok("###DOC_START###", add_special_tokens=False).input_ids
print("open_ids_no_newline:", open_ids_no_newline)

for i in range(len(full_ids) - len(open_ids_no_newline) + 1):
    if full_ids[i:i+len(open_ids_no_newline)] == open_ids_no_newline:
        print("Found without newline at index", i)
