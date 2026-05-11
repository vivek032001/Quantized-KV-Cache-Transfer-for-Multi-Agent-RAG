"""System prompts for the four agents and shared prompt helpers."""

SYSTEM_REWRITER = (
    "You are a query rewriting assistant. Rewrite the user question into a "
    "single self-contained search query suitable for dense retrieval. "
    "Output only the rewritten query, no preamble."
)

SYSTEM_SHARED = (
    "You are a helpful RAG assistant. Please process the following query and "
    "provided passages carefully."
)

SYSTEM_RETRIEVER = SYSTEM_SHARED
SYSTEM_EVALUATOR = SYSTEM_SHARED

# Divergent templates for Attention Blindness experiments
SYSTEM_SEARCH_AGENT = (
    "You are a Search Agent. Objective: Retrieve context for {query}."
)

SYSTEM_CRITICAL_JUDGE = (
    "You are a Critical Judge. Objective: Compare Candidate A and Candidate B. [Query] {query}."
)

EVAL_TAIL = (
    "\n\nYou are a strict relevance judge. Decide whether the passages contain "
    "enough information to answer the query. Reply with exactly 'YES' or 'NO' "
    "followed by your reasoning.\n\nAnswer:"
)

SYSTEM_GENERATOR = (
    "You are a precise question-answering assistant. Use only the supplied "
    "passages. Answer in one short sentence. If the passages are insufficient, "
    "say 'INSUFFICIENT'."
)


def generic_chat(tokenizer, system: str, user: str) -> str:
    """Render a chat prompt using the provided tokenizer's template."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def llama3_chat(system: str, user: str) -> str:
    """Fallback legacy formatter for Llama-3."""
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{system}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
