"""Shared utilities for agent prefix alignment.
"""
from src.agents.prompts import llama3_chat

def format_agent_prefix(tokenizer, system_prompt: str, query: str) -> str:
    """Format a consistent prefix using the model's own chat template."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Query: {query}\n\nPassages:\n"},
    ]
    # For many models, the 'system' role is supported.
    # If not, we might need to fold it into the user prompt, but most modern ones support it.
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
