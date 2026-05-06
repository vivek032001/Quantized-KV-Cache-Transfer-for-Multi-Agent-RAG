"""Shared utilities for agent prefix alignment.
"""
from src.agents.prompts import llama3_chat

def format_agent_prefix(system_prompt: str, query: str) -> str:
    """Format a consistent prefix that ensures KV alignment across agents."""
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_prompt}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"Query: {query}\n\nPassages:\n"
    )
