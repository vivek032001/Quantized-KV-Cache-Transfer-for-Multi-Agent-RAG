"""LangGraph state machine: rewrite -> retrieve -> evaluate -> {generate, rewrite}.

Nodes mutate `s` and return `s` (consistent style; never return None or a
partial dict — LangGraph would silently drop keys).
"""
from langgraph.graph import END, StateGraph

from src.agents.evaluator import run_evaluator, run_evaluator_text
from src.agents.generator import run_generator
from src.agents.query_rewriter import run_rewriter
from src.agents.retriever import run_retriever
from src.orchestration.state import AgentState
from src.retrieval.retriever_fn import rerank_passages

MAX_ITERS = 2  # Allow for repair loops
TOP_K = 20      # High pressure retrieval as requested


def node_rewrite(s: AgentState) -> AgentState:
    s["rewritten_query"] = run_rewriter(s["question"], s.get("eval_raw"))
    s["iteration"] = s.get("iteration", 0) + 1
    return s


def node_retrieve(s: AgentState) -> AgentState:
    candidates = s.get("candidates")
    k = s.get("k", TOP_K)
    if candidates:
        s["docs"] = rerank_passages(s["rewritten_query"], candidates, k=max(k, 2))
    else:
        from src.retrieval.retriever_fn import dense_topk
        s["docs"] = dense_topk(s["rewritten_query"], k=max(k, 2))

    # For Attention Blindness experiment: Candidate A is docs[0], Candidate B is docs[1]
    if len(s["docs"]) >= 2:
        s["candidate_a"] = s["docs"][0]
        s["candidate_b"] = s["docs"][1]
    else:
        s["candidate_a"] = s["docs"][0] if s["docs"] else "N/A"
        s["candidate_b"] = "N/A"

    if s["mode"] in {"fp16", "int4", "noise"}:
        # Which candidate enters the judge as cache vs raw text. Default 'a'
        # (top-ranked doc cached). 'b' is the swap control: if the bias follows
        # the *cached* candidate, swapping must move decisions the other way.
        cached = s.get("cache_candidate", "a")
        cached_text = s["candidate_a"] if cached == "a" else s["candidate_b"]
        slice_, meta = run_retriever(s["rewritten_query"], [cached_text])
        s["doc_slice"] = slice_
        s["doc_start"] = meta.get("doc_start", 0)
    else:
        s["doc_slice"] = None
    return s


def node_evaluate(s: AgentState) -> AgentState:
    mode = s.get("mode", "text")
    import time
    t0 = time.perf_counter()
    
    if mode == "text":
        # In text mode, we just pass both candidates
        r = run_evaluator_text(s["rewritten_query"], [s["candidate_a"], s["candidate_b"]])
    else:
        # Cross-Candidate Interaction: Cache(cached) + Text(other)
        from src.agents.evaluator import run_evaluator_cross
        cached = s.get("cache_candidate", "a")
        text_candidate = s["candidate_b"] if cached == "a" else s["candidate_a"]
        r = run_evaluator_cross(
            s["rewritten_query"],
            s["doc_slice"],
            text_candidate,
            mode=mode,
            old_offset=s.get("doc_start", 0),
            blocksize=s.get("blocksize", 64),
            rescue_target=s.get("rescue_target", "kv"),
            rescue_layers=s.get("rescue_layers"),
        )

    t1 = time.perf_counter()
    s["latency_ttft"] = t1 - t0 # Approximate TTFT as total eval time for now
    s["eval_decision"] = r["decision"]
    s["eval_raw"] = r["raw"]
    s["decision_probs"] = r.get("decision_probs")
    
    # Calculate SC (Selection Consistency) - Simplified: 1.0 if YES, 0.0 if NO
    s["sc_consistency"] = 1.0 if r["decision"] == "YES" else 0.0
    return s


def route_after_eval(s: AgentState) -> str:
    max_iters = s.get("max_iters", MAX_ITERS)
    if s["eval_decision"] == "YES":
        return "generate"
    if s.get("iteration", 0) >= max_iters:
        return "generate"   # fail-soft: generate from whatever docs we have
    return "rewrite"


def node_generate(s: AgentState) -> AgentState:
    s["answer"] = run_generator(s["question"], s["docs"])
    return s


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("rewrite", node_rewrite)
    g.add_node("retrieve", node_retrieve)
    g.add_node("evaluate", node_evaluate)
    g.add_node("generate", node_generate)
    g.set_entry_point("rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "evaluate")
    g.add_conditional_edges(
        "evaluate",
        route_after_eval,
        {"generate": "generate", "rewrite": "rewrite"},
    )
    g.add_edge("generate", END)
    return g.compile()
