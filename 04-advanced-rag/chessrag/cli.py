"""Command-line UI.

    python -m chessrag.cli ask "How do I win the Lucena position?"
    python -m chessrag.cli search "knight attacks two pieces" --category tactic
    python -m chessrag.cli chat
    python -m chessrag.cli stats
"""

from __future__ import annotations

import argparse
import sys

from .documents import CATEGORIES, LEVELS
from .rag import build_pipeline
from .retrieval import RetrievalOptions


def _print_hits(hits) -> None:
    if not hits:
        print("  (no documents above the similarity threshold)")
    for n, h in enumerate(hits, start=1):
        print(f"  [{n}] {h.score:.3f}  {h.title}  ({h.category}, {h.level}, chunk {h.chunk_index})")


def _stream_answer(pipeline, question, history, args) -> str:
    hits, tokens = pipeline.stream(
        question, history, use_rag=not args.no_rag,
        category=args.category, level=args.level, top_k=args.top_k,
    )
    if not args.no_rag:
        print("Retrieved:")
        _print_hits(hits)
        print()
    parts = []
    for token in tokens:
        parts.append(token)
        sys.stdout.write(token)
        sys.stdout.flush()
    print("\n")
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(prog="chessrag", description="ChessMentor RAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_search_opts(p):
        p.add_argument("--category", choices=sorted(CATEGORIES))
        p.add_argument("--level", choices=sorted(LEVELS))
        p.add_argument("--top-k", type=int, default=None)
        p.add_argument("--baseline", action="store_true", help="use the plain vector search from Module 3")

    p_ask = sub.add_parser("ask", help="answer one question")
    p_ask.add_argument("question")
    p_ask.add_argument("--no-rag", action="store_true", help="ask the LLM without the knowledge base (for comparison)")
    add_search_opts(p_ask)

    p_search = sub.add_parser("search", help="vector search only, no LLM")
    p_search.add_argument("query")
    p_search.add_argument("--after", metavar="QUESTION", help="previous question of the chat, to test follow-ups")
    add_search_opts(p_search)

    p_chat = sub.add_parser("chat", help="interactive chat with history")
    p_chat.add_argument("--no-rag", action="store_true")
    add_search_opts(p_chat)

    sub.add_parser("stats", help="show what is stored in the vector DB")

    args = parser.parse_args()
    pipeline = build_pipeline(options=RetrievalOptions() if getattr(args, "baseline", False) else None)

    if args.command == "stats":
        print(pipeline.store.stats())
    elif args.command == "search":
        history = [{"role": "user", "content": args.after}] if args.after else None
        hits = pipeline.retrieve(args.query, history, category=args.category, level=args.level, top_k=args.top_k, min_score=0.0)
        _print_hits(hits)
        for n, h in enumerate(hits, start=1):
            print(f"\n--- [{n}] {h.doc_id} ---\n{h.content}")
    elif args.command == "ask":
        _stream_answer(pipeline, args.question, None, args)
    elif args.command == "chat":
        history: list[dict] = []
        print("ChessMentor chat. Empty line or Ctrl+C to quit.\n")
        try:
            while question := input("You: ").strip():
                answer = _stream_answer(pipeline, question, history, args)
                history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        except (KeyboardInterrupt, EOFError):
            print()


if __name__ == "__main__":
    main()
