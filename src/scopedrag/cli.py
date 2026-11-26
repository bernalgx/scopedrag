from __future__ import annotations

import argparse
import json
import sys

from .embeddings import chat
from .pipeline import index_folder, retrieve
from .store import ScopedStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scopedrag", description="Scope-filtered local RAG")
    parser.add_argument("--store", default=".scopedrag", help="vector store directory")
    parser.add_argument("--scope", required=True, help="scope name, e.g. a project id")
    parser.add_argument("--online", action="store_true", help="use Ollama embeddings instead of the offline test hash")
    sub = parser.add_subparsers(dest="command", required=True)
    p_index = sub.add_parser("index", help="index a folder")
    p_index.add_argument("folder")
    p_query = sub.add_parser("query", help="retrieve context for a question")
    p_query.add_argument("question")
    p_query.add_argument("--answer", action="store_true", help="also ask the local chat model")
    args = parser.parse_args(argv)

    store = ScopedStore(args.store)
    scope = {"project_id": args.scope}
    offline = not args.online
    if args.command == "index":
        print(json.dumps(index_folder(args.folder, store, scope, offline=offline)))
        return 0
    result = retrieve(store, args.question, scope, offline=offline)
    for hit in result["hits"]:
        print(f"{hit['source_path']}:{hit['start_line']}-{hit['end_line']}  d={hit['distance']:.3f}")
    if args.answer:
        prompt = (
            "Answer the question using only the supplied context. If the context does not "
            f"contain the answer, say so.\n\nQUESTION:\n{args.question}\n\nCONTEXT:\n{result['context']}"
        )
        print(chat(prompt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
