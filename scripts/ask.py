"""CLI using the same request pipeline as the HTTP API."""
from __future__ import annotations
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def main() -> int:
    parser = argparse.ArgumentParser(description="Hỏi pháp luật LexAsk")
    parser.add_argument("question", nargs="+")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--evidence", action="store_true")
    args = parser.parse_args()
    if args.trace:
        os.environ["AGENTLAW_RUNTIME_TRACE"] = "1"
    from api_server import ChatRequest, chat_endpoint
    response = asyncio.run(chat_endpoint(ChatRequest(message=" ".join(args.question))))
    payload = json.loads(response.body)
    message = payload["message"]
    print(message.get("content", ""))
    if args.evidence:
        print(json.dumps(message.get("citations", []), ensure_ascii=False, indent=2))
    if args.trace:
        print(json.dumps(payload.get("runtimeTrace", {}), ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
