"""Sequential AgentLaw API benchmark; records metadata-only runtime traces."""
from __future__ import annotations
import argparse, csv, json, time
from pathlib import Path
from urllib.request import Request, urlopen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--scenarios", default="scripts/benchmark_scenarios.json")
    ap.add_argument("--out-dir", default="data/logs/benchmark")
    ap.add_argument("--trace-header", action="store_true", help="require runtimeTrace in API response")
    args = ap.parse_args()
    scenarios = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    jsonl = out / "runtime.jsonl"
    with jsonl.open("w", encoding="utf-8") as jf:
        for case in scenarios:
            payload = {"message": case["message"]}
            if case.get("userAnswer"):
                payload["userAnswer"] = case["userAnswer"]
            if case.get("plannerState"):
                payload["plannerState"] = case["plannerState"]
            if case.get("resumeFrom"):
                first = {"message": case["resumeFrom"]}
                first_req = Request(args.base_url.rstrip("/") + "/api/chat",
                                    data=json.dumps(first, ensure_ascii=False).encode(),
                                    headers={"Content-Type": "application/json"}, method="POST")
                with urlopen(first_req, timeout=300) as first_resp:
                    first_payload = json.loads(first_resp.read().decode("utf-8"))
                payload["plannerState"] = first_payload.get("plannerState")
                payload["conversationContext"] = first_payload.get("conversationContext", "")
            started = time.perf_counter()
            req = Request(args.base_url.rstrip("/") + "/api/chat",
                          data=json.dumps(payload, ensure_ascii=False).encode(),
                          headers={"Content-Type": "application/json"}, method="POST")
            status = "ok"; response = {}
            try:
                with urlopen(req, timeout=300) as resp:
                    response = json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                status = type(exc).__name__
            total_ms = int((time.perf_counter() - started) * 1000)
            trace = response.get("runtimeTrace") or {}
            if args.trace_header and not trace:
                status = "missing_runtime_trace"
            events = trace.get("events") or []
            row = {"scenario": case.get("id", ""), "status": status,
                   "total_ms_client": total_ms,
                   "total_ms_server": trace.get("total_ms"),
                   "llm_calls": sum(e.get("kind") == "llm_provider" for e in events),
                   "llm_retries": sum(e.get("kind") == "llm_retry" for e in events),
                   "reranker_calls": sum(e.get("kind") == "reranker" for e in events),
                   "neo4j_queries": sum(e.get("kind") == "neo4j_query" for e in events),
                   "web_runs": sum(e.get("kind") == "web_run" for e in events)}
            rows.append(row)
            jf.write(json.dumps({"scenario": case, "summary": row, "runtimeTrace": trace}, ensure_ascii=False) + "\n")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["scenario"])
        writer.writeheader(); writer.writerows(rows)
    print(f"Wrote {jsonl} and {out / 'summary.csv'}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
