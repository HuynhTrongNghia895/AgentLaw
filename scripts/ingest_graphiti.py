"""Nạp KG pháp lý (P5) vào Graphiti (P6) — ingest DETERMINISTIC, không LLM.

Vì sao không dùng `add_episode` cho toàn bộ?
  `add_episode` gọi LLM để trích xuất entity/edge từ text -> chậm, tốn
  token, và kết quả KHÔNG deterministic (mỗi lần chạy ra entity khác).
  Trong khi đó, KG pháp lý P5 đã có sẵn node/cạnh đã verify, có tầng
  đúng (Article/Clause/Point/Annex) và quan hệ AMENDS/REPEALS/GUIDES đã
  trỏ đúng tầng.

  -> Nạp thẳng node/cạnh vào Graphiti (embedding BGE-M3 local, không LLM):
     nhanh, deterministic, kiểm định được, tái lập được.
  -> Phần LLM (`add_episode`) chỉ dành cho văn bản MỚI chưa có trong KG
     (xem `GraphitiBridge.sync_episode`).

Dùng:
    python scripts/ingest_graphiti.py --verify-only
    python scripts/ingest_graphiti.py --sync-legal --dry-run
    python scripts/ingest_graphiti.py --sync-legal
    python scripts/ingest_graphiti.py [--clear] [--limit N]

--sync-legal chỉ sửa cạnh pháp lý của Graphiti trong một transaction; không
đụng KG gốc, Entity, cạnh HAS_* hoặc gọi model. Chỉ chạy khi đã dừng backend,
đã backup và kiểm tra dry-run; nếu snapshot không khớp, từ chối thay đổi.

Kết quả ghi: data/logs/graphiti_ingest.log + báo cáo trên stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (
    PROJECT_ROOT / "src",
    PROJECT_ROOT / "src" / "utils",
    PROJECT_ROOT / "src" / "retrieval",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dotenv import load_dotenv  # noqa: E402

if (PROJECT_ROOT / ".env").exists():
    load_dotenv(PROJECT_ROOT / ".env")

# Node nào -> label của graphiti. Giữ nguyên tên tầng pháp lý để search
# hiểu ngữ nghĩa (không phải "Generic").
LABEL_MAP = {
    "Document": "LegalDocument",
    "Article": "LegalArticle",
    "Clause": "LegalClause",
    "Point": "LegalPoint",
    "Annex": "LegalAnnex",
    "Chapter": "LegalChapter",
    "Section": "LegalSection",
    "Part": "LegalPart",
}

# Quan hệ pháp lý -> tên edge của graphiti.
REL_MAP = {
    "AMENDS": "AMENDS",
    "REPEALS": "REPEALS",
    "GUIDES": "GUIDES",
    "REPLACES": "REPLACES",
    "HAS_ARTICLE": "HAS_ARTICLE",
    "HAS_CLAUSE": "HAS_CLAUSE",
    "HAS_POINT": "HAS_POINT",
    "HAS_ANNEX": "HAS_ANNEX",
    "HAS_SECTION": "HAS_SECTION",
    "HAS_CHAPTER": "HAS_CHAPTER",
}

EXTRA_METADATA = ("relation_id", "detail_level", "detail_source_clause", "detail_operation_id", "effective_date_source")
LEGAL_METADATA = ("relation_effective_date", "clauses", "source_reference", *EXTRA_METADATA)
LEGAL_RELATIONS = {"AMENDS", "REPEALS", "GUIDES", "REPLACES"}
MAX_TEXT_CHARS = 2000
NODE_LABELS = list(LABEL_MAP)


def fetch_nodes(driver: Any) -> list[dict[str, Any]]:
    """Lấy toàn bộ node KG pháp lý."""
    label_clause = " OR ".join(f"n:{lab}" for lab in NODE_LABELS)
    query = f"""
    MATCH (n) WHERE ({label_clause})
      AND n.kind4tier = true
    RETURN n.uuid AS uuid, n.name AS name, n.id AS id,
           n.text AS text, n.title AS title,
           labels(n) AS labels,
           n.so_hieu AS so_hieu,
           n.effective_date AS effective_date,
           n.dieu AS dieu, n.khoan AS khoan, n.diem AS diem,
           n.phu_luc AS phu_luc,
           n.nhom_pl AS nhom_pl
    """
    out: list[dict[str, Any]] = []
    with driver.session(database="neo4j") as session:
        for rec in session.run(query):
            labels = [l for l in rec["labels"] if l in LABEL_MAP]
            if not labels:
                continue
            text = rec["text"] or ""
            summary = (rec["title"] or "").strip()
            if not summary and text:
                summary = text[:300].strip()
            out.append({
                "uuid": rec["uuid"],
                "name": rec["name"],
                "labels": [LABEL_MAP[l] for l in labels],
                "summary": summary,
                "text": text[:MAX_TEXT_CHARS],
                "so_hieu": rec["so_hieu"],
                "effective_date": rec["effective_date"],
                "dieu": rec["dieu"],
                "khoan": rec["khoan"],
                "diem": rec["diem"],
                "phu_luc": rec["phu_luc"],
                "nhom_pl": rec["nhom_pl"],
                "kg_id": rec["id"],
            })
    return out


def fetch_edges(driver: Any) -> list[dict[str, Any]]:
    """Lấy cạnh quan hệ pháp lý (chỉ cạnh có ý nghĩa pháp lý)."""
    rel_list = ", ".join(f"'{k}'" for k in REL_MAP)
    query = f"""
    MATCH (a)-[r]->(b)
    WHERE type(r) IN [{rel_list}]
      AND a.uuid IS NOT NULL AND b.uuid IS NOT NULL
      AND a.kind4tier = true AND b.kind4tier = true
    RETURN a.uuid AS src, b.uuid AS dst, type(r) AS rel,
           r.relation_effective_date AS eff,
           r.clauses AS clauses,
           r.source_reference AS ref,
           r.relation_id AS relation_id, r.detail_level AS detail_level,
           r.detail_source_clause AS detail_source_clause,
           r.detail_operation_id AS detail_operation_id,
           r.effective_date_source AS effective_date_source
    """
    out: list[dict[str, Any]] = []
    with driver.session(database="neo4j") as session:
        for rec in session.run(query):
            out.append({
                "source_uuid": rec["src"],
                "target_uuid": rec["dst"],
                "rel": rec["rel"],
                "eff": rec["eff"],
                "clauses": rec["clauses"],
                "ref": rec["ref"],
                **{k: rec[k] for k in EXTRA_METADATA},
            })
    return out


def build_nodes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chuyển node KG -> spec cho GraphitiBridge."""
    out = []
    for r in rows:
        attrs = {k: v for k, v in (
            ("kg_id", r["kg_id"]),
            ("so_hieu", r["so_hieu"]),
            ("effective_date", r["effective_date"]),
            ("dieu", r["dieu"]),
            ("khoan", r["khoan"]),
            ("diem", r["diem"]),
            ("phu_luc", r["phu_luc"]),
            ("nhom_pl", r["nhom_pl"]),
            ("text", r["text"]),
        ) if v not in (None, "", [])}
        out.append({
            "uuid": r["uuid"],
            "name": r["name"],
            "labels": r["labels"],
            "summary": r["summary"],
            "attributes": attrs,
        })
    return out


def build_edges(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chuyển cạnh KG -> spec cho GraphitiBridge."""
    out = []
    for r in rows:
        fact = f"{r['rel']}"
        if r.get("clauses"):
            fact += f" ({r['clauses']})"
        out.append({
            # uuid ổn định để nạp lại không sinh trùng.
            "uuid": _edge_uuid(r),
            "name": r["rel"],
            "fact": fact,
            "source_uuid": r["source_uuid"],
            "target_uuid": r["target_uuid"],
            "attributes": {
                k: v for k, v in (
                    ("relation_effective_date", r.get("eff")),
                    ("clauses", r.get("clauses")),
                    ("source_reference", r.get("ref")),
                    *((k, r.get(k)) for k in EXTRA_METADATA),
                ) if v is not None and (r["rel"] in LEGAL_RELATIONS or v != "")
            },
        })
    if len({e["uuid"] for e in out}) != len(out):
        raise ValueError("duplicate canonical edge identity; refusing ingestion")
    return out


def _edge_uuid(r: dict[str, Any], i: int = 0) -> str:
    """UUID 32-hex ổn định cho cạnh (tính từ nội dung cạnh)."""
    import hashlib

    if r["rel"] not in LEGAL_RELATIONS:
        # Keep structural mirror IDs compatible with the existing snapshot.
        key = f"{r['source_uuid']}|{r['target_uuid']}|{r['rel']}|{r.get('eff') or ''}"
        return hashlib.md5(key.encode("utf-8")).hexdigest()
    key = json.dumps([r["source_uuid"], r["target_uuid"], r["rel"],
                      r.get("eff"), r.get("clauses"), r.get("ref"),
                      *(r.get(k) for k in EXTRA_METADATA)],
                     ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.md5(key.encode("utf-8")).hexdigest()


def read_mirror(tx: Any, group: str, *, include_embeddings: bool = False) -> tuple[list[dict], list[dict]]:
    nodes = [dict(r) for r in tx.run(
        "MATCH (n:Entity {group_id:$gid}) RETURN n.uuid AS uuid, n.kg_id AS kg_id, "
        "labels(n) AS labels, n.kind4tier AS canonical_node, n.so_hieu AS so_hieu, "
        "n.dieu AS dieu, n.khoan AS khoan, n.diem AS diem, n.phu_luc AS phu_luc, "
        "n.effective_date AS effective_date", gid=group)]
    # Avoid transferring ~5,500 x 1,024 floats during every verification.
    keys = ("uuid", "name", "fact", "source_uuid", "target_uuid", "group_id", "episodes",
            "valid_at", "created_at", "invalid_at", "expired_at", *LEGAL_METADATA)
    projection = ",".join(f".{k}" for k in keys)
    if include_embeddings:
        projection += ",fact_embedding: CASE WHEN r.name IN $legal THEN r.fact_embedding ELSE null END"
    edges = [dict(r) for r in tx.run(
        "MATCH (a)-[r:RELATES_TO {group_id:$gid}]->(b) "
        f"RETURN a.uuid AS source_uuid,b.uuid AS target_uuid,r{{{projection}}} AS props, "
        "a.group_id AS source_group,b.group_id AS target_group", gid=group,
        legal=sorted(LEGAL_RELATIONS))]
    return nodes, edges


def compare_mirror(group: str, nodes: list[dict], edges: list[dict],
                   actual_nodes: list[dict], actual_edges: list[dict]) -> dict:
    """Compare actual endpoints and metadata, not merely counts."""
    expected_nodes = {n["uuid"]: n for n in nodes}
    expected = {e["uuid"]: e for e in edges}
    seen = set()
    mismatched = []
    extra = []
    for row in actual_edges:
        props = row["props"]
        uid = props.get("uuid")
        spec = expected.get(uid)
        if uid in seen or spec is None:
            extra.append(uid)
        elif (row["source_uuid"] != spec["source_uuid"] or row["target_uuid"] != spec["target_uuid"]
              or row["source_group"] != group or row["target_group"] != group
              or props.get("source_uuid") != spec["source_uuid"] or props.get("target_uuid") != spec["target_uuid"]
              or props.get("name") != spec["name"] or props.get("fact") != spec["fact"]
              or any(props.get(k) != spec["attributes"].get(k) for k in
                     LEGAL_METADATA)):
            mismatched.append(uid)
        seen.add(uid)
    missing = sorted(set(expected) - seen)
    scope_fields = ("kg_id", "so_hieu", "dieu", "khoan", "diem", "phu_luc", "effective_date")
    def same_node(row):
        spec = expected_nodes.get(row["uuid"])
        return (spec is not None and not row.get("canonical_node")
                and {"Entity", *spec["labels"]}.issubset(row.get("labels") or [])
                and all(str(row.get(k) or "") == str(spec["attributes"].get(k) or "") for k in scope_fields))
    nodes_ok = (len(actual_nodes) == len(expected_nodes) == len(nodes)
                and {n["uuid"] for n in actual_nodes} == set(expected_nodes)
                and all(same_node(row) for row in actual_nodes))
    legal_expected = [e for e in edges if e["name"] in LEGAL_RELATIONS]
    legal_actual = [r for r in actual_edges if r["props"].get("name") in LEGAL_RELATIONS]
    point_uuids = {n["uuid"] for n in nodes if "LegalPoint" in n["labels"]}
    return {"ok": nodes_ok and not (missing or extra or mismatched),
            "legal_expected":len(legal_expected), "legal_actual":len(legal_actual),
            "expected_point_targets":sum(e["target_uuid"] in point_uuids for e in legal_expected),
            "actual_point_targets":sum(e["target_uuid"] in point_uuids for e in legal_actual),
            "nodes_ok": nodes_ok, "expected_nodes":len(nodes), "actual_nodes":len(actual_nodes),
            "expected_edges":len(edges), "actual_edges":len(actual_edges),
            "missing_count":len(missing), "extra_count":len(extra), "mismatch_count":len(mismatched),
            "missing_sample":missing[:10], "extra_sample":extra[:10], "mismatch_sample":mismatched[:10]}


def verify_mirror(driver: Any, group: str, nodes: list[dict], edges: list[dict]) -> dict:
    with driver.session(database="neo4j") as session:
        return compare_mirror(group, nodes, edges, *read_mirror(session, group))


def plan_legal_sync(group: str, nodes: list[dict], edges: list[dict],
                    actual_nodes: list[dict], actual_edges: list[dict]) -> list[dict]:
    """Only repair a deterministic mirror with an unambiguous old legal edge.

    Reuse its vector only when fact text is unchanged. Never absorb episode
    edges or invent missing relation metadata. Structural edges stay untouched.
    """
    structural = [e for e in edges if e["name"] not in LEGAL_RELATIONS]
    old_structural = [r for r in actual_edges if r["props"].get("name") not in LEGAL_RELATIONS]
    if not compare_mirror(group, nodes, structural, actual_nodes, old_structural)["ok"]:
        raise ValueError("node or structural mirror mismatch; refusing scoped sync")
    by_node = {n["uuid"]:n["attributes"] for n in nodes}
    old = [r for r in actual_edges if r["props"].get("name") in LEGAL_RELATIONS]
    legal = [e for e in edges if e["name"] in LEGAL_RELATIONS]
    if len(old) != len(legal) or len({r["props"].get("uuid") for r in old}) != len(old):
        raise ValueError("legal edge count/identity mismatch; refusing scoped sync")
    used = set()
    updates = []
    for spec in legal:
        attrs = spec["attributes"]
        src = by_node[spec["source_uuid"]]
        def compatible(row):
            p = row["props"]
            old_src = by_node.get(row["source_uuid"], {})
            # A stale Article may correspond to a canonical descendant;
            # never merge two unrelated source provisions or change a target.
            same_source = row["source_uuid"] == spec["source_uuid"]
            ancestor = (bool(src.get("so_hieu") and src.get("dieu"))
                        and old_src.get("so_hieu") == src.get("so_hieu")
                        and str(old_src.get("dieu")) == str(src.get("dieu"))
                        and not old_src.get("khoan") and bool(src.get("khoan")))
            return (row["source_group"] == row["target_group"] == group
                    and p.get("source_uuid") == row["source_uuid"] and p.get("target_uuid") == row["target_uuid"]
                    and (not p.get("relation_id") or p["relation_id"] == attrs.get("relation_id"))
                    and (same_source or ancestor) and row["target_uuid"] == spec["target_uuid"]
                    and p.get("name") == spec["name"] and p.get("fact") == spec["fact"]
                    and all((p.get(k) or "") == (attrs.get(k) or "") for k in
                            ("relation_effective_date", "clauses", "source_reference")))
        matches = [r for r in old if compatible(r)]
        if len(matches) != 1 or matches[0]["props"].get("uuid") in used:
            raise ValueError(f"ambiguous or missing old legal edge: {spec['uuid']}")
        row = matches[0]; props = row["props"]; old_id = props.get("uuid")
        if not old_id or props.get("episodes") or props.get("invalid_at") or props.get("expired_at"):
            raise ValueError("non-deterministic or invalidated edge; refusing scoped sync")
        vector = props.get("fact_embedding")
        if not vector or len(vector) != 1024:
            raise ValueError("missing/incompatible existing fact embedding; refusing scoped sync")
        used.add(old_id)
        new_props = {**attrs, "uuid":spec["uuid"], "name":spec["name"], "fact":spec["fact"],
                     "group_id":group, "source_uuid":spec["source_uuid"], "target_uuid":spec["target_uuid"],
                     "fact_embedding":vector, "episodes":[]}
        for k in ("created_at", "valid_at"):
            if props.get(k) is not None:
                new_props[k] = props[k]
        updates.append({"old_uuid":old_id, "old_source_uuid":row["source_uuid"],
                        "source_uuid":spec["source_uuid"],
                        "target_uuid":spec["target_uuid"], "props":new_props})
    if len(used) != len(old):
        raise ValueError("unmatched legal edges")
    return updates


def sync_legal(driver: Any, group: str, nodes: list[dict], edges: list[dict], *, dry_run: bool) -> dict:
    def work(tx):
        actual_nodes, actual_edges = read_mirror(tx, group, include_embeddings=True)
        before = compare_mirror(group, nodes, edges, actual_nodes, actual_edges)
        if before["ok"]:
            return {**before, "changed":0, "dry_run":dry_run}
        updates = plan_legal_sync(group, nodes, edges, actual_nodes, actual_edges)
        endpoint_changes = sum(u["old_source_uuid"] != u["source_uuid"] for u in updates)
        if dry_run:
            return {**before, "sync_eligible":True, "planned_legal_edges":len(updates),
                    "source_endpoint_changes":endpoint_changes, "dry_run":True}
        # Both delete and create occur in the same transaction. A post-check
        # failure raises and rolls back the whole transaction.
        deleted = tx.run(
            "UNWIND $ids AS uid MATCH (a:Entity {group_id:$gid})-[r:RELATES_TO {group_id:$gid,uuid:uid}]->(b:Entity {group_id:$gid}) "
            "WHERE r.name IN $legal AND coalesce(a.kind4tier,false)=false AND coalesce(b.kind4tier,false)=false "
            "DELETE r RETURN count(*) AS n",
            ids=[u["old_uuid"] for u in updates], gid=group, legal=sorted(LEGAL_RELATIONS)).single()["n"]
        if deleted != len(updates):
            raise RuntimeError("unexpected deleted edge count")
        written = tx.run(
            "UNWIND $rows AS row MATCH (a:Entity {group_id:$gid,uuid:row.source_uuid}) "
            "MATCH (b:Entity {group_id:$gid,uuid:row.target_uuid}) "
            "WHERE coalesce(a.kind4tier,false)=false AND coalesce(b.kind4tier,false)=false "
            "CREATE (a)-[r:RELATES_TO]->(b) SET r = row.props RETURN count(*) AS n",
            rows=updates, gid=group).single()["n"]
        if written != len(updates):
            raise RuntimeError("unexpected written edge count")
        after = compare_mirror(group, nodes, edges, *read_mirror(tx, group))
        if not after["ok"]:
            raise RuntimeError(f"mirror verification failed; transaction rolled back: {after}")
        return {**after, "changed":written, "source_endpoint_changes":endpoint_changes, "dry_run":False}
    with driver.session(database="neo4j") as session:
        return session.execute_read(work) if dry_run else session.execute_write(work)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clear", action="store_true",
                    help="Xoá group graphiti cũ trước khi nạp lại.")
    ap.add_argument("--limit", type=int, default=0,
                    help="Giới hạn số node (debug). 0 = tất cả.")
    ap.add_argument("--verify-only", action="store_true", help="Read-only: compare current Graphiti group with canonical KG.")
    ap.add_argument("--sync-legal", action="store_true", help="Repair legal edges atomically, preserving nodes and structural edges.")
    ap.add_argument("--dry-run", action="store_true", help="Validate scoped sync without writing.")
    args = ap.parse_args()
    if args.limit < 0 or (args.limit and (args.clear or args.verify_only or args.sync_legal)):
        ap.error("--limit must be nonnegative and cannot be combined with --clear/--verify-only/--sync-legal")
    if args.clear and args.verify_only:
        ap.error("--clear and --verify-only are mutually exclusive")
    if (args.sync_legal and (args.clear or args.verify_only)) or (args.dry_run and not args.sync_legal):
        ap.error("--sync-legal is separate from --clear/--verify-only; --dry-run requires --sync-legal")
    GROUP_ID = os.getenv("GRAPHITI_GROUP_ID", "agentlaw-p6")

    from neo4j import GraphDatabase

    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USERNAME", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "")
    driver = GraphDatabase.driver(uri, auth=(user, password))

    print("=== Lấy dữ liệu từ KG pháp lý ===", flush=True)
    node_rows = fetch_nodes(driver)
    edge_rows = fetch_edges(driver)
    print(f"  node: {len(node_rows)} | cạnh: {len(edge_rows)}", flush=True)

    if args.limit:
        node_rows = node_rows[:args.limit]
        keep = {n["uuid"] for n in node_rows}
        edge_rows = [
            e for e in edge_rows
            if e["source_uuid"] in keep and e["target_uuid"] in keep
        ]

    nodes, edges = build_nodes(node_rows), build_edges(edge_rows)
    node_uuids = {n["uuid"] for n in nodes}
    if (not nodes or not edges or len(node_uuids) != len(nodes) or None in node_uuids or "" in node_uuids
            or any(e["source_uuid"] not in node_uuids or e["target_uuid"] not in node_uuids for e in edges)):
        driver.close()
        raise RuntimeError("invalid canonical snapshot")
    if args.sync_legal:
        try:
            result = sync_legal(driver, GROUP_ID, nodes, edges, dry_run=args.dry_run)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        finally:
            driver.close()
    before = verify_mirror(driver, GROUP_ID, nodes, edges)
    print(json.dumps(before, ensure_ascii=False, indent=2))
    if args.verify_only or before["ok"]:
        driver.close()
        return 0 if before["ok"] else 1
    if (before["actual_nodes"] or before["actual_edges"]) and not args.clear:
        driver.close()
        print("Existing group differs; use --sync-legal --dry-run or --verify-only; full --clear requires backup.")
        return 1
    from agents.GraphitiBridge import GraphitiBridge
    bridge = GraphitiBridge(group_id=GROUP_ID, use_llm=False)
    print("=== Trạng thái P6 ===", flush=True)
    for k, v in bridge.status().items():
        print(f"  {k}: {v}", flush=True)

    if args.clear:
        if not bridge.available():
            driver.close()
            raise RuntimeError("Graphiti unavailable; refusing clear")
        n = bridge.clear_group()
        empty = verify_mirror(driver, GROUP_ID, nodes, edges)
        if empty["actual_nodes"] or empty["actual_edges"]:
            driver.close()
            raise RuntimeError("Graphiti group not empty after clear")
        print(f"=== Đã xoá {n} node cũ của group '{GROUP_ID}' ===", flush=True)

    print("=== Ingest (deterministic, không LLM) ===", flush=True)
    started = time.perf_counter()
    report = bridge.ingest_deterministic(
        nodes, edges,
    )
    report.duration_seconds = time.perf_counter() - started
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    if report.errors:
        print("\n--- 10 lỗi đầu ---")
        for e in report.errors[:10]:
            print("  ", e[:200])
    after = verify_mirror(driver, GROUP_ID, nodes, edges)
    driver.close()
    print(json.dumps(after, ensure_ascii=False, indent=2))
    return 0 if not report.errors and after["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
