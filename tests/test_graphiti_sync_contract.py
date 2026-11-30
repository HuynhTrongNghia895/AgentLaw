"""G1 offline tests: pure migration plan + fake transaction/SDK, no database writes.
All documents and relations here are synthetic fixtures.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock
import importlib
import importlib.util
import sys

import pytest

from scripts import ingest_graphiti as ingest
from agents.LegalRetrieval import LegalRetrievalAgent
from agents.Orchestrator import Orchestrator
from graph.Neo4jClient import Neo4jClient

GROUP = "fixture-graphiti"


def node(uid, document, article, clause=None, point=None):
    level = "Point" if point else "Clause" if clause else "Article"
    return {"uuid": uid, "labels": ["Legal" + level], "attributes": {
        "kg_id": uid, "so_hieu": document, "dieu": article,
        **({"khoan": clause} if clause else {}), **({"diem": point} if point else {}),
        "effective_date": "2025-01-01"}}


def actual_node(spec):
    return {"uuid": spec["uuid"], "labels": ["Entity", *spec["labels"]],
            **spec["attributes"]}


def actual_edge(spec, *, old_source=None, old_id=None, legacy=False):
    source = old_source or spec["source_uuid"]
    attrs = dict(spec["attributes"])
    if legacy:
        attrs = {k: v for k, v in attrs.items() if k not in ingest.EXTRA_METADATA and v != ""}
    props = {**attrs, "uuid": old_id or spec["uuid"], "name": spec["name"],
             "fact": spec["fact"], "source_uuid": source, "target_uuid": spec["target_uuid"],
             "group_id": GROUP, "fact_embedding": [0.01] * 1024, "episodes": [],
             "valid_at": "2026-11-07T12:00:00Z", "created_at": "2026-11-07T12:00:00Z"}
    return {"source_uuid": source, "target_uuid": spec["target_uuid"],
            "source_group": GROUP, "target_group": GROUP, "props": props}


@pytest.fixture
def snapshot():
    nodes = [node("source-article", "SOURCE", "1"), node("source-clause", "SOURCE", "1", "1"),
             node("target-point", "TARGET", "2", "3", "a"), node("sibling-point", "TARGET", "2", "3", "b")]
    legal_row = {"source_uuid": "source-clause", "target_uuid": "target-point", "rel": "AMENDS",
                 "eff": "2025-07-01", "clauses": "điểm a khoản 3", "ref": "Fixture source",
                 "relation_id": "REL-1", "detail_level": "clause", "detail_source_clause": "1",
                 "detail_operation_id": "OP-1", "effective_date_source": "fixture"}
    edges = ingest.build_edges([legal_row, {"source_uuid": "source-article", "target_uuid": "source-clause", "rel": "HAS_CLAUSE"}])
    old_nodes = [actual_node(n) for n in nodes]
    old_edges = [actual_edge(edges[0], old_source="source-article", old_id="legacy-edge", legacy=True), actual_edge(edges[1])]
    return nodes, edges, old_nodes, old_edges, legal_row


def test_build_preserves_point_and_complete_legal_metadata(snapshot):
    _, edges, _, _, row = snapshot
    edge = edges[0]
    assert (edge["source_uuid"], edge["target_uuid"]) == ("source-clause", "target-point")
    assert edge["attributes"]["relation_effective_date"] == row["eff"]
    assert edge["attributes"]["source_reference"] == row["ref"]
    assert all(edge["attributes"][k] == row[k] for k in ingest.EXTRA_METADATA)
    assert "valid_at" not in edge["attributes"]


def test_edge_identity_stable_and_sensitive_to_scope(snapshot):
    _, _, _, _, row = snapshot
    assert ingest._edge_uuid(row, 0) == ingest._edge_uuid(row, 100)
    for field in ("clauses", "ref", "relation_id", "detail_operation_id", "target_uuid", "source_uuid", "eff"):
        assert ingest._edge_uuid(row) != ingest._edge_uuid({**row, field: "different"})
    with pytest.raises(ValueError, match="duplicate"):
        ingest.build_edges([row, row])


def test_plan_repairs_stale_source_without_reembedding(snapshot):
    nodes, edges, old_nodes, old_edges, _ = snapshot
    before = ingest.compare_mirror(GROUP, nodes, edges, old_nodes, old_edges)
    assert not before["ok"] and before["nodes_ok"] and before["expected_point_targets"] == 1
    planned = ingest.plan_legal_sync(GROUP, nodes, edges, old_nodes, old_edges)
    assert len(planned) == 1
    repair = planned[0]
    assert repair["old_uuid"] == "legacy-edge" and repair["old_source_uuid"] == "source-article"
    assert repair["source_uuid"] == "source-clause" and repair["target_uuid"] == "target-point"
    assert repair["props"]["fact_embedding"] == old_edges[0]["props"]["fact_embedding"]
    assert repair["props"]["relation_id"] == "REL-1"
    assert repair["props"]["valid_at"] != repair["props"]["relation_effective_date"]
    assert old_edges[0]["source_uuid"] == "source-article"  # planning is read-only


@pytest.mark.parametrize("bad", ["missing", "different_scope", "different_target", "episode", "no_vector", "wrong_group", "node_drift", "structural_drift", "bad_relation_id"])
def test_plan_refuses_unsafe_snapshots(snapshot, bad):
    nodes, edges, old_nodes, old_edges, _ = snapshot
    if bad == "missing": old_edges.pop(0)
    elif bad == "different_scope": old_edges[0]["props"]["clauses"] = "điểm b"
    elif bad == "different_target": old_edges[0]["target_uuid"] = old_edges[0]["props"]["target_uuid"] = "sibling-point"
    elif bad == "episode": old_edges[0]["props"]["episodes"] = ["episode-id"]
    elif bad == "no_vector": old_edges[0]["props"]["fact_embedding"] = []
    elif bad == "wrong_group": old_edges[0]["source_group"] = "other"
    elif bad == "node_drift": old_nodes[1]["khoan"] = "99"
    elif bad == "structural_drift": old_edges[1]["props"]["fact"] = "unexpected"
    elif bad == "bad_relation_id": old_edges[0]["props"]["relation_id"] = "OTHER"
    with pytest.raises(ValueError):
        ingest.plan_legal_sync(GROUP, nodes, edges, old_nodes, old_edges)


class FakeTransaction:
    """Simulate the two scoped writes; not a Neo4j parser/integration test."""
    def __init__(self, nodes, edges, *, fail_create=False):
        self.nodes, self.edges = deepcopy(nodes), deepcopy(edges)
        self.fail_create = fail_create
        self.writes = []

    def run(self, query, **params):
        assert params["gid"] == GROUP
        if "DELETE r" in query:
            assert "a:Entity" in query and "b:Entity" in query and "r.name IN $legal" in query
            self.writes.append("delete")
            ids = set(params["ids"])
            before = len(self.edges)
            self.edges[:] = [r for r in self.edges if r["props"]["uuid"] not in ids]
            return SimpleNamespace(single=lambda: {"n": before-len(self.edges)})
        if "CREATE (a)-[r:RELATES_TO]" in query:
            self.writes.append("create")
            if self.fail_create:
                return SimpleNamespace(single=lambda: {"n": 0})
            self.edges.extend({"source_uuid": r["source_uuid"], "target_uuid": r["target_uuid"],
                               "source_group": GROUP, "target_group": GROUP, "props": r["props"]} for r in params["rows"])
            return SimpleNamespace(single=lambda: {"n": len(params["rows"])})
        raise AssertionError(query)


class FakeSession:
    def __init__(self, tx): self.tx = tx
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def execute_read(self, fn): return fn(self.tx)
    def execute_write(self, fn):
        backup = deepcopy(self.tx.edges)
        try:
            return fn(self.tx)
        except Exception:
            self.tx.edges = backup  # simulate managed-transaction rollback
            raise


def test_dry_run_atomic_sync_and_idempotency(snapshot, monkeypatch):
    nodes, edges, old_nodes, old_edges, _ = snapshot
    tx = FakeTransaction(old_nodes, old_edges)
    driver = SimpleNamespace(session=lambda **kw: FakeSession(tx))
    monkeypatch.setattr(ingest, "read_mirror", lambda tx, group, **kw: (tx.nodes, tx.edges))
    dry = ingest.sync_legal(driver, GROUP, nodes, edges, dry_run=True)
    assert dry["sync_eligible"] and dry["source_endpoint_changes"] == 1 and not tx.writes
    result = ingest.sync_legal(driver, GROUP, nodes, edges, dry_run=False)
    assert result["ok"] and result["changed"] == 1 and result["actual_point_targets"] == 1
    assert tx.nodes == old_nodes and old_edges[1] in tx.edges
    assert tx.writes == ["delete", "create"]
    repeat = ingest.sync_legal(driver, GROUP, nodes, edges, dry_run=False)
    assert repeat["ok"] and repeat["changed"] == 0 and tx.writes == ["delete", "create"]


def test_sync_raises_on_incomplete_write(snapshot, monkeypatch):
    nodes, edges, old_nodes, old_edges, _ = snapshot
    tx = FakeTransaction(old_nodes, old_edges, fail_create=True)
    driver = SimpleNamespace(session=lambda **kw: FakeSession(tx))
    monkeypatch.setattr(ingest, "read_mirror", lambda tx, group, **kw: (tx.nodes, tx.edges))
    with pytest.raises(RuntimeError, match="written edge count"):
        ingest.sync_legal(driver, GROUP, nodes, edges, dry_run=False)
    assert tx.edges == old_edges


def test_read_projection_avoids_all_vectors():
    tx = Mock(); tx.run.return_value = []
    ingest.read_mirror(tx, GROUP)
    assert "fact_embedding" not in tx.run.call_args.args[0]
    ingest.read_mirror(tx, GROUP, include_embeddings=True)
    assert "CASE WHEN r.name IN $legal THEN r.fact_embedding" in tx.run.call_args.args[0]


def test_canonical_neo4j_read_keeps_annex_point_and_metadata():
    client = object.__new__(Neo4jClient)
    client._query = Mock(return_value=[])
    client.related_provisions("TARGET", "2", "3", "a")
    q = client._query.call_args.args[0]
    assert "Point|Annex" in q and "detail_source_clause" in q and "detail_operation_id" in q
    assert client._query.call_args.kwargs["point"] == "a"


def graphiti_result(spec, *, source=None, **overrides):
    return {"uuid": spec["uuid"], "name": spec["name"], "fact": spec["fact"],
            "source_node": {"kg_id": source or spec["source_uuid"], "so_hieu": "SOURCE"},
            "target_node": {"kg_id": spec["target_uuid"], "so_hieu": "TARGET"},
            "valid_at": "2026-11-07T00:00:00Z", "attributes": dict(spec["attributes"]), **overrides}


def retrieval_fixture(snapshot):
    nodes, edges, _, _, _ = snapshot
    kg = Mock()
    attrs = {n["uuid"]: n["attributes"] for n in nodes}
    kg.node.side_effect = lambda uid: SimpleNamespace(so_hieu=attrs[uid]["so_hieu"], dieu=attrs[uid].get("dieu"),
        khoan=attrs[uid].get("khoan"), diem=attrs[uid].get("diem"), provision_effective_date="2025-01-01") if uid in attrs else None
    kg.doc_meta.return_value = {}
    kg.evidence_for.side_effect = lambda uid: {"node_id": uid, "text": "synthetic provision", "metadata": attrs[uid]} if uid in attrs else None
    agent = LegalRetrievalAgent(kg=kg, use_graphiti=True)
    primary = agent._tag_evidence([kg.evidence_for("target-point")], {"intent_id":"i1"}, "primary", "KG")
    canonical = {"from_id":"source-clause", "to_id":"target-point", "from_document":"SOURCE", "to_document":"TARGET",
                 "relation_type":"AMENDS", "effective_date":"2025-07-01", **{k:v for k,v in edges[0]["attributes"].items() if k != "relation_effective_date"}}
    return agent, primary, canonical, edges[0]


def test_related_uses_canonical_once_and_retains_both_provenances(snapshot):
    agent, primary, canonical, edge = retrieval_fixture(snapshot)
    warnings = []
    related = agent._related(primary, {"intent_id":"i1", "query_time":"2025-07-01"}, warnings,
                             read_relations=lambda _: [canonical], read_graphiti=lambda *a: [graphiti_result(edge)])
    assert len(related) == 1 and not warnings
    row = related[0]
    assert row["relation"]["detail_operation_id"] == "OP-1"
    assert row["relation_effective_date"] == "2025-07-01"
    assert row["provenance"]["relation_sources"] == ["Neo4j", "Graphiti"]
    assert row["relation"]["graphiti_mirrors"][0]["graphiti_valid_at"].startswith("2026")
    assert len(primary[0]["metadata"]["relations"]) == 1
    assert not Orchestrator._relation_gaps({"primary_evidence":primary,"legal_context":related})


@pytest.mark.parametrize("stale", ["source", "date", "scope", "relation_id"])
def test_unverified_mirror_cannot_supply_effective_date(snapshot, stale):
    agent, primary, canonical, edge = retrieval_fixture(snapshot)
    mirror = graphiti_result(edge, source="source-article" if stale == "source" else None)
    if stale == "date": mirror["attributes"]["relation_effective_date"] = "2026-01-01"
    if stale == "scope": mirror["attributes"]["clauses"] = "điểm b"
    if stale == "relation_id": mirror["attributes"]["relation_id"] = "different"
    warnings = []
    related = agent._related(primary, {"intent_id":"i1", "query_time":"2025-07-01"}, warnings,
                             read_relations=lambda _: [canonical], read_graphiti=lambda *a: [mirror])
    assert len(related) == 2 and "graphiti_relation_not_canonical" in warnings
    unresolved = next(r for r in related if r["relation"]["source"] == "Graphiti")
    assert unresolved["relation_effective_date"] is None and unresolved["relation"]["canonical_status"] == "unverified"
    assert Orchestrator._relation_gaps({"primary_evidence":primary,"legal_context":related}) == [unresolved["evidence_id"]]


def test_sibling_point_is_not_an_affected_provision(snapshot):
    agent, primary, canonical, _ = retrieval_fixture(snapshot)
    related = agent._related(primary, {"intent_id":"i1"}, [],
                             read_relations=lambda _: [{**canonical,"to_id":"sibling-point"}], read_graphiti=lambda *a: [])
    assert related == []


@pytest.fixture
def bridge_module(monkeypatch):
    """The container lacks Graphiti SDK; only stub base classes for import."""
    if importlib.util.find_spec("graphiti_core") is None:
        for name, class_name in (("graphiti_core", None), ("graphiti_core.cross_encoder", "CrossEncoderClient"),
                                  ("graphiti_core.embedder", "EmbedderClient"), ("graphiti_core.llm_client", None),
                                  ("graphiti_core.llm_client.client", "LLMClient")):
            mod = ModuleType(name)
            if class_name: setattr(mod, class_name, type(class_name, (), {}))
            else: mod.__path__ = []
            monkeypatch.setitem(sys.modules, name, mod)
        # Avoid keeping the stub-derived module after this test.
        monkeypatch.delitem(sys.modules, "agents.GraphitiBridge", raising=False)
        mod = importlib.import_module("agents.GraphitiBridge")
        yield mod
        sys.modules.pop("agents.GraphitiBridge", None)
    else:
        yield importlib.import_module("agents.GraphitiBridge")


def test_semantic_edge_serialization_keeps_legal_and_ingestion_dates_separate(bridge_module, snapshot):
    _, edges, _, _, _ = snapshot
    edge = SimpleNamespace(fact="synthetic",name="AMENDS",uuid="edge",group_id=GROUP,
        source_node_uuid="source-clause",target_node_uuid="target-point",
        valid_at=datetime(2026,11,7,tzinfo=timezone.utc),attributes=edges[0]["attributes"])
    row = bridge_module.GraphitiBridge._serialize_edge(edge)
    assert row["relation_effective_date"] == "2025-07-01" and row["valid_at"].startswith("2026")
    assert row["attributes"]["detail_operation_id"] == "OP-1" and row["uuid"] == "edge"


def test_exact_search_projection_and_point_identity(bridge_module, snapshot):
    _, edges, _, _, _ = snapshot
    rec = {"fact":"synthetic", "name":"AMENDS", "source":"source-clause", "target":"target-point",
           "edge_uuid":"edge", "group_id":GROUP, "valid_at":datetime(2026,11,7,tzinfo=timezone.utc),
           "src_uuid":"source-clause", "src_kg":"source-clause", "src_so":"SOURCE", "src_dieu":"1", "src_khoan":"1",
           "tgt_uuid":"target-point", "tgt_kg":"target-point", "tgt_so":"TARGET", "tgt_dieu":"2", "tgt_khoan":"3", "tgt_diem":"a",
           **edges[0]["attributes"]}
    class Result:
        async def data(self): return [rec]
    class Session:
        async def __aenter__(self): return self
        async def __aexit__(self,*args): return False
        async def run(self, q, params):
            assert "e.relation_effective_date AS relation_effective_date" in q
            assert "e.detail_operation_id AS detail_operation_id" in q
            assert "n.group_id = $gid AND m.group_id = $gid" in q
            assert params["point"] == "a" and params["clause"] == "3"
            return Result()
    bridge = bridge_module.GraphitiBridge(group_id=GROUP,use_llm=False)
    bridge._graphiti = SimpleNamespace(driver=SimpleNamespace(session=lambda: Session()))
    try:
        result = bridge.search_exact(["TARGET"],["2"],strict=True,clause="3",point="a",num_results=None)
        assert result[0]["relation_effective_date"] == "2025-07-01"
        assert result[0]["source_node"]["khoan"] == "1" and result[0]["target_node"]["diem"] == "a"
        assert "Điểm a" in result[0]["target_node"]["citation"]
    finally:
        if bridge._loop is not None: bridge._loop.close()


def test_ambiguous_parent_mirror_cannot_be_silently_merged(snapshot):
    nodes, edges, old_nodes, old_edges, row = snapshot
    other = node("other-clause", "SOURCE", "1", "2")
    nodes.append(other)
    old_nodes.append(actual_node(other))
    second = ingest.build_edges([{**row, "source_uuid":"other-clause", "relation_id":"REL-2",
                                  "detail_source_clause":"2"}])[0]
    edges.append(second)
    old_edges.append(actual_edge(second, old_source="source-article", old_id="legacy-edge-2", legacy=True))
    with pytest.raises(ValueError, match="ambiguous"):
        ingest.plan_legal_sync(GROUP, nodes, edges, old_nodes, old_edges)


def test_post_write_verification_requires_metadata_not_just_counts(snapshot, monkeypatch):
    nodes, edges, old_nodes, old_edges, _ = snapshot
    tx = FakeTransaction(old_nodes, old_edges)
    driver = SimpleNamespace(session=lambda **kw: FakeSession(tx))
    def read(tx, group, **kw):
        if tx.writes == ["delete", "create"]:
            for row in tx.edges:
                if row["props"]["name"] == "AMENDS":
                    row["props"]["relation_id"] = "wrong"
        return tx.nodes, tx.edges
    monkeypatch.setattr(ingest, "read_mirror", read)
    with pytest.raises(RuntimeError, match="verification failed"):
        ingest.sync_legal(driver, GROUP, nodes, edges, dry_run=False)
    assert tx.edges == old_edges
