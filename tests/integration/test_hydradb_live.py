# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in live check of the HydraDB graph store.

Skipped unless ``HYDRADB_URI`` is set (``HYDRADB_TOKEN`` is the Bolt
password, ``HYDRADB_USER`` the username, ``HYDRADB_GRAPH`` the graph id).
CI does not start a HydraDB server, so this test does not run there.

The first half checks the statements the client depends on, against the
server's OpenCypher subset: a Bolt handshake, ``SKIP``/``LIMIT`` parameters,
a ``MATCH`` on ``store_label``, a relationship ``MERGE`` keyed by ``id``,
a ``MATCH`` of that relationship (an ``UNWIND`` read with a property on the
relationship is rejected), and ``DETACH DELETE``. The second half runs
the indexer through one suffix and removes it.
"""

from __future__ import annotations

import os
import uuid

import pytest

from unified_kg_rag.adapters.local.hydradb import HydraDBGraphStore
from unified_kg_rag.adapters.storage.hydradb_graph_indexer import HydraDBGraphIndexer
from unified_kg_rag.domain.models import Config, Entity, Relationship

pytestmark = pytest.mark.integration


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    return value or None


def test_hydradb_live_statements_and_a_round_trip() -> None:
    uri = _env("HYDRADB_URI")
    if uri is None:
        pytest.skip("set HYDRADB_URI to run against a HydraDB server")
    token = os.environ.get("HYDRADB_TOKEN", "")
    user = os.environ.get("HYDRADB_USER", "neo4j")
    graph = os.environ.get("HYDRADB_GRAPH", "default")
    probe = f"probe-{uuid.uuid4().hex[:10]}"
    store = HydraDBGraphStore(
        uri, user=user, token=token, graph=graph, timeout_seconds=30.0
    )
    try:
        store.initialize()
        _probe_statements(store, probe)
        _round_trip(uri, user, token, graph)
    finally:
        try:
            store.run(
                "drop probe vertices",
                "MATCH (n:UKRVertex) WHERE n.store_label = $label DETACH DELETE n",
                {"label": probe},
            )
        except Exception:  # noqa: BLE001 - cleanup must not hide the failure
            pass
        store.close()


def _probe_statements(store: HydraDBGraphStore, label: str) -> None:
    """The statements the client sends, on a label this test owns."""
    store.run(
        "probe vertex upsert",
        "UNWIND $rows AS row MERGE (n {id: row.vertex}) "
        "SET n:UKRVertex, n.store_label = row.store_label, "
        "n.item_id = row.item_id, n.props = row.props",
        {
            "rows": [
                {
                    "vertex": 910001,
                    "store_label": label,
                    "item_id": "a",
                    "props": '{"id": ["a"]}',
                },
                {
                    "vertex": 910002,
                    "store_label": label,
                    "item_id": "b",
                    "props": '{"id": ["b"]}',
                },
            ]
        },
    )
    page = store.run(
        "probe page",
        "MATCH (n:UKRVertex) WHERE n.store_label = $label "
        "RETURN n.item_id AS item_id ORDER BY item_id SKIP $skip LIMIT $limit",
        {"label": label, "skip": 0, "limit": 1},
    )
    assert [row["item_id"] for row in page] == ["a"]
    matched = store.run(
        "probe store_label",
        "MATCH (n:UKRVertex) WHERE n.store_label = $label RETURN n.item_id AS item_id",
        {"label": label},
    )
    assert {row["item_id"] for row in matched} == {"a", "b"}
    store.run(
        "probe edge merge",
        "UNWIND $rows AS row "
        "MATCH (s:UKRVertex {id: row.source}), (d:UKRVertex {id: row.target}) "
        "MERGE (s)-[r:UKR_EDGE {id: row.edge}]->(d) "
        "SET r.store_label = row.store_label, r.edge_id = row.edge_id, "
        "r.edge_type = row.edge_type, r.props = row.props",
        {
            "rows": [
                {
                    "source": 910001,
                    "target": 910002,
                    "edge": 910003,
                    "store_label": label,
                    "edge_id": "ab",
                    "edge_type": "LINKS",
                    "props": '{"id": "ab"}',
                }
            ]
        },
    )
    # The same MERGE again must not duplicate the edge.
    store.run(
        "probe edge merge again",
        "UNWIND $rows AS row "
        "MATCH (s:UKRVertex {id: row.source}), (d:UKRVertex {id: row.target}) "
        "MERGE (s)-[r:UKR_EDGE {id: row.edge}]->(d) "
        "SET r.edge_id = row.edge_id",
        {
            "rows": [
                {"source": 910001, "target": 910002, "edge": 910003, "edge_id": "ab"}
            ]
        },
    )
    # An UNWIND read whose relationship pattern carries a property is rejected.
    # The lookup is one statement per id.
    read = store.run(
        "probe match return",
        "MATCH ()-[r:UKR_EDGE {id: $edge}]->() "
        "RETURN r.edge_id AS edge_id, r.store_label AS store_label",
        {"edge": 910003},
    )
    assert read == [{"edge_id": "ab", "store_label": label}]
    store.run(
        "probe detach delete",
        "UNWIND $rows AS row MATCH (n {id: row.vertex}) DETACH DELETE n",
        {"rows": [{"vertex": 910001}, {"vertex": 910002}]},
    )
    left = store.run(
        "probe empty",
        "MATCH (n:UKRVertex) WHERE n.store_label = $label "
        "RETURN n.item_id AS item_id",
        {"label": label},
    )
    assert left == []


def _round_trip(uri: str, user: str, token: str, graph: str) -> None:
    suffix = f"lv{uuid.uuid4().hex[:8]}"
    config = Config.model_validate(
        {
            "providers": {
                "graph": {
                    "kind": "hydradb",
                    "hydradb_uri": uri,
                    "hydradb_user": user,
                    "hydradb_token": token,
                    "hydradb_graph": graph,
                }
            },
            "indexing": {"additional_suffix": suffix},
        }
    )
    indexer = HydraDBGraphIndexer(config)
    try:
        indexer.initialize()
        indexer.upsert_entities(
            [
                Entity(id="vendor", name="Vendor", type="ORG", text_unit_ids=["t1"]),
                Entity(id="buyer", name="Buyer", type="ORG"),
            ]
        )
        stats = indexer.upsert_relationships(
            [
                Relationship(
                    id="supplies",
                    source_id="vendor",
                    target_id="buyer",
                    type="SUPPLIES",
                    description="supplies",
                )
            ]
        )
        assert stats.failed_items == 0
        (vendor,) = indexer.read_entities(["vendor"])
        assert vendor.name == "Vendor"
        assert vendor.text_unit_ids == ["t1"]
        (rel,) = indexer.read_relationships(["supplies"])
        assert (rel.source_id, rel.target_id, rel.type) == (
            "vendor",
            "buyer",
            "SUPPLIES",
        )
        rows = indexer.store.traverse(
            indexer._entity_label(None),
            ["vendor"],
            max_hops=1,
            max_results_per_hop=10,
            per_seed_limit=10,
        )
        assert [row["node"]["id"][0] for row in rows] == ["vendor", "buyer"]
    finally:
        indexer.clear(["default"])
        indexer.close()
