# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in HydraDB backend for the store conformance suites.

The default suite does not import this module. Point the suites at a running
server with::

    UKR_TEST_BACKEND=tests.fixtures.hydradb_backend:BACKEND \\
        HYDRADB_URI=bolt://127.0.0.1:7687 \\
        HYDRADB_TOKEN=<token> \\
        uv run pytest tests/integration/test_graph_store_conformance.py -k hydradb

CI does not start HydraDB, so this backend is not part of the default run.
The vector side is the embedded SQLite store (the graph conformance tests
build one). Each harness gets its own ``indexing.additional_suffix``.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from tests.fixtures.store_backends import RETRIEVERS, ExtraBackend
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.domain.models import Config


def configure(config: Config, tmp_path: Path) -> None:
    """Point ``config`` at the server in the environment and a local vector file."""
    graph = config.providers.graph
    graph.kind = "hydradb"
    graph.hydradb_uri = os.environ.get("HYDRADB_URI")
    graph.hydradb_user = os.environ.get("HYDRADB_USER", "neo4j")
    token = os.environ.get("HYDRADB_TOKEN")
    if token:
        graph.hydradb_token = SecretStr(token)
    graph.hydradb_graph = os.environ.get("HYDRADB_GRAPH", "default")
    config.providers.vector.kind = "sqlite"
    config.providers.vector.sqlite_path = str(tmp_path / "vector.sqlite3")
    config.indexing.additional_suffix = f"hdb{uuid.uuid4().hex[:8]}"


def providers(config: Config, embedding_factory: Any) -> Providers:
    """The harness's provider bundle (its stores come from ``config``)."""
    return Providers(config, embedding_factory=embedding_factory)


BACKEND = ExtraBackend(
    name="hydradb",
    providers=providers,
    capabilities=frozenset({RETRIEVERS}),
    configure=configure,
)
