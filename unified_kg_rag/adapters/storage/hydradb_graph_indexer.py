# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``GraphIndexer`` on a HydraDB server (``providers.graph.kind: hydradb``).

Writes what ``SQLiteGraphIndexer`` writes, with the same results, through
``adapters.local.hydradb.HydraDBGraphStore``. Values are encoded and decoded
by ``neptune_codec``, so ``indexing.neptune.property_max_length`` truncates
strings as in Neptune. The vertex JSON is ``vertex_value_map`` (a write
replaces the stored properties; a list is its distinct values).

The store is a server, so ``in_process`` stays unset. Statements are
auto-commit: a crash between them can leave a partial write, a retry writes
the same ``MERGE`` again, and a full build's sweep drops what it did not tag.
"""

from __future__ import annotations

import uuid
from collections.abc import Collection, Iterable, Iterator, Mapping
from typing import Any

from unified_kg_rag.adapters.local.hydradb import (
    BATCH_SIZE,
    EdgeWrite,
    HydraDBGraphStore,
    StoredEdge,
)
from unified_kg_rag.adapters.storage.neptune_codec import (
    BUILD_TAG_PROPERTY,
    IRI_PROPERTY,
    NAME_KEY_PROPERTY,
    census_row_from_edge,
    census_row_from_vertex,
    community_from_vertex,
    community_properties,
    decode_edge_list,
    entity_from_vertex,
    entity_properties,
    relationship_from_edge,
    relationship_label,
    relationship_properties,
    stored_annotation,
)
from unified_kg_rag.adapters.storage.sqlite_graph_indexer import vertex_value_map
from unified_kg_rag.domain.ingestion.seed_graph import (
    SEED_ONLY_SOURCE_KINDS,
    SOURCE_KINDS_FIELD,
)
from unified_kg_rag.domain.models import Community, Config, Entity, Relationship
from unified_kg_rag.ports.indexer import (
    AnnotatedKind,
    GraphCensusRow,
    GraphIndexer,
    IndexingStats,
    SchemaAnnotation,
    StoredAnnotation,
)
from unified_kg_rag.shared import get_logger

logger = get_logger(__name__)


class HydraDBGraphIndexer(GraphIndexer):
    """``GraphIndexer`` on :class:`HydraDBGraphStore`.

    A vertex write replaces the stored properties (one its item lacks is
    dropped). Re-adding an edge replaces it. An edge whose endpoint the
    suffix lacks is not written (its id is in ``failed_ids``, its stored
    copy stays). Dropping a vertex drops its edges. A remote store: a failed
    statement raises rather than counting its items as failed.
    """

    def __init__(
        self,
        config: Config,
        *,
        store: HydraDBGraphStore | None = None,
    ) -> None:
        """Args:
        config: Framework config; ``providers.graph.hydradb_uri`` is the
            server unless ``store`` is given.
        store: An open store to write to (shared with a retriever).
        """
        super().__init__(config)
        # Set between begin_rebuild and end_rebuild (see GraphIndexer).
        self._rebuild_tag: str | None = None
        self.neptune_config = config.indexing.neptune
        self.store = store or HydraDBGraphStore.from_config(config)
        self._max_length = self.neptune_config.property_max_length

    def close(self) -> None:
        self.store.close()

    def initialize(self) -> None:
        """Open the driver and check that the server answers."""
        self.store.initialize()

    def _entity_label(self, suffix: str | None) -> str:
        return self._get_label(self.neptune_config.entity_label_prefix, suffix)

    def _community_label(self, suffix: str | None) -> str:
        return self._get_label(self.neptune_config.community_label_prefix, suffix)

    # --- writes --------------------------------------------------------------

    def clear(self, suffixes: list[str]) -> None:
        if not suffixes:
            return
        for suffix in suffixes:
            self.store.drop_label(self._entity_label(suffix))
            self.store.drop_label(self._community_label(suffix))

    def index_entities(
        self, entities: list[Entity], *, suffixes: Collection[str] = ()
    ) -> IndexingStats:
        """Rebuild each suffix's entity label: clear it, then write the entities."""
        return self._write_entities(entities, clear_first=True, suffixes=suffixes)

    def upsert_entities(self, entities: list[Entity]) -> IndexingStats:
        return self._write_entities(entities, clear_first=False)

    def _write_entities(
        self,
        entities: list[Entity],
        *,
        clear_first: bool,
        suffixes: Collection[str] = (),
    ) -> IndexingStats:
        stats = IndexingStats(total_items=len(entities))
        if not entities and not suffixes:
            return stats
        grouped = self._group_items_by_suffix(entities, suffixes)
        for suffix, chunk in grouped.items():
            label = self._entity_label(suffix)
            if clear_first and self._rebuild_tag is None:
                self.store.drop_label(label)
            self.store.upsert_vertices(
                label,
                [
                    (
                        entity.id,
                        vertex_value_map(
                            entity.id,
                            self._tagged(entity_properties(entity, self._max_length)),
                        ),
                    )
                    for entity in chunk
                ],
            )
            stats.add_success(len(chunk))
        return stats

    def upsert_relationships(self, relationships: list[Relationship]) -> IndexingStats:
        """Replace each edge by id; one whose endpoint is missing is not written.

        As in Neptune, such an edge fails and its stored copy stays: the edge
        an unchanged document states is not lost to a write that re-points it
        at a vertex that is not there.
        """
        stats = IndexingStats(total_items=len(relationships))
        if not relationships:
            return stats
        for suffix, rels in self._group_items_by_suffix(relationships).items():
            label = self._entity_label(suffix)
            stored = set(
                self.store.read_vertices(
                    label,
                    [end for rel in rels for end in (rel.source_id, rel.target_id)],
                )
            )
            writable: list[Relationship] = []
            for rel in rels:
                missing = [
                    end for end in (rel.source_id, rel.target_id) if end not in stored
                ]
                if missing:
                    stats.add_error(
                        f"endpoint entity '{missing[0]}' not found", ids=[rel.id]
                    )
                    logger.warning(
                        "Relationship '%s' not written: endpoint entity '%s' not found",
                        rel.id,
                        missing[0],
                    )
                    continue
                writable.append(rel)
                stats.add_success()
            self.store.upsert_edges(
                label,
                [
                    EdgeWrite(
                        rel.id,
                        relationship_label(rel),
                        rel.source_id,
                        rel.target_id,
                        self._tagged(
                            {
                                "id": rel.id,
                                **relationship_properties(rel, self._max_length),
                            }
                        ),
                    )
                    for rel in writable
                ],
            )
        return stats

    def update_relationship_ranks(
        self, relationships: list[Relationship]
    ) -> IndexingStats:
        """Set the stored edges' ``rank`` by id; an edge the suffix does not
        store fails. During a rebuild in place the edges are written whole,
        with its tag."""
        if self._rebuild_tag is not None:
            return self.upsert_relationships(relationships)
        relationships = self._last_of_each_id(relationships)
        stats = IndexingStats(total_items=len(relationships))
        if not relationships:
            return stats
        for suffix, rels in self._group_items_by_suffix(relationships).items():
            label = self._entity_label(suffix)
            ranks = {rel.id: rel.rank for rel in rels}
            stored = self.store.read_edges(label, list(ranks))
            writes: list[EdgeWrite] = []
            for edge_id, edge in stored.items():
                props = dict(edge.props)
                props.pop("rank", None)
                if ranks[edge_id] is not None:
                    props["rank"] = ranks[edge_id]
                writes.append(
                    EdgeWrite(
                        edge.edge_id,
                        edge.edge_type,
                        edge.source_id,
                        edge.target_id,
                        props,
                    )
                )
            self.store.upsert_edges(label, writes)
            stats.add_success(len(writes))
            missing = sorted(set(ranks) - set(stored))
            if missing:
                stats.add_error("edge not stored", len(missing), ids=missing)
        return stats

    def index_communities(
        self, communities: list[Community], *, suffixes: Collection[str] = ()
    ) -> IndexingStats:
        """Rebuild each suffix's community label."""
        return self._write_communities(communities, upsert=False, suffixes=suffixes)

    def upsert_communities(self, communities: list[Community]) -> IndexingStats:
        """Merge communities without clearing the label."""
        return self._write_communities(communities, upsert=True)

    def _write_communities(
        self,
        communities: list[Community],
        *,
        upsert: bool,
        suffixes: Collection[str] = (),
    ) -> IndexingStats:
        stats = IndexingStats(total_items=len(communities))
        if not communities and not suffixes:
            return stats
        grouped = self._group_items_by_suffix(communities, suffixes)
        for suffix, comms in grouped.items():
            label = self._community_label(suffix)
            if not upsert and self._rebuild_tag is None:
                self.store.drop_label(label)
            self.store.upsert_vertices(
                label,
                [
                    (
                        comm.id,
                        vertex_value_map(
                            comm.id,
                            self._tagged(community_properties(comm, self._max_length)),
                        ),
                    )
                    for comm in comms
                ],
            )
            stats.add_success(len(comms))
        return stats

    def write_schema_annotations(
        self,
        kind: AnnotatedKind,
        annotations: Mapping[str, SchemaAnnotation],
        suffix: str | None = None,
    ) -> IndexingStats:
        """Set the annotations by id (see the port): each stored vertex or
        edge gets them in its properties, and nothing else changes."""
        stats = IndexingStats(total_items=len(annotations))
        if not annotations:
            return stats
        label = self._entity_label(suffix)
        iri = IRI_PROPERTY[kind]
        if kind == "entities":
            found = self.store.read_vertices(label, list(annotations))
            updates: list[tuple[str, dict[str, Any]]] = []
            for item_id, props in found.items():
                updates.append(
                    (item_id, _annotated(props, annotations[item_id], iri, lists=True))
                )
            self.store.upsert_vertices(label, updates)
        else:
            found_edges = self.store.read_edges(label, list(annotations))
            writes = [
                EdgeWrite(
                    edge.edge_id,
                    edge.edge_type,
                    edge.source_id,
                    edge.target_id,
                    _annotated(edge.props, annotations[edge.edge_id], iri, lists=False),
                )
                for edge in found_edges.values()
            ]
            self.store.upsert_edges(label, writes)
        stats.add_success(len(annotations))
        return stats

    def delete_by_id(self, ids: list[str], suffix: str | None = None) -> IndexingStats:
        """Delete edges and vertices by id, with the vertices' edges.

        Only the suffix's entity and community labels (and the edges between
        its entities) are touched. ``None`` is the default suffix, never
        every label.
        """
        stats = IndexingStats(total_items=len(ids))
        if not ids:
            return stats
        self.store.delete_edges(self._entity_label(suffix), ids)
        self.store.delete_vertices(self._entity_label(suffix), ids)
        self.store.delete_vertices(self._community_label(suffix), ids)
        stats.add_success(len(ids))
        return stats

    def _tagged(self, props: dict[str, Any]) -> dict[str, Any]:
        """``props`` with the rebuild's tag, if one is running."""
        if self._rebuild_tag is None:
            return props
        return {**props, BUILD_TAG_PROPERTY: self._rebuild_tag}

    # --- rebuilding a suffix in place ----------------------------------------

    def begin_rebuild(self, suffixes: Collection[str]) -> bool:
        """See ``GraphIndexer.begin_rebuild``: the full-build writes keep the
        labels and tag what they write."""
        self._rebuild_tag = uuid.uuid4().hex
        return True

    def end_rebuild(self, suffixes: Collection[str], sweep: bool = True) -> None:
        """Drop what the build did not write, and end it.

        The tag is inside the JSON properties (HydraDB has no JSON
        predicate), so the suffix is paged and the stale ids are deleted in
        batches. Edges go first, then vertices, whose delete also drops any
        edge still touching them.
        """
        tag, self._rebuild_tag = self._rebuild_tag, None
        if not sweep or tag is None:
            return
        for suffix in sorted(suffixes):
            entity_label = self._entity_label(suffix)
            stale_edges = [
                edge.edge_id
                for edge in _flatten(self.store.iter_edges(entity_label, BATCH_SIZE))
                if edge.props.get(BUILD_TAG_PROPERTY) != tag
            ]
            self.store.delete_edges(entity_label, stale_edges)
            for label in (entity_label, self._community_label(suffix)):
                stale_vertices = [
                    item_id
                    for item_id, value_map in _flatten(
                        self.store.iter_vertices(label, BATCH_SIZE)
                    )
                    if tag not in (value_map.get(BUILD_TAG_PROPERTY) or [])
                ]
                self.store.delete_vertices(label, stale_vertices)

    # --- reads ---------------------------------------------------------------

    def read_entities(self, ids: list[str], suffix: str | None = None) -> list[Entity]:
        """Stored entities of ``suffix`` among ``ids``, in ``ids`` order."""
        if not ids:
            return []
        maps = self.store.read_vertices(self._entity_label(suffix), ids)
        entities = (
            entity_from_vertex(maps[item_id])
            for item_id in dict.fromkeys(ids)
            if item_id in maps
        )
        return [entity for entity in entities if entity is not None]

    def read_communities(
        self, ids: list[str], suffix: str | None = None
    ) -> list[Community]:
        """``suffix``'s community vertices among ``ids`` (see the port)."""
        if not ids:
            return []
        maps = self.store.read_vertices(self._community_label(suffix), ids)
        communities = (
            community_from_vertex(maps[item_id])
            for item_id in dict.fromkeys(ids)
            if item_id in maps
        )
        return [community for community in communities if community is not None]

    def read_relationships(
        self, ids: list[str], suffix: str | None = None
    ) -> list[Relationship]:
        """Stored relationships of ``suffix`` among ``ids``, in ``ids`` order."""
        if not ids:
            return []
        found: dict[str, Relationship] = {}
        for edge_id, edge in self.store.read_edges(
            self._entity_label(suffix), ids
        ).items():
            rel = relationship_from_edge(
                edge.props, edge.edge_type, edge.source_id, edge.target_id
            )
            if rel is not None:
                found[edge_id] = rel
        return [found[item_id] for item_id in dict.fromkeys(ids) if item_id in found]

    def read_entity_names(self, suffix: str | None = None) -> list[tuple[str, str]]:
        """``(id, name)`` of every entity of ``suffix``, by id."""
        pairs = []
        for item_id, props in _flatten(
            self.store.iter_vertices(self._entity_label(suffix), BATCH_SIZE)
        ):
            names = props.get("name")
            if names:
                pairs.append((item_id, str(names[0])))
        pairs.sort()
        return pairs

    def read_schema_annotations(
        self, kind: AnnotatedKind, suffix: str | None = None
    ) -> dict[str, StoredAnnotation]:
        """Every stored entity's (or edge's) annotations by id, with its type."""
        label = self._entity_label(suffix)
        annotations: dict[str, StoredAnnotation] = {}
        if kind == "entities":
            for item_id, props in _flatten(self.store.iter_vertices(label, BATCH_SIZE)):
                item_type = (props.get("type") or [None])[0]
                annotations[item_id] = stored_annotation(props, kind, item_type)
        else:
            for edge in _flatten(self.store.iter_edges(label, BATCH_SIZE)):
                annotations[edge.edge_id] = stored_annotation(
                    edge.props, kind, edge.edge_type
                )
        return annotations

    def scan_census_rows(
        self,
        kind: AnnotatedKind,
        suffix: str | None = None,
        *,
        page_size: int | None = None,
    ) -> Iterator[list[GraphCensusRow]]:
        """The census fields of every entity (or edge) of ``suffix``, a page
        of ``page_size`` ids at a time. HydraDB cannot project inside the
        JSON, so each page is the stored object, decoded here."""
        label = self._entity_label(suffix)
        size = max(page_size or BATCH_SIZE, 1)
        if kind == "entities":
            for vertex_page in self.store.iter_vertices(label, size):
                census: list[GraphCensusRow] = []
                for _item_id, props in vertex_page:
                    row = census_row_from_vertex(props)
                    if row is not None:
                        census.append(row)
                if census:
                    yield census
            return
        for edge_page in self.store.iter_edges(label, size):
            census = []
            for edge in edge_page:
                row = census_row_from_edge(
                    edge.props, edge.edge_type, edge.source_id, edge.target_id
                )
                if row is not None:
                    census.append(row)
            if census:
                yield census

    def holds_any_item(self, suffix: str | None = None) -> bool:
        """Whether the label holds a vertex (an edge joins two of them)."""
        return self.store.holds_vertex(self._entity_label(suffix))

    def holds_any_relationship(self, suffix: str | None = None) -> bool:
        """Whether the label holds an edge (see the port)."""
        return self.store.holds_edge(self._entity_label(suffix))

    def read_neighbor_ids(
        self,
        entity_ids: list[str],
        suffix: str | None = None,
        *,
        document_backed: bool = False,
    ) -> dict[str, list[str]]:
        """``{id: sorted ids of its neighbours}`` for the stored entities.

        With ``document_backed``, edges whose ``source_kinds`` is the
        seed-only value are not followed; an edge without the property is.
        """
        if not entity_ids:
            return {}
        label = self._entity_label(suffix)
        stored = self.store.read_vertices(label, entity_ids)
        neighbors: dict[str, set[str]] = {item_id: set() for item_id in stored}
        for edge in self.store.incident(label, list(stored)):
            if (
                document_backed
                and edge.props.get(SOURCE_KINDS_FIELD) == SEED_ONLY_SOURCE_KINDS
            ):
                continue
            if edge.source_id in neighbors:
                neighbors[edge.source_id].add(edge.target_id)
            if edge.target_id in neighbors:
                neighbors[edge.target_id].add(edge.source_id)
        return {
            item_id: sorted(neighbors[item_id])
            for item_id in dict.fromkeys(entity_ids)
            if item_id in neighbors
        }

    def find_ids_citing(
        self,
        text_unit_ids: list[str],
        suffix: str | None = None,
        *,
        communities: bool = False,
    ) -> dict[str, list[str]] | None:
        """Vertices of ``suffix`` citing any of ``text_unit_ids``.

        HydraDB has no ``IN`` and no JSON predicate, so the label is paged
        and filtered here.
        """
        if not text_unit_ids:
            return {}
        wanted = set(text_unit_ids)
        label = (
            self._community_label(suffix) if communities else self._entity_label(suffix)
        )
        found: dict[str, list[str]] = {}
        for item_id, props in _flatten(self.store.iter_vertices(label, BATCH_SIZE)):
            units = [str(unit) for unit in (props.get("text_unit_ids") or [])]
            if wanted.intersection(units):
                found[item_id] = units
        return found

    def find_relationship_ids_citing(
        self, text_unit_ids: list[str], suffix: str | None = None
    ) -> dict[str, list[str]] | None:
        """Edges of ``suffix`` citing any of ``text_unit_ids``."""
        if not text_unit_ids:
            return {}
        wanted = set(text_unit_ids)
        found: dict[str, list[str]] = {}
        for edge in _flatten(
            self.store.iter_edges(self._entity_label(suffix), BATCH_SIZE)
        ):
            units = _edge_units(edge)
            if wanted.intersection(units):
                found[edge.edge_id] = units
        return found

    def find_entity_ids_by_name_key(
        self, name_keys: list[str], suffix: str | None = None
    ) -> list[str] | None:
        """Entities of ``suffix`` whose stored ``name_key`` is one of ``name_keys``."""
        if not name_keys:
            return []
        wanted = set(name_keys)
        found: list[str] = []
        for item_id, props in _flatten(
            self.store.iter_vertices(self._entity_label(suffix), BATCH_SIZE)
        ):
            if wanted.intersection(
                str(key) for key in (props.get(NAME_KEY_PROPERTY) or [])
            ):
                found.append(item_id)
        return sorted(found)

    def find_incident_relationship_ids(
        self, entity_ids: list[str], suffix: str | None = None
    ) -> list[str]:
        """Sorted ids of the suffix's edges incident to ``entity_ids``."""
        if not entity_ids:
            return []
        return sorted(
            {
                edge.edge_id
                for edge in self.store.incident(self._entity_label(suffix), entity_ids)
            }
        )


def _annotated(
    props: Mapping[str, Any],
    annotation: SchemaAnnotation,
    iri: str,
    *,
    lists: bool,
) -> dict[str, Any]:
    """``props`` with ``in_schema`` and ``iri`` set (a ``None`` removes it).

    A vertex's values are one-value lists (the value map); an edge's are bare.
    """
    updated = dict(props)
    for key, value in zip(("in_schema", iri), annotation, strict=True):
        updated.pop(key, None)
        if value is not None:
            updated[key] = [value] if lists else value
    return updated


def _edge_units(edge: StoredEdge) -> list[str]:
    """An edge's text units (a JSON list string inside ``props``)."""
    return list(decode_edge_list(edge.props.get("text_unit_ids")) or [])


def _flatten(pages: Iterable[list[Any]]) -> Iterator[Any]:
    """The items of each page, in page order."""
    for page in pages:
        yield from page
