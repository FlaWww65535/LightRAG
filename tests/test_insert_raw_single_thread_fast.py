"""Tests for single-thread fast raw-data graph merge path."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pytest

from lightrag.base import DocStatus
from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.kg.shared_storage import (
    get_namespace_data,
    get_namespace_lock,
    initialize_pipeline_status,
)
from lightrag.lightrag import LightRAG
from lightrag.operate import (
    merge_nodes_and_edges,
    merge_nodes_and_edges_singleThreadFast,
)
from lightrag.utils import EmbeddingFunc, Tokenizer, make_relation_chunk_key

pytestmark = pytest.mark.offline


class _SimpleTokenizerImpl:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


async def _dummy_embedding(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 8), dtype=float)


async def _dummy_llm(*args, **kwargs) -> str:
    return "ok"


async def _build_rag(tmp_path, test_name: str, *, llm_model_max_async: int = 1) -> LightRAG:
    workspace = f"{test_name}_{uuid4().hex[:8]}"
    rag = LightRAG(
        working_dir=str(tmp_path / test_name),
        workspace=workspace,
        llm_model_func=_dummy_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8,
            max_token_size=8192,
            func=_dummy_embedding,
        ),
        tokenizer=Tokenizer("test-tokenizer", _SimpleTokenizerImpl()),
        max_parallel_insert=1,
        llm_model_max_async=llm_model_max_async,
    )
    await rag.initialize_storages()
    await initialize_pipeline_status(workspace=rag.workspace)
    return rag


def _sample_chunk_results() -> list:
    entity_a = "EntityA"
    entity_b = "EntityB"
    c1, c2 = "chunk-1", "chunk-2"
    return [
        (
            {
                entity_a: [
                    {
                        "entity_name": entity_a,
                        "entity_type": "ORG",
                        "description": "desc A",
                        "source_id": c1,
                        "file_path": "test.csv",
                        "timestamp": 1,
                    }
                ],
                entity_b: [
                    {
                        "entity_name": entity_b,
                        "entity_type": "ORG",
                        "description": "desc B",
                        "source_id": c1,
                        "file_path": "test.csv",
                        "timestamp": 1,
                    }
                ],
            },
            {
                (entity_a, entity_b): [
                    {
                        "src_id": entity_a,
                        "tgt_id": entity_b,
                        "weight": 1.0,
                        "description": "rel AB",
                        "keywords": "kw",
                        "source_id": c2,
                        "file_path": "test.csv",
                        "timestamp": 2,
                    }
                ],
            },
        ),
    ]


def _two_edge_chunk_results() -> tuple[list, str, str, str, str]:
    entity_a = "EntityA"
    entity_b = "EntityB"
    entity_c = "EntityC"
    c1, c2, c3 = "chunk-1", "chunk-2", "chunk-3"
    chunk_results = [
        (
            {
                entity_a: [
                    {
                        "entity_name": entity_a,
                        "entity_type": "ORG",
                        "description": "desc A",
                        "source_id": c1,
                        "file_path": "test.csv",
                        "timestamp": 1,
                    }
                ],
            },
            {},
        ),
        (
            {},
            {
                (entity_a, entity_b): [
                    {
                        "src_id": entity_a,
                        "tgt_id": entity_b,
                        "weight": 1.0,
                        "description": "rel AB",
                        "keywords": "kw",
                        "source_id": c2,
                        "file_path": "test.csv",
                        "timestamp": 2,
                    }
                ],
            },
        ),
        (
            {},
            {
                (entity_a, entity_c): [
                    {
                        "src_id": entity_a,
                        "tgt_id": entity_c,
                        "weight": 1.0,
                        "description": "rel AC",
                        "keywords": "kw",
                        "source_id": c3,
                        "file_path": "test.csv",
                        "timestamp": 3,
                    }
                ],
            },
        ),
    ]
    return chunk_results, entity_a, c1, c2, c3


async def _graph_snapshot(rag: LightRAG) -> tuple[set, set]:
    nodes = await rag.chunk_entity_relation_graph.get_all_nodes()
    edges = await rag.chunk_entity_relation_graph.get_all_edges()
    node_sig = {
        (
            n.get("id") or n.get("entity_id"),
            n.get("description", ""),
            n.get("source_id", ""),
            n.get("entity_type", ""),
        )
        for n in nodes
    }
    edge_sig = {
        (
            e.get("source"),
            e.get("target"),
            e.get("description", ""),
            float(e.get("weight", 0)),
        )
        for e in edges
    }
    return node_sig, edge_sig


async def _run_merge(
    rag: LightRAG,
    chunk_results: list,
    merge_fn,
    doc_id: str = "doc-test",
) -> None:
    pipeline_status = await get_namespace_data(
        "pipeline_status", workspace=rag.workspace
    )
    pipeline_status_lock = get_namespace_lock(
        "pipeline_status", workspace=rag.workspace
    )
    await merge_fn(
        chunk_results=chunk_results,
        knowledge_graph_inst=rag.chunk_entity_relation_graph,
        entity_vdb=None,
        relationships_vdb=None,
        global_config=asdict(rag),
        full_entities_storage=rag.full_entities,
        full_relations_storage=rag.full_relations,
        doc_id=doc_id,
        pipeline_status=pipeline_status,
        pipeline_status_lock=pipeline_status_lock,
        entity_chunks_storage=rag.entity_chunks,
        relation_chunks_storage=rag.relation_chunks,
        file_path="test.csv",
        is_vector=False,
    )
    await rag._insert_done()


@pytest.mark.asyncio
async def test_merge_single_thread_matches_low_parallel_baseline(tmp_path):
    chunk_results = _sample_chunk_results()

    rag_parallel = await _build_rag(
        tmp_path, "merge_parallel", llm_model_max_async=1
    )
    await _run_merge(rag_parallel, chunk_results, merge_nodes_and_edges)
    parallel_nodes, parallel_edges = await _graph_snapshot(rag_parallel)

    rag_fast = await _build_rag(tmp_path, "merge_fast", llm_model_max_async=1)
    await _run_merge(
        rag_fast, chunk_results, merge_nodes_and_edges_singleThreadFast
    )
    fast_nodes, fast_edges = await _graph_snapshot(rag_fast)

    assert parallel_nodes == fast_nodes
    assert parallel_edges == fast_edges


@pytest.mark.asyncio
async def test_shared_entity_collects_chunk_ids_from_two_edges(tmp_path):
    chunk_results, entity_a, c1, c2, c3 = _two_edge_chunk_results()
    rag = await _build_rag(tmp_path, "two_edges")
    await _run_merge(
        rag, chunk_results, merge_nodes_and_edges_singleThreadFast
    )

    stored = await rag.entity_chunks.get_by_id(entity_a)
    assert stored is not None
    chunk_ids = set(stored.get("chunk_ids", []))
    assert {c1, c2, c3}.issubset(chunk_ids)


@pytest.mark.asyncio
async def test_insert_raw_data_single_thread_fast_smoke(tmp_path):
    rag = await _build_rag(tmp_path, "insert_raw_smoke")
    doc_id = "doc-raw-smoke"
    entity_a = "EntitySmoke"
    chunk_id = "chunk-smoke-1"

    await rag.doc_status.upsert(
        {
            doc_id: {
                "status": DocStatus.PROCESSED,
                "content_summary": "summary",
                "content_length": 10,
                "chunks_count": 1,
                "chunks_list": [chunk_id],
                "created_at": datetime.now(timezone.utc).isoformat(),
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "file_path": "smoke.csv",
            }
        }
    )
    await rag.raw_entities.upsert(
        {
            doc_id: {
                "metadata": [
                    {
                        entity_a: [
                            {
                                "entity_name": entity_a,
                                "entity_type": "ORG",
                                "description": "smoke entity",
                                "source_id": chunk_id,
                                "file_path": "smoke.csv",
                                "timestamp": 1,
                            }
                        ]
                    }
                ]
            }
        }
    )
    rel_key = make_relation_chunk_key(entity_a, "EntityOther")
    await rag.raw_relations.upsert(
        {
            doc_id: {
                "metadata": [
                    {
                        rel_key: [
                            {
                                "src_id": entity_a,
                                "tgt_id": "EntityOther",
                                "weight": 1.0,
                                "description": "smoke rel",
                                "keywords": "k",
                                "source_id": chunk_id,
                                "file_path": "smoke.csv",
                                "timestamp": 2,
                            }
                        ]
                    }
                ]
            }
        }
    )
    await rag.doc_status.index_done_callback()
    await rag.raw_entities.index_done_callback()
    await rag.raw_relations.index_done_callback()

    await rag.insert_raw_data_singleThreadFast(is_vec=False)

    node = await rag.chunk_entity_relation_graph.get_node(entity_a)
    assert node is not None
    full_doc_entities = await rag.full_entities.get_by_id(doc_id)
    assert full_doc_entities is not None
    assert entity_a in full_doc_entities.get("entity_names", [])
