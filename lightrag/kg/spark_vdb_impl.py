"""课题二 Spark 远程向量检索 + 本地 NanoVectorDB JSON 元数据侧车。"""

from __future__ import annotations

import asyncio
import base64
import os
import time
import zlib
from dataclasses import dataclass
from typing import Any, cast, final

import aiohttp
import numpy as np
from nano_vectordb import NanoVectorDB

from lightrag.base import BaseVectorStorage
from lightrag.namespace import NameSpace
from lightrag.utils import logger

from .shared_storage import get_namespace_lock, get_update_flag

_SPARK_TARGETS = {
    NameSpace.VECTOR_STORE_ENTITIES: "entities",
    NameSpace.VECTOR_STORE_RELATIONSHIPS: "relationships",
}


@final
@dataclass
class SparkVectorDBStorage(BaseVectorStorage):
    """query 走课题二 HTTP；get_* 读本地 vdb_{namespace}.json（行下标与 Spark id 对齐）。"""

    def __post_init__(self) -> None:
        self._validate_embedding_func()

        kwargs = self.global_config.get("vector_db_storage_cls_kwargs", {})
        cosine_threshold = kwargs.get("cosine_better_than_threshold")
        if cosine_threshold is None:
            raise ValueError(
                "cosine_better_than_threshold must be specified in vector_db_storage_cls_kwargs"
            )
        self.cosine_better_than_threshold = float(cosine_threshold)

        self._api_base = (
            kwargs.get("spark_vdb_api_base")
            or os.getenv("SPARK_VDB_API_BASE")
            or os.getenv("VDB_API_BASE")
            or "http://10.214.151.10:8000"
        ).rstrip("/")
        self._poll_interval = float(
            kwargs.get("spark_vdb_poll_interval", os.getenv("SPARK_VDB_POLL_INTERVAL", 5))
        )
        self._request_timeout = float(
            kwargs.get(
                "spark_vdb_request_timeout",
                os.getenv("SPARK_VDB_REQUEST_TIMEOUT", 30),
            )
        )
        self._max_poll_seconds = float(
            kwargs.get(
                "spark_vdb_max_poll_seconds",
                os.getenv("SPARK_VDB_MAX_POLL_SECONDS", 3600),
            )
        )
        spark_ws = (
            kwargs.get("spark_workspace_name")
            or os.getenv("SPARK_WORKSPACE_NAME")
            or self.workspace
        )
        self._spark_workspace_name = str(spark_ws).strip() if spark_ws else ""

        working_dir = self.global_config["working_dir"]
        if self.workspace:
            workspace_dir = os.path.join(working_dir, self.workspace)
            self.final_namespace = f"{self.workspace}_{self.namespace}"
        else:
            self.final_namespace = self.namespace
            self.workspace = ""
            workspace_dir = working_dir

        os.makedirs(workspace_dir, exist_ok=True)
        self._meta_file = os.path.join(workspace_dir, f"vdb_{self.namespace}.json")

        self._meta_client: NanoVectorDB | None = None
        self._spark_id_to_lid: list[str] = []

        self._storage_lock = None
        self.storage_updated = None
        self._http_session: aiohttp.ClientSession | None = None

    def _spark_target(self) -> str:
        target = _SPARK_TARGETS.get(self.namespace)
        if target is None:
            raise ValueError(
                f"namespace {self.namespace!r} is not supported by Spark VDB "
                f"(supported: {list(_SPARK_TARGETS)})"
            )
        return target

    def _parse_search_hits(self, status: dict[str, Any]) -> list[dict[str, Any]]:
        topk = status.get("topk")
        if isinstance(topk, list) and topk:
            if isinstance(topk[0], dict):
                return topk
            return [{"id": sid, "distance": None} for sid in topk]

        results = status.get("results")
        if isinstance(results, list) and results:
            first = results[0]
            if isinstance(first, dict):
                hits = first.get("topk")
                if isinstance(hits, list) and hits:
                    return hits

        topk_ids = status.get("topk_ids") or []
        if isinstance(topk_ids, list) and topk_ids:
            if isinstance(topk_ids[0], dict):
                return topk_ids
            return [{"id": sid, "distance": None} for sid in topk_ids]
        return []

    def _open_meta_client(self) -> NanoVectorDB:
        return NanoVectorDB(
            self.embedding_func.embedding_dim,
            storage_file=self._meta_file,
        )

    def _rebuild_spark_id_mapping(self) -> None:
        client = self._meta_client
        if client is None:
            self._spark_id_to_lid = []
            return
        storage = getattr(client, "_NanoVectorDB__storage", None) or {}
        data = storage.get("data") or []
        self._spark_id_to_lid = []
        for row in data:
            if not row:
                continue
            lid = row.get("__id__")
            if lid is not None:
                self._spark_id_to_lid.append(str(lid))

    async def initialize(self) -> None:
        self.storage_updated = await get_update_flag(
            self.namespace, workspace=self.workspace
        )
        self._storage_lock = get_namespace_lock(
            self.namespace, workspace=self.workspace
        )
        self._http_session = aiohttp.ClientSession()
        if self._storage_lock is None or self.storage_updated is None:
            raise RuntimeError("shared storage lock was not initialized")
        async with self._storage_lock:
            self._meta_client = self._open_meta_client()
            self._rebuild_spark_id_mapping()
            if self.storage_updated.value:
                self.storage_updated.value = False

    async def _reload_meta_if_needed(self) -> NanoVectorDB:
        if self._storage_lock is None or self.storage_updated is None:
            raise RuntimeError("SparkVectorDBStorage.initialize() was not called")
        async with self._storage_lock:
            if self.storage_updated.value:
                logger.info(
                    f"[{self.workspace}] reloading Spark VDB meta {self.namespace}"
                )
                self._meta_client = self._open_meta_client()
                self._rebuild_spark_id_mapping()
                self.storage_updated.value = False
            assert self._meta_client is not None
            return self._meta_client

    def _format_meta_record(self, dp: dict[str, Any]) -> dict[str, Any]:
        return {
            **{k: v for k, v in dp.items() if k != "vector"},
            "id": dp.get("__id__"),
            "created_at": dp.get("__created_at__"),
        }

    def _spark_index_to_lid(self, spark_id: int) -> str | None:
        if 0 <= spark_id < len(self._spark_id_to_lid):
            return self._spark_id_to_lid[spark_id]
        return None

    async def _submit_vector_search(
        self, vector: list[float], top_k: int
    ) -> list[dict[str, Any]]:
        if self._http_session is None:
            raise RuntimeError("SparkVectorDBStorage.initialize() was not called")

        if not self._spark_workspace_name:
            raise ValueError(
                "spark_workspace_name is required for Spark vector search; "
                "set vector_db_storage_cls_kwargs['spark_workspace_name'] "
                "or SPARK_WORKSPACE_NAME"
            )

        dim = self.embedding_func.embedding_dim
        if len(vector) != dim:
            raise ValueError(
                f"query vector dim {len(vector)} != embedding_dim {dim}"
            )

        payload = {
            "workspace_name": self._spark_workspace_name,
            "target": self._spark_target(),
            "vectors": [[float(x) for x in vector]],
            "topk": int(top_k),
        }
        submit_url = f"{self._api_base}/submit_vector_search"
        timeout = aiohttp.ClientTimeout(total=self._request_timeout)
        target = payload["target"]

        logger.debug(
            f"[{self.workspace}][{self.namespace}] Spark submit_vector_search: "
            f"url={submit_url} workspace_name={self._spark_workspace_name} "
            f"target={target} topk={top_k} dim={dim}"
        )

        async with self._http_session.post(
            submit_url, json=payload, timeout=timeout
        ) as resp:
            if resp.status >= 400:
                err_body = await resp.text()
                logger.error(
                    f"[{self.workspace}][{self.namespace}] "
                    f"submit_vector_search {resp.status}: {err_body}"
                )
            resp.raise_for_status()
            body = await resp.json()
        task_id = body.get("task_id")
        if not task_id:
            raise RuntimeError(f"submit_vector_search missing task_id: {body}")

        logger.debug(
            f"[{self.workspace}][{self.namespace}] Spark task submitted: "
            f"task_id={task_id} target={target}"
        )

        status_url = f"{self._api_base}/task_status/{task_id}"
        deadline = time.monotonic() + self._max_poll_seconds
        status: dict[str, Any] = {"finished": False}
        poll_attempt = 0

        while not status.get("finished"):
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Spark vector search task {task_id} timed out after "
                    f"{self._max_poll_seconds}s"
                )
            await asyncio.sleep(self._poll_interval)
            poll_attempt += 1
            async with self._http_session.get(status_url, timeout=timeout) as resp:
                resp.raise_for_status()
                status = await resp.json()
            logger.debug(
                f"[{self.workspace}][{self.namespace}] Spark task_status poll "
                f"#{poll_attempt}: task_id={task_id} finished={status.get('finished')} "
                f"success={status.get('success')}"
            )
            if status.get("finished"):
                logger.debug(
                    f"[{self.workspace}][{self.namespace}] Spark task_status done response: "
                    f"task_id={task_id} status={status}"
                )

        if not status.get("success"):
            raise RuntimeError(f"Spark vector search failed: {status}")

        hits = self._parse_search_hits(status)
        logger.debug(
            f"[{self.workspace}][{self.namespace}] Spark task completed: "
            f"task_id={task_id} hits={len(hits)}"
        )
        return hits

    async def query(
        self, query: str, top_k: int, query_embedding: list[float] | None = None
    ) -> list[dict[str, Any]]:
        if query_embedding is not None:
            embedding: list[float] = list(query_embedding)
        else:
            emb = await self.embedding_func(
                [query], context="query", _priority=5
            )
            raw = emb[0]
            embedding = raw.tolist() if isinstance(raw, np.ndarray) else list(raw)

        await self._reload_meta_if_needed()
        logger.debug(
            f"[{self.workspace}][{self.namespace}] Spark query start: "
            f"top_k={top_k} meta_rows={len(self._spark_id_to_lid)} "
            f"query_len={len(query)} has_embedding={query_embedding is not None}"
        )
        raw_hits = await self._submit_vector_search(embedding, top_k)

        threshold = self.cosine_better_than_threshold
        lightrag_ids: list[str] = []
        distances: dict[str, float | None] = {}

        for hit in raw_hits:
            spark_id = hit.get("id")
            if spark_id is None:
                continue
            try:
                spark_idx = int(spark_id)
            except (TypeError, ValueError):
                logger.warning(f"invalid Spark hit id: {spark_id!r}")
                continue

            lid = self._spark_index_to_lid(spark_idx)
            if lid is None:
                logger.warning(
                    f"Spark id {spark_idx} has no local mapping "
                    f"(meta rows={len(self._spark_id_to_lid)})"
                )
                continue

            dist = hit.get("distance")
            if dist is not None and dist > threshold:
                continue

            if lid not in distances:
                lightrag_ids.append(lid)
                distances[lid] = dist

        if not lightrag_ids:
            logger.debug(
                f"[{self.workspace}][{self.namespace}] Spark query done: "
                f"raw_hits={len(raw_hits)} results=0 (no id passed threshold/mapping)"
            )
            return []

        meta_rows = await self.get_by_ids(lightrag_ids)
        results: list[dict[str, Any]] = []
        for lid, row in zip(lightrag_ids, meta_rows):
            if not row:
                continue
            item = dict(row)
            item["distance"] = distances.get(lid)
            results.append(item)
        logger.debug(
            f"[{self.workspace}][{self.namespace}] Spark query done: "
            f"raw_hits={len(raw_hits)} mapped_ids={len(lightrag_ids)} results={len(results)}"
        )
        return results

    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        rows = await self.get_by_ids([id])
        return rows[0] if rows else None

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any] | None]:
        if not ids:
            return []

        client = await self._reload_meta_if_needed()
        results = client.get(ids)
        result_map: dict[str, dict[str, Any]] = {}
        for dp in results:
            if not dp:
                continue
            record = self._format_meta_record(cast(dict[str, Any], dp))
            key = record.get("id")
            if key is not None:
                result_map[str(key)] = record

        return [result_map.get(str(i)) for i in ids]

    async def get_vectors_by_ids(self, ids: list[str]) -> dict[str, list[float]]:
        if not ids:
            return {}

        client = await self._reload_meta_if_needed()
        results = client.get(ids)
        vectors: dict[str, list[float]] = {}
        for row in results:
            if not row or "vector" not in row or "__id__" not in row:
                continue
            decoded = base64.b64decode(row["vector"])
            decompressed = zlib.decompress(decoded)
            vector_f16 = np.frombuffer(decompressed, dtype=np.float16)
            vectors[str(row["__id__"])] = vector_f16.astype(np.float32).tolist()
        return vectors

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        return None

    async def delete(self, ids: list[str]) -> None:
        return None

    async def delete_entity(self, entity_name: str) -> None:
        return None

    async def delete_entity_relation(self, entity_name: str) -> None:
        return None

    async def index_done_callback(self) -> bool:
        return True

    async def finalize(self) -> None:
        if self._http_session is not None:
            await self._http_session.close()
            self._http_session = None

    async def drop(self) -> dict[str, str]:
        return {
            "status": "success",
            "message": "Spark VDB remote index is not dropped by client",
        }
