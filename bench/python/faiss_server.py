"""Minimal FastAPI server wrapping faiss.IndexHNSWFlat for Level B HTTP benchmarks."""

from __future__ import annotations

from typing import Any

import faiss
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="faiss-baseline-server")
COLLECTIONS: dict[str, dict[str, Any]] = {}


class CreateCollectionReq(BaseModel):
    name: str
    dim: int
    metric: str = "l2"
    m: int = 16
    ef_construction: int = 200
    ef_search: int = 64


class VectorItem(BaseModel):
    id: int
    vector: list[float]
    payload: dict[str, Any] | None = None


class BatchInsertReq(BaseModel):
    vectors: list[VectorItem]


class SearchReq(BaseModel):
    vector: list[float]
    k: int = 10
    ef_search: int | None = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/collections", status_code=201)
def create_collection(req: CreateCollectionReq) -> dict[str, Any]:
    if req.name in COLLECTIONS:
        raise HTTPException(status_code=409, detail="collection already exists")
    index = faiss.IndexHNSWFlat(req.dim, req.m, faiss.METRIC_L2)
    index.hnsw.efConstruction = req.ef_construction
    index.hnsw.efSearch = req.ef_search
    COLLECTIONS[req.name] = {
        "index": index,
        "dim": req.dim,
        "ids": [],
        "ef_search": req.ef_search,
    }
    return {"name": req.name, "dim": req.dim, "m": req.m, "ef_construction": req.ef_construction}


@app.post("/collections/{name}/vectors", status_code=201)
def insert_vectors(name: str, req: BatchInsertReq) -> dict[str, int]:
    col = COLLECTIONS.get(name)
    if col is None:
        raise HTTPException(status_code=404, detail="collection not found")
    mat = np.ascontiguousarray([it.vector for it in req.vectors], dtype=np.float32)
    col["index"].add(mat)
    col["ids"].extend(it.id for it in req.vectors)
    return {"inserted": len(req.vectors)}


@app.post("/collections/{name}/search")
def search(name: str, req: SearchReq) -> dict[str, Any]:
    col = COLLECTIONS.get(name)
    if col is None:
        raise HTTPException(status_code=404, detail="collection not found")
    index = col["index"]
    if req.ef_search is not None:
        index.hnsw.efSearch = req.ef_search
    q = np.ascontiguousarray([req.vector], dtype=np.float32)
    dists, idxs = index.search(q, req.k)
    ids_map = col["ids"]
    results = []
    for d, i in zip(dists[0].tolist(), idxs[0].tolist()):
        if i >= 0:
            results.append({"id": ids_map[i], "distance": float(d)})
    return {"results": results}
