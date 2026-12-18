# Milestone 5 — REST API (`axum` + `tokio`): Requirements & Design

## Goal
Expose `vecdb` over HTTP using `axum` + `tokio`, backed by `Arc<RwLock<Database>>`
and wired to `vecdb-storage` (WAL append on mutations, automatic periodic
snapshots, startup crash recovery).

## Endpoints
- `GET    /health`                          -> `200 { status: "ok" }`
- `POST   /collections`                     `{ name, dim, metric, m, ef_construction, ef_search? }` -> `201`
- `POST   /collections/{name}/vectors`      `{ id, vector, payload? }` or `{ vectors: [...] }` -> `201`
- `POST   /collections/{name}/search`       `{ vector, k, ef_search? }` -> `200`
- `GET    /collections/{name}/vectors/{id}` -> `200` / `404`
- `DELETE /collections/{name}/vectors/{id}` -> `200` / `404`
- `GET    /collections/{name}/stats`        -> `200` / `404`

## Acceptance Criteria
- [ ] All 6 required endpoints + `/health` implemented using `axum 0.8`.
- [ ] `POST /collections/{name}/vectors` accepts both single vector and batch
      `{ "vectors": [...] }` payloads cleanly.
- [ ] Batch insert validates every record before mutating index/WAL so invalid
      batches fail atomically with `400`/`409`.
- [ ] Every mutation appends durably to WAL and triggers a snapshot when
      `ops_since_snapshot >= snapshot_every`.
- [ ] Structured JSON errors with accurate HTTP status codes (`400`, `404`,
      `409`, `500`).
- [ ] Integration tests (`crates/server/tests/api.rs`) cover every endpoint,
      error path, batch insert, payload roundtrip, deletion, stats, and
      full disk restart recovery.
- [ ] Quality gate passes; merged to `main`, tagged `v0.5.0`, and pushed.
