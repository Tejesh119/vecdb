//! `axum` HTTP route definitions and handlers for `vecdb-server`.

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use vecdb_storage::{CollectionMeta, MetricKind, VectorRecord};

use crate::error::ApiError;
use crate::state::{AppState, CollectionStats, SearchHit, DEFAULT_EF_SEARCH};

/// Request body for `POST /collections`.
#[derive(Debug, Deserialize)]
pub struct CreateCollectionRequest {
    /// Unique collection name.
    pub name: String,
    /// Vector dimensionality.
    pub dim: usize,
    /// Distance metric (`"l2"`, `"cosine"`, or `"dot"`).
    pub metric: MetricKind,
    /// HNSW `M` parameter.
    pub m: usize,
    /// HNSW `ef_construction` parameter.
    pub ef_construction: usize,
    /// Optional default HNSW `ef_search` (defaults to `64`).
    pub ef_search: Option<usize>,
}

/// Request body for `POST /collections/{name}/vectors` (single or batch).
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum InsertVectorsRequest {
    /// Batch insert `{ "vectors": [ ... ] }`.
    Batch {
        /// Vectors to insert atomically.
        vectors: Vec<InsertVectorItem>,
    },
    /// Single vector insert `{ "id": ..., "vector": [...], "payload": ... }`.
    Single(InsertVectorItem),
}

/// Individual vector payload accepted by insert endpoints.
#[derive(Debug, Deserialize)]
pub struct InsertVectorItem {
    /// External vector ID.
    pub id: u64,
    /// Embedding values.
    pub vector: Vec<f32>,
    /// Optional arbitrary JSON metadata payload.
    pub payload: Option<Value>,
}

/// Response body for `POST /collections/{name}/vectors`.
#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct InsertVectorsResponse {
    /// Number of vectors inserted.
    pub inserted: usize,
}

/// Request body for `POST /collections/{name}/search`.
#[derive(Debug, Deserialize)]
pub struct SearchRequest {
    /// Query embedding.
    pub vector: Vec<f32>,
    /// Maximum number of nearest neighbors to return.
    pub k: usize,
    /// Optional per-query `ef_search` override.
    pub ef_search: Option<usize>,
}

/// Response body for `POST /collections/{name}/search`.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct SearchResponse {
    /// Ranked search results (lower distance is closer).
    pub results: Vec<SearchHit>,
}

/// Response body for `DELETE /collections/{name}/vectors/{id}`.
#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeleteResponse {
    /// Always `true` when HTTP 200 is returned.
    pub deleted: bool,
    /// Deleted vector ID.
    pub id: u64,
}

/// Response body for `GET /health`.
#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct HealthResponse {
    /// Server health status (`"ok"`).
    pub status: String,
}

/// Builds the full `axum` [`Router`] wired to `state`.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/collections", post(create_collection))
        .route("/collections/{name}/vectors", post(insert_vectors))
        .route("/collections/{name}/search", post(search_vectors))
        .route(
            "/collections/{name}/vectors/{id}",
            get(get_vector).delete(delete_vector),
        )
        .route("/collections/{name}/stats", get(collection_stats))
        .with_state(state)
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".to_string(),
    })
}

async fn create_collection(
    State(state): State<AppState>,
    Json(req): Json<CreateCollectionRequest>,
) -> Result<(StatusCode, Json<CollectionStats>), ApiError> {
    let meta = CollectionMeta {
        name: req.name,
        dim: req.dim,
        metric: req.metric,
        m: req.m,
        ef_construction: req.ef_construction,
        ef_search: req.ef_search.unwrap_or(DEFAULT_EF_SEARCH),
    };
    let mut db = state
        .db
        .write()
        .map_err(|_| ApiError::Internal("database write lock poisoned".to_string()))?;
    let stats = db.create_collection(meta)?;
    Ok((StatusCode::CREATED, Json(stats)))
}

async fn insert_vectors(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<InsertVectorsRequest>,
) -> Result<(StatusCode, Json<InsertVectorsResponse>), ApiError> {
    let records: Vec<VectorRecord> = match req {
        InsertVectorsRequest::Single(item) => vec![VectorRecord {
            id: item.id,
            vector: item.vector,
            payload: item.payload,
        }],
        InsertVectorsRequest::Batch { vectors } => vectors
            .into_iter()
            .map(|item| VectorRecord {
                id: item.id,
                vector: item.vector,
                payload: item.payload,
            })
            .collect(),
    };
    let mut db = state
        .db
        .write()
        .map_err(|_| ApiError::Internal("database write lock poisoned".to_string()))?;
    let inserted = db.insert_vectors(&name, records)?;
    Ok((
        StatusCode::CREATED,
        Json(InsertVectorsResponse { inserted }),
    ))
}

async fn search_vectors(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<SearchRequest>,
) -> Result<Json<SearchResponse>, ApiError> {
    let db = state
        .db
        .read()
        .map_err(|_| ApiError::Internal("database read lock poisoned".to_string()))?;
    let results = db.search(&name, &req.vector, req.k, req.ef_search)?;
    Ok(Json(SearchResponse { results }))
}

async fn get_vector(
    State(state): State<AppState>,
    Path((name, id)): Path<(String, u64)>,
) -> Result<Json<VectorRecord>, ApiError> {
    let db = state
        .db
        .read()
        .map_err(|_| ApiError::Internal("database read lock poisoned".to_string()))?;
    let record = db.get_vector(&name, id)?;
    Ok(Json(record))
}

async fn delete_vector(
    State(state): State<AppState>,
    Path((name, id)): Path<(String, u64)>,
) -> Result<Json<DeleteResponse>, ApiError> {
    let mut db = state
        .db
        .write()
        .map_err(|_| ApiError::Internal("database write lock poisoned".to_string()))?;
    db.delete_vector(&name, id)?;
    Ok(Json(DeleteResponse { deleted: true, id }))
}

async fn collection_stats(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<CollectionStats>, ApiError> {
    let db = state
        .db
        .read()
        .map_err(|_| ApiError::Internal("database read lock poisoned".to_string()))?;
    let stats = db.stats(&name)?;
    Ok(Json(stats))
}
