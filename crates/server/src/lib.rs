//! REST API server library for `vecdb` built with `axum` and `tokio`.

#![deny(clippy::unwrap_used)]
#![warn(missing_docs)]

pub mod error;
pub mod routes;
pub mod state;

pub use error::ApiError;
pub use routes::{
    build_router, CreateCollectionRequest, DeleteResponse, HealthResponse, InsertVectorItem,
    InsertVectorsRequest, InsertVectorsResponse, SearchRequest, SearchResponse,
};
pub use state::{
    to_distance_metric, to_metric_kind, AppState, CollectionStats, Database, SearchHit,
    DEFAULT_EF_SEARCH, DEFAULT_SNAPSHOT_EVERY,
};
