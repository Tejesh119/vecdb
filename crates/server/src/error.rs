//! Error types and HTTP status mapping for `vecdb-server`.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Serialize;
use thiserror::Error;
use vecdb_hnsw::VecDbError;
use vecdb_storage::StorageError;

/// API error returned by REST handlers and database operations.
#[derive(Debug, Error)]
pub enum ApiError {
    /// Invalid request parameter or vector input.
    #[error("{0}")]
    BadRequest(String),

    /// Requested collection or vector was not found.
    #[error("{0}")]
    NotFound(String),

    /// Resource already exists (collection or duplicate live vector ID).
    #[error("{0}")]
    Conflict(String),

    /// Internal persistence or runtime failure.
    #[error("{0}")]
    Internal(String),
}

impl From<VecDbError> for ApiError {
    fn from(err: VecDbError) -> Self {
        match err {
            VecDbError::DuplicateId(_) => ApiError::Conflict(err.to_string()),
            VecDbError::InvalidDimension(_)
            | VecDbError::DimensionMismatch { .. }
            | VecDbError::NonFiniteValue { .. }
            | VecDbError::InvalidConfig { .. }
            | VecDbError::CapacityExceeded => ApiError::BadRequest(err.to_string()),
        }
    }
}

impl From<StorageError> for ApiError {
    fn from(err: StorageError) -> Self {
        ApiError::Internal(err.to_string())
    }
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = match self {
            ApiError::BadRequest(_) => StatusCode::BAD_REQUEST,
            ApiError::NotFound(_) => StatusCode::NOT_FOUND,
            ApiError::Conflict(_) => StatusCode::CONFLICT,
            ApiError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (
            status,
            Json(ErrorBody {
                error: self.to_string(),
            }),
        )
            .into_response()
    }
}
