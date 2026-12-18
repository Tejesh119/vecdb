//! Pure vector indexing library for `vecdb`.
//!
//! Contains distance metrics, a brute-force flat index (used as the recall
//! correctness oracle), and an HNSW (Hierarchical Navigable Small World)
//! index implemented from scratch. This crate performs no I/O.

#![deny(clippy::unwrap_used)]
#![warn(missing_docs)]

pub mod distance;
pub mod error;
pub mod flat;
pub mod hnsw;

pub use distance::{validate_vector, DistanceMetric};
pub use error::VecDbError;
pub use flat::{FlatIndex, SearchResult};
pub use hnsw::{HnswConfig, HnswIndex, SearchScratch};
