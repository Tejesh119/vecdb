//! Pure vector indexing library for `vecdb`.
//!
//! Contains distance metrics, a brute-force flat index (used as the recall
//! correctness oracle), and an HNSW (Hierarchical Navigable Small World)
//! index implemented from scratch. This crate performs no I/O.

#![deny(clippy::unwrap_used)]
#![warn(missing_docs)]
