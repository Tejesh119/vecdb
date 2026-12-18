//! Persistence layer for `vecdb`.
//!
//! Provides a write-ahead log (WAL) and periodic snapshots so collections
//! and indexed vectors survive process restarts.

#![deny(clippy::unwrap_used)]
#![warn(missing_docs)]
