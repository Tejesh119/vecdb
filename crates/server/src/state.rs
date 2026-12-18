//! Shared database state backed by `Arc<RwLock<Database>>` and `vecdb-storage`.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use vecdb_hnsw::{validate_vector, DistanceMetric, HnswConfig, HnswIndex, VecDbError};
use vecdb_storage::{
    CollectionMeta, CollectionSnapshot, MetricKind, StorageEngine, VectorRecord, WalOp,
};

use crate::error::ApiError;

/// Default `ef_search` when not specified on collection creation.
pub const DEFAULT_EF_SEARCH: usize = 64;

/// Default number of WAL operations between automatic snapshots.
pub const DEFAULT_SNAPSHOT_EVERY: usize = 1_000;

/// Converts persistence [`MetricKind`] into index [`DistanceMetric`].
pub fn to_distance_metric(kind: MetricKind) -> DistanceMetric {
    match kind {
        MetricKind::L2 => DistanceMetric::L2,
        MetricKind::Cosine => DistanceMetric::Cosine,
        MetricKind::Dot => DistanceMetric::Dot,
    }
}

/// Converts index [`DistanceMetric`] into persistence [`MetricKind`].
pub fn to_metric_kind(metric: DistanceMetric) -> MetricKind {
    match metric {
        DistanceMetric::L2 => MetricKind::L2,
        DistanceMetric::Cosine => MetricKind::Cosine,
        DistanceMetric::Dot => MetricKind::Dot,
    }
}

/// Public statistics snapshot for a collection.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CollectionStats {
    /// Collection name.
    pub name: String,
    /// Vector dimensionality.
    pub dim: usize,
    /// Distance metric.
    pub metric: MetricKind,
    /// HNSW `M` parameter.
    pub m: usize,
    /// HNSW `ef_construction` parameter.
    pub ef_construction: usize,
    /// Default HNSW `ef_search` parameter.
    pub ef_search: usize,
    /// Number of live vectors.
    pub count: usize,
    /// Number of deleted tombstones retained in the graph.
    pub deleted_count: usize,
    /// Total allocated slots (live + tombstones).
    pub total_slots: usize,
    /// Highest graph layer index.
    pub max_level: usize,
}

/// Search hit returned by the REST API.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SearchHit {
    /// Vector ID.
    pub id: u64,
    /// Distance from query (lower is closer).
    pub distance: f32,
    /// Optional metadata payload attached to the vector.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload: Option<Value>,
}

/// Single in-memory collection holding its HNSW index and optional JSON payloads.
#[derive(Debug)]
pub struct Collection {
    meta: CollectionMeta,
    index: HnswIndex,
    payloads: HashMap<u64, Value>,
    live_ids: HashSet<u64>,
}

impl Collection {
    fn new(meta: CollectionMeta) -> Result<Self, ApiError> {
        let cfg = HnswConfig::new(
            meta.dim,
            to_distance_metric(meta.metric),
            meta.m,
            meta.ef_construction,
            meta.ef_search,
        );
        let index = HnswIndex::new(cfg)?;
        Ok(Self {
            meta,
            index,
            payloads: HashMap::new(),
            live_ids: HashSet::new(),
        })
    }

    fn apply_insert(&mut self, record: &VectorRecord) -> Result<(), VecDbError> {
        self.index.insert(record.id, &record.vector)?;
        self.live_ids.insert(record.id);
        if let Some(ref p) = record.payload {
            self.payloads.insert(record.id, p.clone());
        } else {
            self.payloads.remove(&record.id);
        }
        Ok(())
    }

    fn apply_delete(&mut self, id: u64) -> bool {
        let removed = self.index.delete(id);
        if removed {
            self.live_ids.remove(&id);
            self.payloads.remove(&id);
        }
        removed
    }

    fn snapshot(&self) -> CollectionSnapshot {
        let mut ids: Vec<u64> = self.live_ids.iter().copied().collect();
        ids.sort_unstable();
        let vectors = ids
            .into_iter()
            .filter_map(|id| {
                self.index.get(id).map(|vec_slice| VectorRecord {
                    id,
                    vector: vec_slice.to_vec(),
                    payload: self.payloads.get(&id).cloned(),
                })
            })
            .collect();
        CollectionSnapshot {
            meta: self.meta.clone(),
            vectors,
        }
    }

    fn stats(&self) -> CollectionStats {
        CollectionStats {
            name: self.meta.name.clone(),
            dim: self.meta.dim,
            metric: self.meta.metric,
            m: self.meta.m,
            ef_construction: self.meta.ef_construction,
            ef_search: self.meta.ef_search,
            count: self.index.len(),
            deleted_count: self.index.deleted_count(),
            total_slots: self.index.total_slots(),
            max_level: self.index.max_level(),
        }
    }
}

/// Core multi-collection database managing indexes and optional durable storage.
#[derive(Debug)]
pub struct Database {
    collections: HashMap<String, Collection>,
    storage: Option<StorageEngine>,
    snapshot_every: usize,
}

impl Database {
    /// Creates an ephemeral in-memory database (used in unit tests).
    pub fn in_memory() -> Self {
        Self {
            collections: HashMap::new(),
            storage: None,
            snapshot_every: DEFAULT_SNAPSHOT_EVERY,
        }
    }

    /// Opens a persistent database rooted at `data_dir`, restoring snapshot and WAL.
    pub fn open(data_dir: impl AsRef<Path>, snapshot_every: usize) -> Result<Self, ApiError> {
        let (engine, state) = StorageEngine::open(data_dir.as_ref())?;
        let mut db = Self {
            collections: HashMap::new(),
            storage: Some(engine),
            snapshot_every: snapshot_every.max(1),
        };

        if let Some(snap) = state.snapshot {
            for col_snap in snap.collections {
                let name = col_snap.meta.name.clone();
                let mut col = Collection::new(col_snap.meta)?;
                for rec in &col_snap.vectors {
                    col.apply_insert(rec)?;
                }
                db.collections.insert(name, col);
            }
        }

        for rec in state.trailing_ops {
            match rec.op {
                WalOp::CreateCollection { meta } => {
                    let name = meta.name.clone();
                    if let std::collections::hash_map::Entry::Vacant(e) = db.collections.entry(name)
                    {
                        e.insert(Collection::new(meta)?);
                    }
                }
                WalOp::Insert { collection, record } => {
                    if let Some(col) = db.collections.get_mut(&collection) {
                        let _ = col.apply_insert(&record);
                    }
                }
                WalOp::Delete { collection, id } => {
                    if let Some(col) = db.collections.get_mut(&collection) {
                        let _ = col.apply_delete(id);
                    }
                }
            }
        }

        Ok(db)
    }

    /// Creates a new collection and persists it to WAL.
    pub fn create_collection(&mut self, meta: CollectionMeta) -> Result<CollectionStats, ApiError> {
        if meta.name.trim().is_empty() {
            return Err(ApiError::BadRequest(
                "collection name must not be empty".to_string(),
            ));
        }
        if self.collections.contains_key(&meta.name) {
            return Err(ApiError::Conflict(format!(
                "collection '{}' already exists",
                meta.name
            )));
        }
        let col = Collection::new(meta.clone())?;
        let stats = col.stats();
        if let Some(ref mut engine) = self.storage {
            engine.append(&WalOp::CreateCollection { meta: meta.clone() })?;
        }
        self.collections.insert(meta.name, col);
        self.maybe_snapshot()?;
        Ok(stats)
    }

    /// Atomically validates and inserts one or more vectors into `name`.
    pub fn insert_vectors(
        &mut self,
        name: &str,
        records: Vec<VectorRecord>,
    ) -> Result<usize, ApiError> {
        if records.is_empty() {
            return Err(ApiError::BadRequest(
                "vectors batch must not be empty".to_string(),
            ));
        }
        let col = self
            .collections
            .get(name)
            .ok_or_else(|| ApiError::NotFound(format!("collection '{name}' not found")))?;

        // Validate the entire batch before mutating WAL or in-memory index.
        let mut seen_in_batch = HashSet::with_capacity(records.len());
        for rec in &records {
            validate_vector(&rec.vector, col.meta.dim)?;
            if col.index.contains(rec.id) || !seen_in_batch.insert(rec.id) {
                return Err(ApiError::Conflict(format!(
                    "duplicate vector id: {}",
                    rec.id
                )));
            }
        }

        // Persist to WAL first, then apply to HNSW index.
        if let Some(ref mut engine) = self.storage {
            for rec in &records {
                engine.append(&WalOp::Insert {
                    collection: name.to_string(),
                    record: rec.clone(),
                })?;
            }
        }

        let col_mut = self
            .collections
            .get_mut(name)
            .ok_or_else(|| ApiError::NotFound(format!("collection '{name}' not found")))?;
        for rec in &records {
            col_mut.apply_insert(rec)?;
        }

        self.maybe_snapshot()?;
        Ok(records.len())
    }

    /// Searches `name` for up to `k` approximate nearest neighbors.
    pub fn search(
        &self,
        name: &str,
        query: &[f32],
        k: usize,
        ef_search: Option<usize>,
    ) -> Result<Vec<SearchHit>, ApiError> {
        let col = self
            .collections
            .get(name)
            .ok_or_else(|| ApiError::NotFound(format!("collection '{name}' not found")))?;
        let ef = ef_search.unwrap_or(col.meta.ef_search);
        let hits = col.index.search_with_ef(query, k, ef)?;
        Ok(hits
            .into_iter()
            .map(|r| SearchHit {
                id: r.id,
                distance: r.distance,
                payload: col.payloads.get(&r.id).cloned(),
            })
            .collect())
    }

    /// Fetches a single live vector and optional payload by ID.
    pub fn get_vector(&self, name: &str, id: u64) -> Result<VectorRecord, ApiError> {
        let col = self
            .collections
            .get(name)
            .ok_or_else(|| ApiError::NotFound(format!("collection '{name}' not found")))?;
        let vec_slice = col
            .index
            .get(id)
            .ok_or_else(|| ApiError::NotFound(format!("vector {id} not found in '{name}'")))?;
        Ok(VectorRecord {
            id,
            vector: vec_slice.to_vec(),
            payload: col.payloads.get(&id).cloned(),
        })
    }

    /// Deletes a live vector by ID (tombstone) and logs the deletion to WAL.
    pub fn delete_vector(&mut self, name: &str, id: u64) -> Result<(), ApiError> {
        let col = self
            .collections
            .get(name)
            .ok_or_else(|| ApiError::NotFound(format!("collection '{name}' not found")))?;
        if !col.index.contains(id) {
            return Err(ApiError::NotFound(format!(
                "vector {id} not found in '{name}'"
            )));
        }

        if let Some(ref mut engine) = self.storage {
            engine.append(&WalOp::Delete {
                collection: name.to_string(),
                id,
            })?;
        }

        if let Some(col_mut) = self.collections.get_mut(name) {
            col_mut.apply_delete(id);
        }
        self.maybe_snapshot()?;
        Ok(())
    }

    /// Returns statistics for collection `name`.
    pub fn stats(&self, name: &str) -> Result<CollectionStats, ApiError> {
        let col = self
            .collections
            .get(name)
            .ok_or_else(|| ApiError::NotFound(format!("collection '{name}' not found")))?;
        Ok(col.stats())
    }

    /// Forces an immediate atomic snapshot of all collections (no-op if in-memory).
    pub fn flush_snapshot(&mut self) -> Result<Option<u64>, ApiError> {
        if self.storage.is_none() {
            return Ok(None);
        }
        let snapshots = self.build_snapshots();
        if let Some(ref mut engine) = self.storage {
            let seq = engine.save_snapshot(snapshots)?;
            Ok(Some(seq))
        } else {
            Ok(None)
        }
    }

    fn build_snapshots(&self) -> Vec<CollectionSnapshot> {
        let mut names: Vec<&String> = self.collections.keys().collect();
        names.sort();
        names
            .into_iter()
            .filter_map(|name| self.collections.get(name).map(Collection::snapshot))
            .collect()
    }

    fn maybe_snapshot(&mut self) -> Result<(), ApiError> {
        let should_snap = self
            .storage
            .as_ref()
            .is_some_and(|e| e.ops_since_snapshot() >= self.snapshot_every);
        if should_snap {
            let _ = self.flush_snapshot()?;
        }
        Ok(())
    }
}

/// Shared thread-safe handle injected into `axum` handlers.
#[derive(Clone, Debug)]
pub struct AppState {
    /// Reader-writer locked database state.
    pub db: Arc<RwLock<Database>>,
}

impl AppState {
    /// Wraps a [`Database`] inside `Arc<RwLock<...>>`.
    pub fn new(db: Database) -> Self {
        Self {
            db: Arc::new(RwLock::new(db)),
        }
    }
}
