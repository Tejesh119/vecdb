//! Integration tests comparing `HnswIndex` against `FlatIndex` (recall oracle)
//! and verifying safe concurrent access under `Arc<RwLock<HnswIndex>>`.

use std::collections::HashSet;
use std::sync::{Arc, RwLock};
use std::thread;

use vecdb_hnsw::{DistanceMetric, FlatIndex, HnswConfig, HnswIndex};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    fn random_vec(&mut self, dim: usize) -> Vec<f32> {
        (0..dim).map(|_| self.next_f32()).collect()
    }
}

fn measure_recall_at_k(
    metric: DistanceMetric,
    n: usize,
    dim: usize,
    queries: usize,
    k: usize,
) -> f64 {
    let mut rng = SplitMix64(0x1234_5678_9ABC_DEF0);
    let mut flat = FlatIndex::new(dim, metric).expect("valid flat index");
    let mut hnsw = HnswIndex::with_seed(HnswConfig::new(dim, metric, 16, 200, 128), 0xDEAD_BEEF)
        .expect("valid hnsw index");

    for id in 0..n as u64 {
        let v = rng.random_vec(dim);
        flat.insert(id, &v).expect("flat insert");
        hnsw.insert(id, &v).expect("hnsw insert");
    }

    let mut total_hits = 0usize;
    for _ in 0..queries {
        let q = rng.random_vec(dim);
        let exact: HashSet<u64> = flat
            .search(&q, k)
            .expect("flat search")
            .into_iter()
            .map(|r| r.id)
            .collect();
        let approx = hnsw.search(&q, k).expect("hnsw search");
        assert_eq!(approx.len(), k);
        let hits = approx.iter().filter(|r| exact.contains(&r.id)).count();
        total_hits += hits;
    }

    (total_hits as f64) / ((queries * k) as f64)
}

#[test]
fn hnsw_recall_at_10_meets_threshold_l2() {
    let recall = measure_recall_at_k(DistanceMetric::L2, 1_000, 32, 100, 10);
    println!("HNSW L2 recall@10 (n=1000, d=32, M=16, efc=200, efs=128): {recall:.4}");
    assert!(
        recall >= 0.95,
        "expected L2 recall@10 >= 0.95, got {recall:.4}"
    );
}

#[test]
fn hnsw_recall_at_10_meets_threshold_cosine() {
    let recall = measure_recall_at_k(DistanceMetric::Cosine, 1_000, 32, 100, 10);
    println!("HNSW Cosine recall@10 (n=1000, d=32, M=16, efc=200, efs=128): {recall:.4}");
    assert!(
        recall >= 0.95,
        "expected Cosine recall@10 >= 0.95, got {recall:.4}"
    );
}

#[test]
fn concurrent_readers_and_writer_no_panic_or_deadlock() {
    let dim = 16;
    let initial = 100u64;
    let extra = 200u64;

    let mut rng = SplitMix64(0xCAFE_BABE_0001_0002);
    let mut index = HnswIndex::with_seed(HnswConfig::new(dim, DistanceMetric::L2, 16, 64, 32), 7)
        .expect("valid hnsw index");
    for id in 0..initial {
        index.insert(id, &rng.random_vec(dim)).expect("seed insert");
    }

    let shared = Arc::new(RwLock::new(index));
    let mut handles = Vec::new();

    // Writer thread inserting additional vectors.
    let writer_index = Arc::clone(&shared);
    handles.push(thread::spawn(move || {
        let mut wrng = SplitMix64(0xFEED_FACE_1111_2222);
        for id in initial..(initial + extra) {
            let v = wrng.random_vec(dim);
            let mut guard = writer_index.write().expect("write lock");
            guard.insert(id, &v).expect("concurrent insert");
        }
    }));

    // Reader threads executing searches while inserts happen.
    for reader_id in 0..4u64 {
        let reader_index = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            let mut rrng = SplitMix64(0xABCD_0000_0000_0000 ^ reader_id);
            for _ in 0..50 {
                let q = rrng.random_vec(dim);
                let guard = reader_index.read().expect("read lock");
                let hits = guard.search(&q, 10).expect("concurrent search");
                assert!(!hits.is_empty());
                assert!(hits.len() <= 10);
                for pair in hits.windows(2) {
                    assert!(pair[0].distance <= pair[1].distance);
                }
            }
        }));
    }

    for h in handles {
        h.join().expect("thread joined without panic");
    }

    let final_guard = shared.read().expect("final read lock");
    assert_eq!(final_guard.len(), (initial + extra) as usize);
}

#[test]
fn hnsw_recall_at_10_after_50_percent_deletions() {
    let n = 1_000usize;
    let dim = 32usize;
    let queries = 100usize;
    let k = 10usize;

    let mut rng = SplitMix64(0x9876_5432_10FE_DCBA);
    let mut flat = FlatIndex::new(dim, DistanceMetric::L2).expect("valid flat index");
    let mut hnsw = HnswIndex::with_seed(
        HnswConfig::new(dim, DistanceMetric::L2, 16, 200, 128),
        0xBEEF_CAFE,
    )
    .expect("valid hnsw index");

    for id in 0..n as u64 {
        let v = rng.random_vec(dim);
        flat.insert(id, &v).expect("flat insert");
        hnsw.insert(id, &v).expect("hnsw insert");
    }

    // Delete 50% of vectors (all even IDs).
    for id in (0..n as u64).step_by(2) {
        assert!(flat.delete(id));
        assert!(hnsw.delete(id));
    }
    assert_eq!(hnsw.len(), n / 2);
    assert_eq!(hnsw.deleted_count(), n / 2);

    let mut total_hits = 0usize;
    for _ in 0..queries {
        let q = rng.random_vec(dim);
        let exact: HashSet<u64> = flat
            .search(&q, k)
            .expect("flat search")
            .into_iter()
            .map(|r| r.id)
            .collect();
        let approx = hnsw.search(&q, k).expect("hnsw search");
        assert_eq!(approx.len(), k);
        assert!(approx.iter().all(|r| r.id % 2 == 1), "returned deleted id");
        total_hits += approx.iter().filter(|r| exact.contains(&r.id)).count();
    }

    let recall = (total_hits as f64) / ((queries * k) as f64);
    println!("HNSW L2 recall@10 after 50% deletes: {recall:.4}");
    assert!(
        recall >= 0.95,
        "expected recall@10 >= 0.95 after 50% deletions, got {recall:.4}"
    );
}

#[test]
fn hnsw_recall_at_10_on_clustered_dataset() {
    let clusters = 10usize;
    let per_cluster = 100usize;
    let dim = 32usize;
    let queries = 100usize;
    let k = 10usize;

    let mut rng = SplitMix64(0x4242_4242_1337_1337);
    let centers: Vec<Vec<f32>> = (0..clusters)
        .map(|_| rng.random_vec(dim).into_iter().map(|x| x * 10.0).collect())
        .collect();

    let mut flat = FlatIndex::new(dim, DistanceMetric::L2).expect("valid flat index");
    let mut hnsw = HnswIndex::with_seed(
        HnswConfig::new(dim, DistanceMetric::L2, 16, 128, 64),
        0xCAFE_1234,
    )
    .expect("valid hnsw index");

    let mut id = 0u64;
    for center in &centers {
        for _ in 0..per_cluster {
            let v: Vec<f32> = center.iter().map(|&c| c + rng.next_f32() * 0.5).collect();
            flat.insert(id, &v).expect("flat insert");
            hnsw.insert(id, &v).expect("hnsw insert");
            id += 1;
        }
    }

    let mut total_hits = 0usize;
    for qi in 0..queries {
        let center = &centers[qi % clusters];
        let q: Vec<f32> = center.iter().map(|&c| c + rng.next_f32() * 0.5).collect();
        let exact: HashSet<u64> = flat
            .search(&q, k)
            .expect("flat search")
            .into_iter()
            .map(|r| r.id)
            .collect();
        let approx = hnsw.search(&q, k).expect("hnsw search");
        assert_eq!(approx.len(), k);
        total_hits += approx.iter().filter(|r| exact.contains(&r.id)).count();
    }

    let recall = (total_hits as f64) / ((queries * k) as f64);
    println!("HNSW clustered L2 recall@10 (10 clusters x 100, d=32): {recall:.4}");
    assert!(
        recall >= 0.95,
        "expected clustered recall@10 >= 0.95, got {recall:.4}"
    );
}
