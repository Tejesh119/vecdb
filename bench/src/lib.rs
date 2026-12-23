//! Shared benchmark helpers (recall, percentiles, CSV formatting) for `vecdb-bench`.
//!
//! Run micro-benchmarks with `cargo bench -p vecdb-bench --bench hnsw_bench`.

use std::collections::HashSet;

/// A single row of `results/level_a.csv`.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelARow {
    /// Engine name (e.g. `vecdb`, `faiss`, `hnswlib`).
    pub system: String,
    /// Dataset label (e.g. `sift100k`, `sift1m`).
    pub dataset: String,
    /// `ef_search` parameter.
    pub ef: usize,
    /// Repeat index (1-based).
    pub run: usize,
    /// Number of query threads.
    pub threads: usize,
    /// Recall@k in `[0.0, 1.0]`.
    pub recall: f64,
    /// Throughput in queries/sec.
    pub qps: f64,
    /// Median query latency in milliseconds.
    pub p50_ms: f64,
    /// 95th-percentile query latency in milliseconds.
    pub p95_ms: f64,
    /// 99th-percentile query latency in milliseconds.
    pub p99_ms: f64,
    /// Index build time in seconds.
    pub build_s: f64,
    /// Index RSS delta (`rss_after_build - rss_before_build`) in MB.
    pub rss_mb: f64,
    /// Whether thermal/clock throttling was detected during the run.
    pub throttled: bool,
}

/// CSV header for `results/level_a.csv`.
pub const LEVEL_A_HEADER: &str =
    "system,dataset,ef,run,threads,recall,qps,p50_ms,p95_ms,p99_ms,build_s,rss_mb,throttled";

/// Computes recall@k for a single query result against the ground-truth ID slice.
pub fn compute_recall(predicted: &[u64], truth: &[u32], k: usize) -> f64 {
    if k == 0 || truth.is_empty() {
        return 0.0;
    }
    let truth_set: HashSet<u64> = truth.iter().take(k).map(|&id| id as u64).collect();
    let hits = predicted
        .iter()
        .take(k)
        .filter(|id| truth_set.contains(id))
        .count();
    (hits as f64) / (k.min(truth_set.len()) as f64)
}

/// Computes percentile `p` (`0.0..=1.0`) from an already-sorted slice using linear interpolation.
pub fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - (lo as f64);
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

/// Formats a [`LevelARow`] as a single CSV line (without trailing newline).
pub fn format_level_a_row(row: &LevelARow) -> String {
    format!(
        "{},{},{},{},{},{:.6},{:.2},{:.4},{:.4},{:.4},{:.4},{:.2},{}",
        row.system,
        row.dataset,
        row.ef,
        row.run,
        row.threads,
        row.recall,
        row.qps,
        row.p50_ms,
        row.p95_ms,
        row.p99_ms,
        row.build_s,
        row.rss_mb,
        row.throttled,
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn compute_recall_matches_hand_examples() {
        assert_eq!(compute_recall(&[1, 2, 3, 4], &[1, 2, 3, 4], 4), 1.0);
        assert_eq!(compute_recall(&[1, 9, 3, 8], &[1, 2, 3, 4], 4), 0.5);
        assert_eq!(compute_recall(&[5, 6, 7, 8], &[1, 2, 3, 4], 4), 0.0);
        assert_eq!(compute_recall(&[], &[1, 2], 0), 0.0);
        assert_eq!(compute_recall(&[1, 2], &[], 2), 0.0);
        // Only considers top-k predicted items.
        assert_eq!(compute_recall(&[9, 8, 1], &[1, 2], 2), 0.0);
    }

    #[test]
    fn percentile_sorted_interpolates_accurately() {
        let vals = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert!((percentile_sorted(&vals, 0.0) - 1.0).abs() < 1e-9);
        assert!((percentile_sorted(&vals, 0.5) - 3.0).abs() < 1e-9);
        assert!((percentile_sorted(&vals, 0.25) - 2.0).abs() < 1e-9);
        assert!((percentile_sorted(&vals, 0.95) - 4.8).abs() < 1e-9);
        assert!((percentile_sorted(&vals, 1.0) - 5.0).abs() < 1e-9);
        assert_eq!(percentile_sorted(&[], 0.5), 0.0);
        assert_eq!(percentile_sorted(&[42.0], 0.99), 42.0);
    }

    #[test]
    fn format_level_a_row_matches_schema() {
        let row = LevelARow {
            system: "vecdb".to_string(),
            dataset: "sift100k".to_string(),
            ef: 80,
            run: 1,
            threads: 1,
            recall: 0.985,
            qps: 12345.678,
            p50_ms: 0.08,
            p95_ms: 0.12,
            p99_ms: 0.15,
            build_s: 5.5,
            rss_mb: 72.25,
            throttled: false,
        };
        assert_eq!(
            format_level_a_row(&row),
            "vecdb,sift100k,80,1,1,0.985000,12345.68,0.0800,0.1200,0.1500,5.5000,72.25,false"
        );
    }
}
