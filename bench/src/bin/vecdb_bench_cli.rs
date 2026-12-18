//! CLI benchmark runner for `vecdb-hnsw` invoked by `bench/compare.py`.
//!
//! Reads raw little-endian `train.f32`, `test.f32`, and `neighbors.u32` files,
//! builds an `HnswIndex`, sweeps `ef_search` values, and prints JSON metrics.

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use serde::Serialize;
use vecdb_hnsw::{DistanceMetric, HnswConfig, HnswIndex, SearchScratch};

#[derive(Serialize)]
struct SweepPoint {
    ef_search: usize,
    recall: f64,
    qps: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
}

#[derive(Serialize)]
struct BenchOutput {
    engine: &'static str,
    n: usize,
    q: usize,
    dim: usize,
    k: usize,
    m: usize,
    ef_construction: usize,
    build_time_s: f64,
    sweep: Vec<SweepPoint>,
}

fn read_f32_file(path: &PathBuf) -> Vec<f32> {
    let bytes = fs::read(path).expect("failed to read f32 file");
    assert_eq!(bytes.len() % 4, 0, "f32 file length not multiple of 4");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

fn read_u32_file(path: &PathBuf) -> Vec<u32> {
    let bytes = fs::read(path).expect("failed to read u32 file");
    assert_eq!(bytes.len() % 4, 0, "u32 file length not multiple of 4");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn parse_arg(args: &[String], flag: &str) -> String {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
        .unwrap_or_else(|| panic!("missing required flag {flag}"))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(parse_arg(&args, "--dir"));
    let n: usize = parse_arg(&args, "--n").parse().expect("valid --n");
    let q: usize = parse_arg(&args, "--q").parse().expect("valid --q");
    let dim: usize = parse_arg(&args, "--dim").parse().expect("valid --dim");
    let k: usize = parse_arg(&args, "--k").parse().expect("valid --k");
    let m: usize = parse_arg(&args, "--m").parse().expect("valid --m");
    let efc: usize = parse_arg(&args, "--efc").parse().expect("valid --efc");
    let ef_list: Vec<usize> = parse_arg(&args, "--ef-list")
        .split(',')
        .map(|s| s.parse().expect("valid ef value"))
        .collect();

    let train = read_f32_file(&dir.join("train.f32"));
    let test = read_f32_file(&dir.join("test.f32"));
    let gt = read_u32_file(&dir.join("neighbors.u32"));
    assert_eq!(train.len(), n * dim);
    assert_eq!(test.len(), q * dim);
    assert_eq!(gt.len(), q * k);

    let first_ef = ef_list[0];
    let mut index = HnswIndex::new(HnswConfig::new(dim, DistanceMetric::L2, m, efc, first_ef))
        .expect("valid hnsw config");

    let build_start = Instant::now();
    for id in 0..n {
        let start = id * dim;
        index
            .insert(id as u64, &train[start..start + dim])
            .expect("insert failed");
    }
    let build_time_s = build_start.elapsed().as_secs_f64();

    let mut scratch = SearchScratch::new();
    let mut sweep = Vec::with_capacity(ef_list.len());

    // Warmup query pass.
    if q > 0 {
        let _ = index.search_with_scratch(&test[..dim], k, first_ef, &mut scratch);
    }

    for ef in ef_list {
        let mut latencies_ms = Vec::with_capacity(q);
        let mut total_hits = 0usize;

        let total_start = Instant::now();
        for qi in 0..q {
            let q_vec = &test[qi * dim..(qi + 1) * dim];
            let t0 = Instant::now();
            let hits = index
                .search_with_scratch(q_vec, k, ef, &mut scratch)
                .expect("search failed");
            latencies_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);

            let truth: HashSet<u64> = gt[qi * k..(qi + 1) * k]
                .iter()
                .map(|&id| id as u64)
                .collect();
            total_hits += hits.iter().filter(|h| truth.contains(&h.id)).count();
        }
        let total_s = total_start.elapsed().as_secs_f64();

        latencies_ms.sort_by(f64::total_cmp);
        sweep.push(SweepPoint {
            ef_search: ef,
            recall: (total_hits as f64) / ((q * k) as f64),
            qps: (q as f64) / total_s,
            p50_ms: percentile(&latencies_ms, 0.50),
            p95_ms: percentile(&latencies_ms, 0.95),
            p99_ms: percentile(&latencies_ms, 0.99),
        });
    }

    let output = BenchOutput {
        engine: "vecdb",
        n,
        q,
        dim,
        k,
        m,
        ef_construction: efc,
        build_time_s,
        sweep,
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&output).expect("serialize json")
    );
}
