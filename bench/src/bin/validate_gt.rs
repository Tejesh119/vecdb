//! Validates `vecdb_hnsw::FlatIndex` against SIFT1M's provided ground truth
//! and computes exact brute-force ground truth (`neighbors.u32`) for the 100k subset.

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use serde_json::json;
use vecdb_hnsw::{DistanceMetric, FlatIndex};

fn read_f32_file(path: &PathBuf) -> Vec<f32> {
    let bytes = fs::read(path).expect("read f32 file");
    assert_eq!(bytes.len() % 4, 0, "f32 length must be divisible by 4");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

fn read_u32_file(path: &PathBuf) -> Vec<u32> {
    let bytes = fs::read(path).expect("read u32 file");
    assert_eq!(bytes.len() % 4, 0, "u32 length must be divisible by 4");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

fn write_u32_file(path: &PathBuf, values: &[u32]) {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, out).expect("write u32 file");
}

fn parse_arg(args: &[String], flag: &str) -> String {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
        .unwrap_or_else(|| panic!("missing required flag {flag}"))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = parse_arg(&args, "--mode");
    let dir = PathBuf::from(parse_arg(&args, "--dir"));
    let meta: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dir.join("meta.json")).expect("read meta.json"))
            .expect("parse meta.json");

    let n = meta["n"].as_u64().expect("n") as usize;
    let q = meta["q"].as_u64().expect("q") as usize;
    let dim = meta["dim"].as_u64().expect("dim") as usize;
    let k: usize = args
        .windows(2)
        .find(|w| w[0] == "--k")
        .map(|w| w[1].parse().expect("valid k"))
        .unwrap_or(10);

    let train = read_f32_file(&dir.join("train.f32"));
    let test = read_f32_file(&dir.join("test.f32"));
    assert_eq!(train.len(), n * dim);
    assert_eq!(test.len(), q * dim);

    let mut flat = FlatIndex::new(dim, DistanceMetric::L2).expect("flat index");
    let t_build = Instant::now();
    for id in 0..n {
        flat.insert(id as u64, &train[id * dim..(id + 1) * dim])
            .expect("flat insert");
    }
    let build_s = t_build.elapsed().as_secs_f64();

    match mode.as_str() {
        "validate" => {
            let sample_q: usize = args
                .windows(2)
                .find(|w| w[0] == "--sample")
                .map(|w| w[1].parse().expect("valid sample"))
                .unwrap_or(20)
                .min(q);
            let gt = read_u32_file(&dir.join("neighbors.u32"));
            let gt_k = meta["k"].as_u64().expect("k") as usize;
            let eval_k = k.min(gt_k);

            let mut total_hits = 0usize;
            for qi in 0..sample_q {
                let qvec = &test[qi * dim..(qi + 1) * dim];
                let got = flat.search(qvec, eval_k).expect("flat search");
                let expected: HashSet<u64> = gt[qi * gt_k..qi * gt_k + eval_k]
                    .iter()
                    .map(|&id| id as u64)
                    .collect();
                total_hits += got.iter().filter(|h| expected.contains(&h.id)).count();
            }
            let recall = (total_hits as f64) / ((sample_q * eval_k) as f64);
            println!(
                "Validated FlatIndex against provided ground truth on {sample_q} queries (N={n}, k={eval_k}, build={build_s:.2}s): recall={recall:.6}"
            );
            assert!(
                recall >= 0.9999,
                "FlatIndex ground-truth mismatch: recall={recall:.6}"
            );
        }
        "compute" => {
            let t_search = Instant::now();
            let mut out = Vec::with_capacity(q * k);
            for qi in 0..q {
                let qvec = &test[qi * dim..(qi + 1) * dim];
                let hits = flat.search(qvec, k).expect("flat search");
                for h in hits {
                    out.push(h.id as u32);
                }
            }
            let search_s = t_search.elapsed().as_secs_f64();
            write_u32_file(&dir.join("neighbors.u32"), &out);

            let updated_meta = json!({
                "dataset": meta["dataset"],
                "metric": meta["metric"],
                "n": n,
                "q": q,
                "dim": dim,
                "k": k,
                "ground_truth_source": "vecdb_hnsw::FlatIndex"
            });
            fs::write(
                dir.join("meta.json"),
                serde_json::to_string_pretty(&updated_meta).expect("meta json"),
            )
            .expect("write meta.json");

            println!(
                "Computed exact FlatIndex ground truth for {dir:?}: N={n}, Q={q}, k={k} (build={build_s:.2}s, search={search_s:.2}s)"
            );
        }
        other => panic!("unknown --mode '{other}' (expected 'validate' or 'compute')"),
    }
}
