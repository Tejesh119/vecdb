//! CLI benchmark runner for `vecdb-hnsw` supporting single- and multi-threaded
//! `ef_search` sweeps, CPU affinity pinning (Windows), fresh-process RSS metrics,
//! and structured JSON output consumed by `bench/python/run_level_a.py` and
//! `bench/compare.py`.

use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::Instant;

use serde::Serialize;
use vecdb_bench::{compute_recall, percentile_sorted};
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
struct RunSweep {
    threads: usize,
    run: usize,
    points: Vec<SweepPoint>,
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
    threads: usize,
    build_time_s: f64,
    rss_before_load_mb: f64,
    rss_before_build_mb: f64,
    rss_after_build_mb: f64,
    mem_delta_mb: f64,
    peak_rss_mb: f64,
    sweep: Vec<SweepPoint>,
    multi_runs: Vec<RunSweep>,
}

/// Returns `(current_rss_mb, peak_rss_mb)` for the current process.
#[cfg(windows)]
fn process_memory_mb() -> (f64, f64) {
    #[repr(C)]
    #[allow(non_snake_case)]
    struct ProcessMemoryCounters {
        cb: u32,
        PageFaultCount: u32,
        PeakWorkingSetSize: usize,
        WorkingSetSize: usize,
        QuotaPeakPagedPoolUsage: usize,
        QuotaPagedPoolUsage: usize,
        QuotaPeakNonPagedPoolUsage: usize,
        QuotaNonPagedPoolUsage: usize,
        PagefileUsage: usize,
        PeakPagefileUsage: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(
            process: isize,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let mut counters = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        PageFaultCount: 0,
        PeakWorkingSetSize: 0,
        WorkingSetSize: 0,
        QuotaPeakPagedPoolUsage: 0,
        QuotaPagedPoolUsage: 0,
        QuotaPeakNonPagedPoolUsage: 0,
        QuotaNonPagedPoolUsage: 0,
        PagefileUsage: 0,
        PeakPagefileUsage: 0,
    };
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    if ok == 0 {
        return (0.0, 0.0);
    }
    let mb = 1024.0 * 1024.0;
    (
        counters.WorkingSetSize as f64 / mb,
        counters.PeakWorkingSetSize as f64 / mb,
    )
}

#[cfg(target_os = "linux")]
fn process_memory_mb() -> (f64, f64) {
    let text = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mut rss_kb = 0.0f64;
    let mut hwm_kb = 0.0f64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss_kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0);
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm_kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0);
        }
    }
    (rss_kb / 1024.0, hwm_kb / 1024.0)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn process_memory_mb() -> (f64, f64) {
    (0.0, 0.0)
}

#[cfg(windows)]
fn set_process_affinity(mask: usize) {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn SetProcessAffinityMask(process: isize, mask: usize) -> i32;
    }
    // SAFETY: GetCurrentProcess returns a valid pseudo-handle; failure is non-fatal.
    let _ = unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) };
}

#[cfg(not(windows))]
fn set_process_affinity(_mask: usize) {}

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

fn parse_arg(args: &[String], flag: &str) -> String {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
        .unwrap_or_else(|| panic!("missing required flag {flag}"))
}

fn parse_opt_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

#[allow(clippy::too_many_arguments)]
fn run_queries_single(
    index: &HnswIndex,
    test: &[f32],
    gt: &[u32],
    q: usize,
    dim: usize,
    k: usize,
    ef: usize,
    scratch: &mut SearchScratch,
) -> SweepPoint {
    let mut latencies_ms = Vec::with_capacity(q);
    let mut total_recall = 0.0f64;
    let mut pred_ids = Vec::with_capacity(k);

    let total_start = Instant::now();
    for qi in 0..q {
        let q_vec = &test[qi * dim..(qi + 1) * dim];
        let t0 = Instant::now();
        let hits = index
            .search_with_scratch(q_vec, k, ef, scratch)
            .expect("search failed");
        latencies_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);

        pred_ids.clear();
        pred_ids.extend(hits.iter().map(|h| h.id));
        total_recall += compute_recall(&pred_ids, &gt[qi * k..(qi + 1) * k], k);
    }
    let total_s = total_start.elapsed().as_secs_f64();

    latencies_ms.sort_by(f64::total_cmp);
    SweepPoint {
        ef_search: ef,
        recall: total_recall / (q as f64),
        qps: (q as f64) / total_s,
        p50_ms: percentile_sorted(&latencies_ms, 0.50),
        p95_ms: percentile_sorted(&latencies_ms, 0.95),
        p99_ms: percentile_sorted(&latencies_ms, 0.99),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_queries_parallel(
    index: &HnswIndex,
    test: &[f32],
    gt: &[u32],
    q: usize,
    dim: usize,
    k: usize,
    ef: usize,
    threads: usize,
) -> SweepPoint {
    let chunk = q.div_ceil(threads);
    let total_start = Instant::now();
    let results: Vec<(f64, Vec<f64>)> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let start = tid * chunk;
            let end = (start + chunk).min(q);
            if start >= end {
                continue;
            }
            handles.push(s.spawn(move || {
                let mut scratch = SearchScratch::new();
                let mut lats = Vec::with_capacity(end - start);
                let mut pred_ids = Vec::with_capacity(k);
                let mut sum_recall = 0.0f64;
                for qi in start..end {
                    let q_vec = &test[qi * dim..(qi + 1) * dim];
                    let t0 = Instant::now();
                    let hits = index
                        .search_with_scratch(q_vec, k, ef, &mut scratch)
                        .expect("search failed");
                    lats.push(t0.elapsed().as_secs_f64() * 1_000.0);
                    pred_ids.clear();
                    pred_ids.extend(hits.iter().map(|h| h.id));
                    sum_recall += compute_recall(&pred_ids, &gt[qi * k..(qi + 1) * k], k);
                }
                (sum_recall, lats)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("worker panicked"))
            .collect()
    });
    let total_s = total_start.elapsed().as_secs_f64();

    let mut total_recall = 0.0f64;
    let mut all_lats = Vec::with_capacity(q);
    for (r, lats) in results {
        total_recall += r;
        all_lats.extend(lats);
    }
    all_lats.sort_by(f64::total_cmp);
    SweepPoint {
        ef_search: ef,
        recall: total_recall / (q as f64),
        qps: (q as f64) / total_s,
        p50_ms: percentile_sorted(&all_lats, 0.50),
        p95_ms: percentile_sorted(&all_lats, 0.95),
        p99_ms: percentile_sorted(&all_lats, 0.99),
    }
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
    let threads: usize = parse_opt_arg(&args, "--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);
    let ef_list: Vec<usize> = parse_arg(&args, "--ef-list")
        .split(',')
        .map(|s| s.parse().expect("valid ef value"))
        .collect();

    if let Some(mask_str) = parse_opt_arg(&args, "--affinity-mask") {
        let stripped = mask_str.trim_start_matches("0x").trim_start_matches("0X");
        let mask = usize::from_str_radix(stripped, 16).expect("valid hex affinity mask");
        set_process_affinity(mask);
    }

    let (rss_before_load_mb, _) = process_memory_mb();

    let train = read_f32_file(&dir.join("train.f32"));
    let test = read_f32_file(&dir.join("test.f32"));
    let gt = read_u32_file(&dir.join("neighbors.u32"));
    assert_eq!(train.len(), n * dim);
    assert_eq!(test.len(), q * dim);
    assert_eq!(gt.len(), q * k);

    let (rss_before_build_mb, _) = process_memory_mb();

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
    let (rss_after_build_mb, _) = process_memory_mb();

    let mut scratch = SearchScratch::new();
    // Warmup query pass.
    if q > 0 {
        for qi in 0..q.min(100) {
            let _ = index.search_with_scratch(
                &test[qi * dim..(qi + 1) * dim],
                k,
                first_ef,
                &mut scratch,
            );
        }
    }

    let threads_list: Vec<usize> = parse_opt_arg(&args, "--threads-list")
        .map(|s| {
            s.split(',')
                .map(|v| v.parse().expect("valid thread count"))
                .collect()
        })
        .unwrap_or_else(|| vec![threads]);
    let query_repeats: usize = parse_opt_arg(&args, "--query-repeats")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);

    let mut multi_runs = Vec::new();
    let mut sweep = Vec::new();
    for (ti, &th) in threads_list.iter().enumerate() {
        let mask = match th {
            1 => 0x1,
            6 => 0x555,
            _ => 0xFFFF,
        };
        set_process_affinity(mask);
        for run_idx in 1..=query_repeats {
            let mut pts = Vec::with_capacity(ef_list.len());
            for &ef in &ef_list {
                let pt = if th == 1 {
                    let nq = q.min(1000);
                    run_queries_single(&index, &test, &gt, nq, dim, k, ef, &mut scratch)
                } else {
                    run_queries_parallel(&index, &test, &gt, q, dim, k, ef, th)
                };
                pts.push(pt);
            }
            if ti == 0 && run_idx == 1 {
                // Keep legacy `sweep` populated from first run.
                for p in &pts {
                    sweep.push(SweepPoint {
                        ef_search: p.ef_search,
                        recall: p.recall,
                        qps: p.qps,
                        p50_ms: p.p50_ms,
                        p95_ms: p.p95_ms,
                        p99_ms: p.p99_ms,
                    });
                }
            }
            multi_runs.push(RunSweep {
                threads: th,
                run: run_idx,
                points: pts,
            });
        }
    }

    let (_, peak_rss_mb) = process_memory_mb();
    let mem_delta_mb = (rss_after_build_mb - rss_before_build_mb).max(0.0);

    let output = BenchOutput {
        engine: "vecdb",
        n,
        q,
        dim,
        k,
        m,
        ef_construction: efc,
        threads,
        build_time_s,
        rss_before_load_mb,
        rss_before_build_mb,
        rss_after_build_mb,
        mem_delta_mb,
        peak_rss_mb,
        sweep,
        multi_runs,
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&output).expect("serialize json")
    );
}
