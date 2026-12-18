//! Criterion micro-benchmarks comparing `FlatIndex` and `HnswIndex` search
//! latency (including `search_with_scratch`) across `ef_search` values.

#![allow(missing_docs)]

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use vecdb_hnsw::{DistanceMetric, FlatIndex, HnswConfig, HnswIndex, SearchScratch};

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

fn bench_search_l2(c: &mut Criterion) {
    let n = 5_000usize;
    let dim = 64usize;
    let k = 10usize;

    let mut rng = SplitMix64(0x1234_5678_9ABC_DEF0);
    let mut flat = FlatIndex::new(dim, DistanceMetric::L2).expect("flat index");
    let mut hnsw = HnswIndex::with_seed(
        HnswConfig::new(dim, DistanceMetric::L2, 16, 128, 64),
        0xDEAD_BEEF,
    )
    .expect("hnsw index");

    for id in 0..n as u64 {
        let v = rng.random_vec(dim);
        flat.insert(id, &v).expect("flat insert");
        hnsw.insert(id, &v).expect("hnsw insert");
    }

    let queries: Vec<Vec<f32>> = (0..100).map(|_| rng.random_vec(dim)).collect();
    let mut group = c.benchmark_group("search_l2_n5000_d64_k10");

    let mut qi = 0usize;
    group.bench_function("flat_exact", |b| {
        b.iter(|| {
            let q = &queries[qi % queries.len()];
            qi += 1;
            black_box(flat.search(black_box(q), k).expect("flat search"))
        });
    });

    for ef in [32usize, 64, 128] {
        let mut idx = 0usize;
        let mut scratch = SearchScratch::new();
        group.bench_function(format!("hnsw_ef{ef}_scratch"), |b| {
            b.iter(|| {
                let q = &queries[idx % queries.len()];
                idx += 1;
                black_box(
                    hnsw.search_with_scratch(black_box(q), k, ef, &mut scratch)
                        .expect("hnsw search"),
                )
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_search_l2);
criterion_main!(benches);
