#!/usr/bin/env bash
set -euo pipefail

# One-command reproducible benchmark runner (Linux / macOS / WSL2).
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin vecdb-bench-cli --bin validate-gt -p vecdb-server
./scripts/get_data.sh
bench/.venv/bin/python bench/python/env_check.py
bench/.venv/bin/python bench/python/dataset.py
./target/release/validate-gt --mode validate --dir data/sift1m --sample 50 --k 10
./target/release/validate-gt --mode compute --dir data/sift100k --k 10
bench/.venv/bin/python bench/python/run_level_a.py --data-dir data/sift100k --dataset sift100k --threads 1 --repeats 3 --reset-csv
bench/.venv/bin/python bench/python/run_sift1m.py --data-dir data/sift100k --dataset sift100k --threads-list 6,16 --repeats 3 --cooldown-s 15
bench/.venv/bin/python bench/python/run_sift1m.py --data-dir data/sift1m --dataset sift1m --threads-list 1,6,16 --repeats 3 --cooldown-s 60
bench/.venv/bin/python bench/python/run_level_b.py --data-dir data/sift100k --max-n 20000 --duration 5
bench/.venv/bin/python bench/python/plot.py
