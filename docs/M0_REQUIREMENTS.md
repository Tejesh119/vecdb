# Milestone 0 — Repo Setup: Requirements & Acceptance Criteria

## Goal
Establish a clean, reproducible Cargo workspace, git workflow, CI-style quality
gate script, and living project documentation (`PROGRESS.md`, `HANDOFF.md`,
`docs/DECISIONS.md`, `README.md`).

## Acceptance Criteria
- [x] Git repository initialized on branch `main` with `.gitignore` covering
      `target/`, `data/`, `*.snap`, `.env`, `__pycache__/`, and Python venvs.
- [x] GitHub repository `vecdb` created and configured as `origin`.
- [x] Cargo workspace compiles cleanly with crates:
  - `crates/hnsw` — pure index library (no I/O dependencies)
  - `crates/storage` — WAL and snapshots library
  - `crates/server` — `axum` + `tokio` REST API binary
- [x] `bench/` directory exists with layout note for Rust (criterion) and
      Python benchmark scripts.
- [x] `scripts/check.sh` (and Windows helper `scripts/check.ps1`) runs:
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo test --workspace`
- [x] `PROGRESS.md` contains all four required sections (`Finished`,
      `In Progress`, `To Do`, `Future Scope`).
- [x] `HANDOFF.md` contains all ten required sections.
- [x] `docs/DECISIONS.md` records initial architectural decisions.
- [x] `README.md` skeleton describes the project, layout, and build commands.
- [x] Quality gate passes with zero warnings and zero errors on `main`.
- [x] Milestone tagged `v0.0.0` and pushed to `origin`.
