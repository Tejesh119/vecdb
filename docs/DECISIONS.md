# Architecture Decision Log

Lightweight record of non-obvious technical and workflow decisions.
Format: Date, Decision, Alternatives considered, Reason.

---

## ADR-001: Private GitHub repository by default
- **Date:** 2026-12-18
- **Decision:** Create `https://github.com/Tejesh119/vecdb` as a **private** repository.
- **Alternatives considered:** Public repository immediately.
- **Reason:** Safer default when visibility was not specified; owner can flip visibility to public anytime in GitHub settings.

## ADR-002: Rust edition 2021 for workspace crates
- **Date:** 2026-12-18
- **Decision:** Use `edition = "2021"` across the workspace (installed toolchain is `rustc 1.100.1`).
- **Alternatives considered:** Edition 2024.
- **Reason:** Broad compatibility with tooling (`cargo-llvm-cov`, IDEs, crates) and familiar idioms; can upgrade later if needed.

## ADR-003: Contiguous `Vec<f32>` storage and `u32` graph indices
- **Date:** 2026-12-18
- **Decision:** In `crates/hnsw`, store all vectors in a single contiguous `Vec<f32>` and represent HNSW graph neighbor edges as `u32` internal node indices.
- **Alternatives considered:** `Vec<Vec<f32>>`, heap-allocated nodes with `Arc`/`Rc` pointers, or `usize` indices.
- **Reason:** Eliminates pointer chasing and per-vector heap allocations, improves CPU cache locality during distance scans, halves edge memory vs `usize` on 64-bit targets, and simplifies serialization for snapshots. Supports up to ~4 billion vectors per collection.

## ADR-004: Strict lints with no `unwrap()` in library code
- **Date:** 2026-12-18
- **Decision:** Enforce `#![deny(clippy::unwrap_used)]` and `#![warn(missing_docs)]` in library crates (`hnsw`, `storage`), while allowing `unwrap()` in `#[cfg(test)]` modules where appropriate.
- **Alternatives considered:** Convention only without compiler enforcement.
- **Reason:** Makes error handling via `thiserror` and explicit propagation non-negotiable in production library paths and keeps public APIs documented.

## ADR-005: Provide `scripts/check.ps1` alongside `scripts/check.sh`
- **Date:** 2026-12-18
- **Decision:** Keep `scripts/check.sh` as the canonical POSIX/CI quality gate script and include `scripts/check.ps1` as a thin PowerShell mirror for Windows development.
- **Alternatives considered:** Only `scripts/check.sh`.
- **Reason:** On this Windows host, `bash` on `PATH` points to WSL (`C:\Windows\system32\bash.exe`) while native builds use MSVC; `scripts/check.ps1` lets Windows engineers run the exact same gate natively, while `scripts/check.sh` works under Git Bash, WSL, and Linux CI.

## ADR-006: Line coverage via `cargo-llvm-cov` on Windows
- **Date:** 2026-12-18
- **Decision:** Use `cargo-llvm-cov` (`0.9.4`) with `llvm-tools-preview` to measure line coverage on `hnsw` and `storage`.
- **Alternatives considered:** `cargo-tarpaulin`.
- **Reason:** `cargo-tarpaulin` is Linux-only; `cargo-llvm-cov` works natively on Windows MSVC and Linux/macOS.

## ADR-007: Enforce LF line endings via `.gitattributes`
- **Date:** 2026-12-18
- **Decision:** Track source, config, docs, and `.sh` scripts with LF endings (`*.ps1` with CRLF).
- **Alternatives considered:** Rely on per-machine `core.autocrlf`.
- **Reason:** Prevents CRLF breakage in `scripts/check.sh` when executed via Git Bash or WSL.
