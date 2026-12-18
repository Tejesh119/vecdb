//! HTTP REST API server binary for `vecdb`.

#![deny(clippy::unwrap_used)]

use std::net::SocketAddr;

use tracing::info;
use vecdb_server::{build_router, AppState, Database, DEFAULT_SNAPSHOT_EVERY};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt::init();

    let addr: SocketAddr = std::env::var("VECDB_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:8080".to_string())
        .parse()?;
    let data_dir = std::env::var("VECDB_DATA_DIR").unwrap_or_else(|_| "./data".to_string());
    let snapshot_every: usize = std::env::var("VECDB_SNAPSHOT_EVERY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_SNAPSHOT_EVERY);

    let db = Database::open(&data_dir, snapshot_every)?;
    let state = AppState::new(db);
    let app = build_router(state);

    info!(%addr, %data_dir, snapshot_every, "starting vecdb-server");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    info!("shutdown signal received");
}
