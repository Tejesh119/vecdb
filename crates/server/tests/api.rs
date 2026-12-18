//! Integration tests for all `vecdb-server` REST endpoints and disk restart recovery.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tempfile::tempdir;
use tower::ServiceExt;
use vecdb_server::{build_router, AppState, Database};

async fn send(
    app: &axum::Router,
    method: &str,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    let payload = if let Some(json_body) = body {
        builder = builder.header("content-type", "application/json");
        Body::from(serde_json::to_vec(&json_body).expect("serialize body"))
    } else {
        Body::empty()
    };
    let req = builder.body(payload).expect("request");
    let resp = app.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let bytes = resp.into_body().collect().await.expect("body").to_bytes();
    let json_val: Value = serde_json::from_slice(&bytes).expect("json response");
    (status, json_val)
}

#[tokio::test]
async fn full_crud_and_error_paths_work() {
    let app = build_router(AppState::new(Database::in_memory()));

    // Health check.
    let (status, body) = send(&app, "GET", "/health", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"], "ok");

    // Create collection.
    let (status, stats) = send(
        &app,
        "POST",
        "/collections",
        Some(json!({
            "name": "docs",
            "dim": 3,
            "metric": "l2",
            "m": 8,
            "ef_construction": 32
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(stats["name"], "docs");
    assert_eq!(stats["dim"], 3);
    assert_eq!(stats["count"], 0);
    assert_eq!(stats["ef_search"], 64);

    // Duplicate collection -> 409.
    let (status, _) = send(
        &app,
        "POST",
        "/collections",
        Some(json!({
            "name": "docs",
            "dim": 3,
            "metric": "l2",
            "m": 8,
            "ef_construction": 32
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);

    // Invalid collection name/params -> 400.
    let (status, _) = send(
        &app,
        "POST",
        "/collections",
        Some(json!({
            "name": "   ",
            "dim": 3,
            "metric": "l2",
            "m": 8,
            "ef_construction": 32
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = send(
        &app,
        "POST",
        "/collections",
        Some(json!({
            "name": "bad",
            "dim": 0,
            "metric": "l2",
            "m": 8,
            "ef_construction": 32
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Single insert.
    let (status, body) = send(
        &app,
        "POST",
        "/collections/docs/vectors",
        Some(json!({
            "id": 1,
            "vector": [0.0, 0.0, 0.0],
            "payload": {"title": "origin"}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(body["inserted"], 1);

    // Batch insert.
    let (status, body) = send(
        &app,
        "POST",
        "/collections/docs/vectors",
        Some(json!({
            "vectors": [
                {"id": 2, "vector": [1.0, 0.0, 0.0], "payload": {"title": "near"}},
                {"id": 3, "vector": [10.0, 0.0, 0.0]}
            ]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(body["inserted"], 2);

    // Atomic batch validation: bad item rejects entire batch with no partial insert.
    let (status, _) = send(
        &app,
        "POST",
        "/collections/docs/vectors",
        Some(json!({
            "vectors": [
                {"id": 4, "vector": [2.0, 0.0, 0.0]},
                {"id": 5, "vector": [1.0, 2.0]}
            ]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = send(&app, "GET", "/collections/docs/vectors/4", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Duplicate ID & duplicate-in-batch & empty batch.
    let (status, _) = send(
        &app,
        "POST",
        "/collections/docs/vectors",
        Some(json!({"id": 1, "vector": [0.0, 0.0, 0.0]})),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    let (status, _) = send(
        &app,
        "POST",
        "/collections/docs/vectors",
        Some(json!({
            "vectors": [
                {"id": 9, "vector": [0.0, 0.0, 0.0]},
                {"id": 9, "vector": [1.0, 0.0, 0.0]}
            ]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    let (status, _) = send(
        &app,
        "POST",
        "/collections/docs/vectors",
        Some(json!({"vectors": []})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // GET vector with payload.
    let (status, vec_body) = send(&app, "GET", "/collections/docs/vectors/1", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(vec_body["id"], 1);
    assert_eq!(vec_body["payload"]["title"], "origin");

    // Search with ef_search override.
    let (status, search_body) = send(
        &app,
        "POST",
        "/collections/docs/search",
        Some(json!({"vector": [0.1, 0.0, 0.0], "k": 2, "ef_search": 16})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let results = search_body["results"].as_array().expect("results array");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["id"], 1);
    assert_eq!(results[0]["payload"]["title"], "origin");
    assert_eq!(results[1]["id"], 2);

    // Invalid ef_search -> 400.
    let (status, _) = send(
        &app,
        "POST",
        "/collections/docs/search",
        Some(json!({"vector": [0.0, 0.0, 0.0], "k": 2, "ef_search": 0})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Delete + double delete -> 404.
    let (status, del_body) = send(&app, "DELETE", "/collections/docs/vectors/1", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(del_body["deleted"], true);
    let (status, _) = send(&app, "DELETE", "/collections/docs/vectors/1", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = send(&app, "GET", "/collections/docs/vectors/1", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Stats reflect tombstone.
    let (status, stats) = send(&app, "GET", "/collections/docs/stats", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(stats["count"], 2);
    assert_eq!(stats["deleted_count"], 1);
    assert_eq!(stats["total_slots"], 3);

    // Unknown collection -> 404 across endpoints.
    let (status, _) = send(&app, "GET", "/collections/nope/stats", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = send(&app, "GET", "/collections/nope/vectors/1", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = send(&app, "DELETE", "/collections/nope/vectors/1", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = send(
        &app,
        "POST",
        "/collections/nope/search",
        Some(json!({"vector": [0.0, 0.0, 0.0], "k": 1})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = send(
        &app,
        "POST",
        "/collections/nope/vectors",
        Some(json!({"id": 1, "vector": [0.0, 0.0, 0.0]})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn data_survives_snapshot_wal_and_server_restart() {
    let dir = tempdir().expect("tempdir");

    // First server instance (snapshot every 3 ops).
    {
        let db = Database::open(dir.path(), 3).expect("open db");
        let app = build_router(AppState::new(db));

        let (s, _) = send(
            &app,
            "POST",
            "/collections",
            Some(json!({
                "name": "emb",
                "dim": 2,
                "metric": "cosine",
                "m": 8,
                "ef_construction": 32
            })),
        )
        .await;
        assert_eq!(s, StatusCode::CREATED);

        // Batch of 2 vectors triggers automatic snapshot (1 create + 2 inserts = 3 ops).
        let (s, _) = send(
            &app,
            "POST",
            "/collections/emb/vectors",
            Some(json!({
                "vectors": [
                    {"id": 10, "vector": [1.0, 0.0], "payload": {"k": "east"}},
                    {"id": 20, "vector": [0.0, 1.0], "payload": {"k": "north"}}
                ]
            })),
        )
        .await;
        assert_eq!(s, StatusCode::CREATED);
        assert!(dir.path().join("snapshot.snap").exists());

        // Trailing WAL insert + delete after snapshot.
        let (s, _) = send(
            &app,
            "POST",
            "/collections/emb/vectors",
            Some(json!({"id": 30, "vector": [-1.0, 0.0], "payload": {"k": "west"}})),
        )
        .await;
        assert_eq!(s, StatusCode::CREATED);
        let (s, _) = send(&app, "DELETE", "/collections/emb/vectors/20", None).await;
        assert_eq!(s, StatusCode::OK);
    }

    // Second server instance reopened from the same directory.
    let db = Database::open(dir.path(), 100).expect("reopen db");
    let app = build_router(AppState::new(db));

    let (s, stats) = send(&app, "GET", "/collections/emb/stats", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(stats["count"], 2);
    assert_eq!(stats["metric"], "cosine");

    let (s, v10) = send(&app, "GET", "/collections/emb/vectors/10", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v10["payload"]["k"], "east");

    let (s, _) = send(&app, "GET", "/collections/emb/vectors/20", None).await;
    assert_eq!(s, StatusCode::NOT_FOUND);

    let (s, hits) = send(
        &app,
        "POST",
        "/collections/emb/search",
        Some(json!({"vector": [-0.9, 0.1], "k": 2})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(hits["results"][0]["id"], 30);
    assert_eq!(hits["results"][0]["payload"]["k"], "west");
    assert_eq!(hits["results"][1]["id"], 10);
}
