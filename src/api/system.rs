use axum::{
    Json,
    http::StatusCode,
};
use serde_json::{json, Value};
use tracing::instrument;

#[instrument]
pub async fn info() -> (StatusCode, Json<Value>) {
    (StatusCode::OK, Json(json!({
        "apiVersion": "1",
        "embeddingModel": "fashion-clip-int8",
        "embeddingDimension": 512,
        "backgroundModel": "rmbg-1.4-int8",
        "maxImageBytes": 10485760,
        "maxCandidates": 1000
    })))
}

// TODO: finish the implementation
#[instrument]
pub async fn health() -> (StatusCode, Json<Value>) {
    (StatusCode::OK, Json(json!({ "status": "ok" })))
}
