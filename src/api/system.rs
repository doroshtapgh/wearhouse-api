use axum::{Json, extract::State, http::StatusCode};
use serde_json::{Value, json};

use crate::state::AppState;

/// GET /v1/info: which models this server runs. The app reads it once at startup.
pub async fn info(State(state): State<AppState>) -> Json<Value> {
    let config = &state.config;
    Json(json!({
        "apiVersion": "1",
        "embeddingModel": config.embedding_model.name,
        "embeddingDimension": config.embedding_model.dimension,
        "backgroundModel": config.background_model.name,
        "maxImageBytes": config.max_image_bytes,
        "maxCandidates": config.max_candidates
    }))
}

/// GET /v1/health: 200 once the models are loaded, 503 while they are loading.
pub async fn health(State(state): State<AppState>) -> (StatusCode, Json<Value>) {
    if state.models_ready() {
        (StatusCode::OK, Json(json!({ "status": "ok" })))
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "loading" })),
        )
    }
}
