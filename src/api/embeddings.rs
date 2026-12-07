use axum::{
    Json,
    body::Bytes,
    extract::{State, rejection::BytesRejection},
    http::HeaderMap,
};
use serde::Serialize;

use crate::{
    api::{error::ApiError, images},
    imaging,
    state::AppState,
};

#[derive(Debug, Serialize)]
pub struct EmbedResponse {
    pub model: String,
    pub vector: Vec<f32>,
}

/// POST /v1/embed: clothing picture in (normally the PNG from /v1/remove-background);
/// `{"model", "vector"}` out, the vector having length 1 (FashionCLIP).
pub async fn embed(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<EmbedResponse>, ApiError> {
    let bytes = images::read_upload(&headers, body)?;
    let models = state.models()?;
    let dimension = state.config.embedding_model.dimension;
    let vector = images::run_blocking(move || {
        let picture = images::decode(&bytes)?;
        let raw = models
            .embedder
            .embed(&picture)
            .map_err(ApiError::Internal)?;
        if raw.len() != dimension {
            return Err(ApiError::Internal(
                format!(
                    "the model returned {} numbers, expected {dimension}",
                    raw.len()
                )
                .into(),
            ));
        }
        imaging::normalized(&raw)
            .ok_or_else(|| ApiError::Internal("the model returned an invalid vector".into()))
    })
    .await?;
    Ok(Json(EmbedResponse {
        model: state.config.embedding_model.name.clone(),
        vector,
    }))
}
