use axum::{
    Json,
    http::StatusCode,
    response::{
        IntoResponse,
        Response
    }
};
use serde_json::json;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ApiError {
    #[error("{0}")] BadRequest(String),
    #[error("Missing or invalid API key.")] Unauthorized,
    #[error("{0}")] TooLarge(String),
    #[error("{0}")] UnsupportedMediaType(String),
    #[error("Couldn't find clothing in this photo. Try a plainer background.")] NoClothingFound,
    #[error("The server is still starting. Please retry in a moment.")] ModelsLoading,
    #[error("Something went wrong on the server.")] Internal(#[source] Box<dyn std::error::Error + Send + Sync>)
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, code) = match &self {
            ApiError::BadRequest(_) => (StatusCode::BAD_REQUEST, "BAD_REQUEST"),
            ApiError::Unauthorized => (StatusCode::UNAUTHORIZED, "UNAUTHORIZED"),
            ApiError::TooLarge(_) => (StatusCode::PAYLOAD_TOO_LARGE, "TOO_LARGE"),
            ApiError::UnsupportedMediaType(_) => (StatusCode::UNSUPPORTED_MEDIA_TYPE, "UNSUPPORTED_MEDIA_TYPE"),
            ApiError::NoClothingFound => (StatusCode::UNPROCESSABLE_ENTITY, "NO_CLOTHING_FOUND"),
            ApiError::ModelsLoading => (StatusCode::SERVICE_UNAVAILABLE, "MODELS_LOADING"),
            ApiError::Internal(e) => {
                tracing::error!(error = %e, "internal error");
                (StatusCode::INTERNAL_SERVER_ERROR, "INTERNAL")
            }
        };

        (status, Json(json!({
            "error": {
                "code": code,
                "message": self.to_string()
            }
        }))).into_response()
    }
}
