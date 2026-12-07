//! What the two image endpoints share: reading the upload and running model work off the async threads.

use axum::{
    body::Bytes,
    extract::rejection::BytesRejection,
    http::{HeaderMap, header::CONTENT_TYPE},
};
use image::DynamicImage;

use crate::{
    api::error::ApiError,
    imaging::{self, DecodeError},
};

const ACCEPTED_TYPES: [&str; 3] = ["image/jpeg", "image/png", "image/webp"];
const UNSUPPORTED: &str = "Send a JPEG, PNG or WebP image.";
pub const UNREADABLE: &str = "The image could not be read. Please choose another image.";

/// Checks the Content-Type and body of an image upload.
pub fn read_upload(
    headers: &HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Result<Bytes, ApiError> {
    let content_type = headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .map(|value| value.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if !ACCEPTED_TYPES.contains(&content_type.as_str()) {
        return Err(ApiError::UnsupportedMediaType(UNSUPPORTED.into()));
    }
    let body = body?;
    if body.is_empty() {
        return Err(ApiError::BadRequest(
            "The request contains no image.".into(),
        ));
    }
    Ok(body)
}

pub fn decode(bytes: &[u8]) -> Result<DynamicImage, ApiError> {
    imaging::decode(bytes).map_err(|error| match error {
        DecodeError::Unsupported => ApiError::UnsupportedMediaType(UNSUPPORTED.into()),
        DecodeError::Unreadable => ApiError::BadRequest(UNREADABLE.into()),
    })
}

/// Model work takes up to seconds of CPU, so it runs on a blocking thread
/// instead of stalling the threads that serve other requests.
pub async fn run_blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|error| ApiError::Internal(Box::new(error)))?
}
