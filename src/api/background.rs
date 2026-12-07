use axum::{
    body::Bytes,
    extract::{State, rejection::BytesRejection},
    http::{HeaderMap, header::CONTENT_TYPE},
    response::IntoResponse,
};

use crate::{
    api::{error::ApiError, images},
    imaging,
    state::AppState,
};

/// POST /v1/remove-background: JPEG, PNG or WebP photo in; PNG with a transparent background,
/// cropped to the clothing, out (RMBG-1.4).
pub async fn remove_background(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Result<impl IntoResponse, ApiError> {
    let bytes = images::read_upload(&headers, body)?;
    let models = state.models()?;
    let png = images::run_blocking(move || {
        let photo = images::decode(&bytes)?.to_rgb8();
        let mask = models.segmenter.mask(&photo).map_err(ApiError::Internal)?;
        let cutout = imaging::cut_out(&photo, &mask).ok_or(ApiError::NoClothingFound)?;
        imaging::encode_png(&cutout).map_err(|error| ApiError::Internal(Box::new(error)))
    })
    .await?;
    Ok(([(CONTENT_TYPE, "image/png")], png))
}
