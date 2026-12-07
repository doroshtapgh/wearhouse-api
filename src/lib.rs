pub mod api;
pub mod config;
pub mod imaging;
pub mod inference;
pub mod state;

use axum::{
    Router,
    extract::DefaultBodyLimit,
    middleware,
    routing::{get, post},
};
use tower_http::trace::TraceLayer;

use crate::{api::error::ApiError, state::AppState};

/// Room for 1000 candidates with 512 numbers each, as JSON.
const MAX_JSON_BYTES: usize = 16 * 1024 * 1024;

/// Builds the whole HTTP application. Used by `main` and by the tests.
pub fn app(state: AppState) -> Router {
    let image_limit = DefaultBodyLimit::max(state.config.max_image_bytes);

    let protected = Router::new()
        .route("/info", get(api::system::info))
        .route(
            "/remove-background",
            post(api::background::remove_background).layer(image_limit),
        )
        .route("/embed", post(api::embeddings::embed).layer(image_limit))
        .route(
            "/score-compatibility",
            post(api::compatibility::score).layer(DefaultBodyLimit::max(MAX_JSON_BYTES)),
        )
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            api::auth::require_api_key,
        ));

    let v1 = Router::new()
        .route("/health", get(api::system::health))
        .merge(protected);

    Router::new()
        .nest("/v1", v1)
        .fallback(|| async { ApiError::NotFound })
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}
