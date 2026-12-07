use axum::{
    routing::{get, post},
    Router,
};
use tower_http::trace::TraceLayer;
use wearhouse_api::api;

#[tokio::main]
async fn main() {
    tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| "wearhouse_api=debug,tower_http=debug".into()))
        .with(tracing_subscriber::fmt::layer())
        .init();

    let v1_routes = Router::new()
        .route("/info", get(api::system::info))
        .route("/health", get(api::system::health))
        .route("/remove-background", post(api::background::remove_background))
        .route("/embed", post(api::embeddings::embed))
        .route("/score-compatibility", post(api::compatibility::score));

    let app = Router::new()
        .nest("/v1", v1_routes)
        .layer(TraceLayer::new_for_http());

    let listener = tokio::net::TcpListener::bind("0.0.0.0:3000").await.unwrap();
    axum::serve(listener, app).await.unwrap();
}
