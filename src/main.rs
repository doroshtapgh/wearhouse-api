use std::path::PathBuf;

use tracing_subscriber::{EnvFilter, layer::SubscriberExt, util::SubscriberInitExt};
use wearhouse_api::{app, config::Config, inference::Models, state::AppState};

#[tokio::main]
async fn main() {
    tracing_subscriber::registry()
        .with(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "wearhouse_api=debug,tower_http=info".into()),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();

    // `cargo run -- other.json` uses another file; the default is config.json in the current folder.
    let path = std::env::args_os()
        .nth(1)
        .map_or_else(|| PathBuf::from("config.json"), PathBuf::from);
    let config = match Config::load(&path) {
        Ok(config) => config,
        Err(message) => {
            tracing::error!("{message}");
            std::process::exit(1);
        }
    };
    if path.exists() {
        tracing::info!("using settings from {}", path.display());
    } else {
        tracing::info!("{} not found, using default settings", path.display());
    }
    let bind = config.bind;
    if config.api_key.is_none() {
        tracing::warn!("no apiKey is configured: anyone who can reach {bind} can use the API");
    }

    let listener = match tokio::net::TcpListener::bind(bind).await {
        Ok(listener) => listener,
        Err(error) => {
            tracing::error!("could not listen on {bind}: {error}");
            std::process::exit(1);
        }
    };
    let state = AppState::new(config);
    load_models_in_background(state.clone());

    tracing::info!("listening on http://{bind}");
    axum::serve(listener, app(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .expect("server error");
}

/// Loading takes a few seconds; until it is done, `/v1/health` says "loading" and the model
/// endpoints answer MODELS_LOADING. A missing or broken model file stops the server.
fn load_models_in_background(state: AppState) {
    tokio::task::spawn_blocking(move || match Models::load(&state.config) {
        Ok(models) => {
            state.set_models(models);
            tracing::info!("models loaded");
        }
        Err(message) => {
            tracing::error!("{message}");
            std::process::exit(1);
        }
    });
}
