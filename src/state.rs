use std::sync::{Arc, OnceLock};

use crate::{api::error::ApiError, config::Config, inference::Models};

/// Shared by every request handler.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<Config>,
    /// Empty while the models are loading in the background after startup.
    models: Arc<OnceLock<Arc<Models>>>,
}

impl AppState {
    pub fn new(config: Config) -> Self {
        Self {
            config: Arc::new(config),
            models: Arc::new(OnceLock::new()),
        }
    }

    /// A state whose models are ready straight away (used by the tests).
    pub fn with_models(config: Config, models: Models) -> Self {
        let state = Self::new(config);
        state.set_models(models);
        state
    }

    /// Called once when loading has finished. Later calls are ignored.
    pub fn set_models(&self, models: Models) {
        let _ = self.models.set(Arc::new(models));
    }

    pub fn models_ready(&self) -> bool {
        self.models.get().is_some()
    }

    /// The loaded models, or "still starting" while they load.
    pub fn models(&self) -> Result<Arc<Models>, ApiError> {
        self.models.get().cloned().ok_or(ApiError::ModelsLoading)
    }
}
