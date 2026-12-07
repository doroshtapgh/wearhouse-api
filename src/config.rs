use std::{
    fs,
    net::SocketAddr,
    path::{Path, PathBuf},
};

use serde::Deserialize;

/// Server settings, read once at startup from a JSON file (see `config.example.json`).
/// Every field is optional; missing ones use the defaults below.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct Config {
    /// Address to listen on. `127.0.0.1` means only this computer can connect.
    pub bind: SocketAddr,
    /// When set, every request except `/v1/health` must send it as `X-Api-Key`.
    pub api_key: Option<String>,
    /// Folder with the `.onnx` files.
    pub models_dir: PathBuf,
    pub background_model: ModelConfig,
    pub embedding_model: EmbeddingModelConfig,
    pub max_image_bytes: usize,
    pub max_candidates: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ModelConfig {
    /// Reported by `/v1/info`.
    pub name: String,
    /// File name inside `modelsDir`.
    pub file: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EmbeddingModelConfig {
    /// Reported by `/v1/info` and `/v1/embed`. The app refuses vectors from a different name.
    pub name: String,
    pub file: String,
    /// Length of every vector the model produces.
    pub dimension: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            bind: SocketAddr::from(([127, 0, 0, 1], 8000)),
            api_key: None,
            models_dir: PathBuf::from("models"),
            background_model: ModelConfig {
                name: "rmbg-1.4-int8".into(),
                file: "rmbg-1.4-int8.onnx".into(),
            },
            embedding_model: EmbeddingModelConfig {
                name: "fashion-clip-int8".into(),
                file: "fashion-clip-vision-int8.onnx".into(),
                dimension: 512,
            },
            max_image_bytes: 10 * 1024 * 1024,
            max_candidates: 1000,
        }
    }
}

impl Config {
    /// Reads the file at `path`. A missing file means "use the defaults".
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::default());
            }
            Err(error) => return Err(format!("could not read {}: {error}", path.display())),
        };
        let config: Self = serde_json::from_str(&text)
            .map_err(|error| format!("{} is not valid: {error}", path.display()))?;
        config.validated()
    }

    fn validated(mut self) -> Result<Self, String> {
        // A blank key would accept requests without a key, so treat it as "no key".
        self.api_key = self
            .api_key
            .map(|key| key.trim().to_string())
            .filter(|key| !key.is_empty());
        let names = [
            &self.background_model.name,
            &self.background_model.file,
            &self.embedding_model.name,
            &self.embedding_model.file,
        ];
        if names.iter().any(|value| value.trim().is_empty()) {
            return Err("model names and files must not be empty".into());
        }
        if self.embedding_model.dimension == 0
            || self.max_image_bytes == 0
            || self.max_candidates == 0
        {
            return Err(
                "embeddingModel.dimension, maxImageBytes and maxCandidates must be above 0".into(),
            );
        }
        Ok(self)
    }

    pub fn background_model_path(&self) -> PathBuf {
        self.models_dir.join(&self.background_model.file)
    }

    pub fn embedding_model_path(&self) -> PathBuf {
        self.models_dir.join(&self.embedding_model.file)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> Result<Config, String> {
        serde_json::from_str::<Config>(json)
            .map_err(|error| error.to_string())
            .and_then(Config::validated)
    }

    #[test]
    fn missing_fields_use_defaults() {
        let config = parse(r#"{ "bind": "0.0.0.0:9000" }"#).unwrap();

        assert_eq!(config.bind, SocketAddr::from(([0, 0, 0, 0], 9000)));
        assert_eq!(config.embedding_model.dimension, 512);
        assert_eq!(config.max_candidates, 1000);
        assert_eq!(config.api_key, None);
    }

    #[test]
    fn blank_api_key_means_no_key() {
        assert_eq!(parse(r#"{ "apiKey": "  " }"#).unwrap().api_key, None);
        assert_eq!(
            parse(r#"{ "apiKey": " k " }"#).unwrap().api_key.as_deref(),
            Some("k")
        );
    }

    #[test]
    fn rejects_typos_and_bad_values() {
        assert!(parse(r#"{ "apikey": "k" }"#).is_err());
        assert!(parse(r#"{ "bind": "localhost" }"#).is_err());
        assert!(parse(r#"{ "maxCandidates": 0 }"#).is_err());
        assert!(parse(r#"{ "embeddingModel": { "name": "m", "file": "f.onnx" } }"#).is_err());
    }

    #[test]
    fn missing_file_gives_defaults() {
        let config = Config::load(Path::new("definitely-missing-config.json")).unwrap();
        assert_eq!(config.bind, SocketAddr::from(([127, 0, 0, 1], 8000)));
    }

    #[test]
    fn example_file_is_valid() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config.example.json");
        let config = Config::load(&path).unwrap();
        assert_eq!(config.embedding_model.name, "fashion-clip-int8");
    }
}
