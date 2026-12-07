//! The two models behind small traits, so handlers and tests do not depend on ONNX Runtime.

use std::{path::Path, sync::Mutex};

use image::{DynamicImage, GrayImage, RgbImage};
use ort::{
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};

use crate::{config::Config, imaging};

pub type InferenceError = Box<dyn std::error::Error + Send + Sync>;

/// Finds the clothing in a photo. Returns a mask the size of the photo: 255 = clothing, 0 = background.
pub trait Segmenter: Send + Sync {
    fn mask(&self, image: &RgbImage) -> Result<GrayImage, InferenceError>;
}

/// Turns a clothing picture into a style vector (not yet normalised).
pub trait Embedder: Send + Sync {
    fn embed(&self, image: &DynamicImage) -> Result<Vec<f32>, InferenceError>;
}

pub struct Models {
    pub segmenter: Box<dyn Segmenter>,
    pub embedder: Box<dyn Embedder>,
}

impl Models {
    /// Loads both ONNX files named in the config. Takes a few seconds.
    pub fn load(config: &Config) -> Result<Self, String> {
        let segmenter = Rmbg::load(&config.background_model_path())?;
        let embedder = FashionClip::load(&config.embedding_model_path())?;
        Ok(Self {
            segmenter: Box::new(segmenter),
            embedder: Box::new(embedder),
        })
    }
}

fn open_session(path: &Path) -> Result<Session, String> {
    if !path.is_file() {
        return Err(format!("model file {} not found", path.display()));
    }
    Session::builder()
        .and_then(|builder| builder.with_optimization_level(GraphOptimizationLevel::Level3))
        .and_then(|builder| builder.commit_from_file(path))
        .map_err(|error| format!("could not load {}: {error}", path.display()))
}

/// RMBG-1.4 background removal. Running a session needs exclusive access, hence the mutex.
pub struct Rmbg {
    session: Mutex<Session>,
}

impl Rmbg {
    pub fn load(path: &Path) -> Result<Self, String> {
        Ok(Self {
            session: Mutex::new(open_session(path)?),
        })
    }
}

impl Segmenter for Rmbg {
    fn mask(&self, image: &RgbImage) -> Result<GrayImage, InferenceError> {
        let size = imaging::RMBG_SIZE as usize;
        let input = Tensor::from_array(([1, 3, size, size], imaging::rmbg_input(image)))?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| "RMBG session lock poisoned")?;
        let outputs = session.run(ort::inputs!["input" => input])?;
        let (_, values) = outputs["output"].try_extract_tensor::<f32>()?;
        if values.len() != size * size {
            return Err(format!(
                "RMBG returned {} values, expected {}",
                values.len(),
                size * size
            )
            .into());
        }
        Ok(imaging::rmbg_mask(values, image.width(), image.height()))
    }
}

/// FashionCLIP image encoder.
pub struct FashionClip {
    session: Mutex<Session>,
}

impl FashionClip {
    pub fn load(path: &Path) -> Result<Self, String> {
        Ok(Self {
            session: Mutex::new(open_session(path)?),
        })
    }
}

impl Embedder for FashionClip {
    fn embed(&self, image: &DynamicImage) -> Result<Vec<f32>, InferenceError> {
        let size = imaging::CLIP_SIZE as usize;
        let input = Tensor::from_array(([1, 3, size, size], imaging::clip_input(image)))?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| "FashionCLIP session lock poisoned")?;
        let outputs = session.run(ort::inputs!["pixel_values" => input])?;
        let (_, values) = outputs["image_embeds"].try_extract_tensor::<f32>()?;
        Ok(values.to_vec())
    }
}
