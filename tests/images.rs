//! The image endpoints, with small fake models instead of the real ones.

use std::io::Cursor;

use axum::{
    body::Body,
    http::{Request, StatusCode, header::CONTENT_TYPE},
};
use http_body_util::BodyExt;
use image::{DynamicImage, GrayImage, ImageFormat, Luma, Rgb, RgbImage};
use serde_json::Value;
use tower::ServiceExt;
use wearhouse_api::{
    app,
    config::{Config, EmbeddingModelConfig},
    inference::{Embedder, InferenceError, Models, Segmenter},
    state::AppState,
};

/// Says the middle half of every photo is clothing.
struct CentreSegmenter;

impl Segmenter for CentreSegmenter {
    fn mask(&self, image: &RgbImage) -> Result<GrayImage, InferenceError> {
        let (w, h) = image.dimensions();
        Ok(GrayImage::from_fn(w, h, |x, y| {
            let inside = (w / 4..3 * w / 4).contains(&x) && (h / 4..3 * h / 4).contains(&y);
            Luma([if inside { 255 } else { 0 }])
        }))
    }
}

/// Finds nothing at all.
struct EmptySegmenter;

impl Segmenter for EmptySegmenter {
    fn mask(&self, image: &RgbImage) -> Result<GrayImage, InferenceError> {
        Ok(GrayImage::new(image.width(), image.height()))
    }
}

/// Always answers the same vector, or a fixed number of values.
struct FixedEmbedder(Vec<f32>);

impl Embedder for FixedEmbedder {
    fn embed(&self, _: &DynamicImage) -> Result<Vec<f32>, InferenceError> {
        Ok(self.0.clone())
    }
}

fn config() -> Config {
    Config {
        embedding_model: EmbeddingModelConfig {
            name: "test-model".into(),
            file: "test.onnx".into(),
            dimension: 2,
        },
        max_image_bytes: 100_000,
        ..Config::default()
    }
}

fn state(segmenter: impl Segmenter + 'static, vector: Vec<f32>) -> AppState {
    AppState::with_models(
        config(),
        Models {
            segmenter: Box::new(segmenter),
            embedder: Box::new(FixedEmbedder(vector)),
        },
    )
}

fn photo(format: ImageFormat) -> Vec<u8> {
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(40, 20, Rgb([200, 30, 30])));
    let mut bytes = Vec::new();
    image
        .write_to(&mut Cursor::new(&mut bytes), format)
        .unwrap();
    bytes
}

fn upload(path: &str, content_type: &str, body: Vec<u8>) -> Request<Body> {
    Request::post(path)
        .header(CONTENT_TYPE, content_type)
        .body(Body::from(body))
        .unwrap()
}

async fn send(state: AppState, request: Request<Body>) -> (StatusCode, Option<String>, Vec<u8>) {
    let response = app(state).oneshot(request).await.unwrap();
    let status = response.status();
    let content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .map(|value| value.to_str().unwrap().to_string());
    let body = response
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    (status, content_type, body)
}

fn error_code(body: &[u8]) -> String {
    let json: Value = serde_json::from_slice(body).unwrap();
    json["error"]["code"].as_str().unwrap().to_string()
}

#[tokio::test]
async fn remove_background_returns_a_cropped_transparent_png() {
    for (format, content_type) in [
        (ImageFormat::Jpeg, "image/jpeg"),
        (ImageFormat::Png, "image/png"),
        (ImageFormat::WebP, "image/webp"),
    ] {
        let request = upload("/v1/remove-background", content_type, photo(format));

        let (status, returned_type, body) =
            send(state(CentreSegmenter, vec![1.0, 0.0]), request).await;

        assert_eq!(status, StatusCode::OK, "{content_type}");
        assert_eq!(returned_type.as_deref(), Some("image/png"));
        let cutout = image::load_from_memory_with_format(&body, ImageFormat::Png)
            .unwrap()
            .to_rgba8();
        // The 20 x 10 centre of the 40 x 20 photo, plus a 1-pixel margin.
        assert_eq!(cutout.dimensions(), (22, 12));
        assert_eq!(cutout.get_pixel(0, 0)[3], 0);
        assert_eq!(cutout.get_pixel(11, 6)[3], 255);
    }
}

#[tokio::test]
async fn remove_background_reports_when_no_clothing_is_found() {
    let request = upload(
        "/v1/remove-background",
        "image/png",
        photo(ImageFormat::Png),
    );

    let (status, _, body) = send(state(EmptySegmenter, vec![1.0, 0.0]), request).await;

    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(error_code(&body), "NO_CLOTHING_FOUND");
}

#[tokio::test]
async fn uploads_are_checked() {
    let state = || state(CentreSegmenter, vec![1.0, 0.0]);

    let gif = upload("/v1/remove-background", "image/gif", b"GIF89a".to_vec());
    let (status, _, body) = send(state(), gif).await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(error_code(&body), "UNSUPPORTED_MEDIA_TYPE");

    let not_an_image = upload("/v1/remove-background", "image/png", b"hello".to_vec());
    assert_eq!(
        send(state(), not_an_image).await.0,
        StatusCode::UNSUPPORTED_MEDIA_TYPE
    );

    let mut broken = photo(ImageFormat::Png);
    broken.truncate(40);
    let (status, _, body) = send(state(), upload("/v1/embed", "image/png", broken)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(error_code(&body), "BAD_REQUEST");

    let empty = upload("/v1/embed", "image/png", Vec::new());
    assert_eq!(send(state(), empty).await.0, StatusCode::BAD_REQUEST);

    let huge = upload("/v1/embed", "image/png", vec![0u8; 200_000]);
    let (status, _, body) = send(state(), huge).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(error_code(&body), "TOO_LARGE");
}

#[tokio::test]
async fn embed_returns_the_model_name_and_a_unit_vector() {
    let request = upload("/v1/embed", "image/png", photo(ImageFormat::Png));

    let (status, _, body) = send(state(CentreSegmenter, vec![3.0, 4.0]), request).await;

    assert_eq!(status, StatusCode::OK);
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["model"], "test-model");
    let vector: Vec<f64> = serde_json::from_value(json["vector"].clone()).unwrap();
    assert!((vector[0] - 0.6).abs() < 1e-6 && (vector[1] - 0.8).abs() < 1e-6);
}

#[tokio::test]
async fn embed_rejects_a_vector_of_the_wrong_size() {
    let request = upload("/v1/embed", "image/png", photo(ImageFormat::Png));

    let (status, _, body) = send(state(CentreSegmenter, vec![1.0, 2.0, 3.0]), request).await;

    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(error_code(&body), "INTERNAL");
}
