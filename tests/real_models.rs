//! Runs the real ONNX models from `models/`. They are not in Git, so these tests are skipped
//! by default. Run them with `cargo test -- --ignored`.

use image::{DynamicImage, Rgb, RgbImage};
use wearhouse_api::{config::Config, imaging, inference::Models};

/// A plain coloured "shirt" on a light grey background.
fn shirt_photo() -> RgbImage {
    RgbImage::from_fn(600, 800, |x, y| {
        let body = (150..450).contains(&x) && (200..700).contains(&y);
        let sleeves = (50..550).contains(&x) && (200..330).contains(&y);
        if body || sleeves {
            Rgb([30, 60, 160])
        } else {
            Rgb([235, 235, 235])
        }
    })
}

#[test]
#[ignore = "needs the model files in models/"]
fn background_removal_cuts_out_the_shirt() {
    let models = Models::load(&Config::default()).expect("models load");
    let photo = shirt_photo();

    let mask = models.segmenter.mask(&photo).unwrap();
    let cutout = imaging::cut_out(&photo, &mask).expect("clothing found");

    // The crop must hug the shirt (500 x 500), not the whole 600 x 800 photo.
    assert!(
        cutout.width() < 580 && cutout.height() < 560,
        "{:?}",
        cutout.dimensions()
    );
    assert_eq!(
        mask.get_pixel(300, 450)[0],
        255,
        "shirt centre is foreground"
    );
    assert!(mask.get_pixel(10, 10)[0] < 30, "corner is background");
}

#[test]
#[ignore = "needs the model files in models/"]
fn embeddings_have_the_configured_size_and_tell_images_apart() {
    let config = Config::default();
    let models = Models::load(&config).expect("models load");
    let embed = |image: RgbImage| {
        let raw = models
            .embedder
            .embed(&DynamicImage::ImageRgb8(image))
            .unwrap();
        imaging::normalized(&raw).unwrap()
    };

    let shirt = embed(shirt_photo());
    let same_shirt = embed(shirt_photo());
    let red = embed(RgbImage::from_pixel(300, 300, Rgb([220, 20, 20])));

    let cosine = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    assert_eq!(shirt.len(), config.embedding_model.dimension);
    assert!(cosine(&shirt, &same_shirt) > 0.999);
    assert!(cosine(&shirt, &red) < 0.95);
}
