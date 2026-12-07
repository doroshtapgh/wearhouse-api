//! Image work around the models: decoding, preparing model inputs, and building the cut-out.
//! Everything here is plain image math, so it is tested without the models.

use std::io::Cursor;

use image::{
    DynamicImage, GrayImage, ImageDecoder, ImageFormat, ImageReader, Limits, Luma, Rgb, RgbImage,
    Rgba, RgbaImage,
    imageops::{self, FilterType},
};

/// RMBG-1.4 works on 1024 x 1024 images.
pub const RMBG_SIZE: u32 = 1024;
/// FashionCLIP works on 224 x 224 images.
pub const CLIP_SIZE: u32 = 224;

const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// Mask values at or above this count as clothing when finding the crop box.
const FOREGROUND_THRESHOLD: u8 = 128;
/// A cut-out smaller than this share of the photo is treated as "no clothing found".
const MIN_FOREGROUND_SHARE: f64 = 0.005;
/// Transparent space kept around the clothing, as a share of the crop's longer side.
const CROP_MARGIN_SHARE: f64 = 0.02;
/// Largest photo side accepted, so a small file cannot expand into a huge image in memory.
const MAX_SIDE: u32 = 8000;

#[derive(Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// Not a JPEG, PNG or WebP file.
    Unsupported,
    /// Looks like a supported format but cannot be read.
    Unreadable,
}

/// Decodes a JPEG, PNG or WebP image and turns it upright using its EXIF orientation,
/// so phone photos are not sideways.
pub fn decode(bytes: &[u8]) -> Result<DynamicImage, DecodeError> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| DecodeError::Unreadable)?;
    match reader.format() {
        Some(ImageFormat::Jpeg | ImageFormat::Png | ImageFormat::WebP) => {}
        _ => return Err(DecodeError::Unsupported),
    }
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    reader.limits(limits);

    let mut decoder = reader.into_decoder().map_err(|_| DecodeError::Unreadable)?;
    let orientation = decoder.orientation().map_err(|_| DecodeError::Unreadable)?;
    let mut image = DynamicImage::from_decoder(decoder).map_err(|_| DecodeError::Unreadable)?;
    image.apply_orientation(orientation);
    Ok(image)
}

/// RMBG-1.4 input: 1024 x 1024, channels first, values scaled to -0.5..0.5.
pub fn rmbg_input(image: &RgbImage) -> Vec<f32> {
    let resized = imageops::resize(image, RMBG_SIZE, RMBG_SIZE, FilterType::Triangle);
    channels_first(&resized, |_, value| value / 255.0 - 0.5)
}

/// Turns RMBG-1.4's 1024 x 1024 output into a mask the size of the original photo.
/// The output is stretched to the full 0..255 range first, like the model's reference code.
pub fn rmbg_mask(output: &[f32], width: u32, height: u32) -> GrayImage {
    let (low, high) = output
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    let range = high - low;
    let small = GrayImage::from_fn(RMBG_SIZE, RMBG_SIZE, |x, y| {
        let value = output[(y * RMBG_SIZE + x) as usize];
        let scaled = if range > f32::EPSILON {
            (value - low) / range
        } else {
            0.0
        };
        Luma([(scaled * 255.0).round().clamp(0.0, 255.0) as u8])
    });
    imageops::resize(&small, width, height, FilterType::Triangle)
}

/// Uses the mask as transparency and crops to the clothing.
/// Returns `None` when the mask holds (almost) nothing.
pub fn cut_out(image: &RgbImage, mask: &GrayImage) -> Option<RgbaImage> {
    let (width, height) = image.dimensions();
    let (mut left, mut top, mut right, mut bottom) = (width, height, 0, 0);
    let mut foreground = 0u64;
    for (x, y, Luma([alpha])) in mask.enumerate_pixels() {
        if *alpha >= FOREGROUND_THRESHOLD {
            foreground += 1;
            left = left.min(x);
            top = top.min(y);
            right = right.max(x);
            bottom = bottom.max(y);
        }
    }
    if (foreground as f64) < MIN_FOREGROUND_SHARE * f64::from(width) * f64::from(height) {
        return None;
    }

    let margin = (f64::from((right - left).max(bottom - top)) * CROP_MARGIN_SHARE).ceil() as u32;
    let left = left.saturating_sub(margin);
    let top = top.saturating_sub(margin);
    let right = (right + margin).min(width - 1);
    let bottom = (bottom + margin).min(height - 1);

    Some(RgbaImage::from_fn(
        right - left + 1,
        bottom - top + 1,
        |x, y| {
            let Rgb([r, g, b]) = *image.get_pixel(left + x, top + y);
            let Luma([alpha]) = *mask.get_pixel(left + x, top + y);
            Rgba([r, g, b, alpha])
        },
    ))
}

pub fn encode_png(image: &RgbaImage) -> Result<Vec<u8>, image::ImageError> {
    let mut bytes = Vec::new();
    image.write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)?;
    Ok(bytes)
}

/// FashionCLIP input, prepared like CLIP's own preprocessing: transparent areas become white,
/// the shorter side is resized to 224, the centre is cropped to 224 x 224, and colours are
/// normalised with CLIP's mean and standard deviation. Channels first.
pub fn clip_input(image: &DynamicImage) -> Vec<f32> {
    let on_white = flatten_on_white(&image.to_rgba8());
    let (width, height) = on_white.dimensions();
    // Rounds the longer side down, as Hugging Face's CLIP processor does.
    let short = u64::from(width.min(height));
    let scaled =
        |side: u32| ((u64::from(side) * u64::from(CLIP_SIZE) / short) as u32).max(CLIP_SIZE);
    let (new_width, new_height) = (scaled(width), scaled(height));
    let resized = imageops::resize(&on_white, new_width, new_height, FilterType::CatmullRom);
    let x = (new_width - CLIP_SIZE) / 2;
    let y = (new_height - CLIP_SIZE) / 2;
    let cropped = imageops::crop_imm(&resized, x, y, CLIP_SIZE, CLIP_SIZE).to_image();
    channels_first(&cropped, |channel, value| {
        (value / 255.0 - CLIP_MEAN[channel]) / CLIP_STD[channel]
    })
}

/// Scales a vector to length 1. Returns `None` for an empty, zero or non-finite vector.
pub fn normalized(vector: &[f32]) -> Option<Vec<f32>> {
    let length = vector
        .iter()
        .map(|v| f64::from(*v).powi(2))
        .sum::<f64>()
        .sqrt();
    if vector.is_empty() || !length.is_finite() || length == 0.0 {
        return None;
    }
    Some(
        vector
            .iter()
            .map(|v| (f64::from(*v) / length) as f32)
            .collect(),
    )
}

fn flatten_on_white(image: &RgbaImage) -> RgbImage {
    RgbImage::from_fn(image.width(), image.height(), |x, y| {
        let Rgba([r, g, b, a]) = *image.get_pixel(x, y);
        let alpha = f32::from(a) / 255.0;
        let blend = |c: u8| (f32::from(c) * alpha + 255.0 * (1.0 - alpha)).round() as u8;
        Rgb([blend(r), blend(g), blend(b)])
    })
}

/// Lays out pixels as [red plane, green plane, blue plane], converting each value with `f`.
fn channels_first(image: &RgbImage, f: impl Fn(usize, f32) -> f32) -> Vec<f32> {
    let plane = (image.width() * image.height()) as usize;
    let mut out = vec![0.0; 3 * plane];
    for (i, pixel) in image.pixels().enumerate() {
        for channel in 0..3 {
            out[channel * plane + i] = f(channel, f32::from(pixel[channel]));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_bytes(image: &DynamicImage, format: ImageFormat) -> Vec<u8> {
        let mut bytes = Vec::new();
        image
            .write_to(&mut Cursor::new(&mut bytes), format)
            .unwrap();
        bytes
    }

    #[test]
    fn decodes_png_jpeg_and_webp() {
        let image = DynamicImage::ImageRgb8(RgbImage::new(4, 3));
        for format in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP] {
            let decoded = decode(&png_bytes(&image, format)).unwrap();
            assert_eq!((decoded.width(), decoded.height()), (4, 3));
        }
    }

    #[test]
    fn rejects_other_files() {
        assert_eq!(decode(b"GIF89a....").unwrap_err(), DecodeError::Unsupported);
        assert_eq!(decode(b"hello").unwrap_err(), DecodeError::Unsupported);
        let mut broken = png_bytes(
            &DynamicImage::ImageRgb8(RgbImage::new(4, 3)),
            ImageFormat::Png,
        );
        broken.truncate(30);
        assert_eq!(decode(&broken).unwrap_err(), DecodeError::Unreadable);
    }

    #[test]
    fn rmbg_input_has_the_model_shape_and_range() {
        let input = rmbg_input(&RgbImage::from_pixel(10, 20, Rgb([255, 0, 128])));

        assert_eq!(input.len(), 3 * 1024 * 1024);
        let plane = 1024 * 1024;
        assert!((input[0] - 0.5).abs() < 1e-6);
        assert!((input[plane] + 0.5).abs() < 1e-6);
        assert!((input[2 * plane] - (128.0 / 255.0 - 0.5)).abs() < 1e-6);
    }

    #[test]
    fn rmbg_mask_is_stretched_and_resized() {
        let mut output = vec![0.2; (RMBG_SIZE * RMBG_SIZE) as usize];
        output[0] = 0.6;

        let mask = rmbg_mask(&output, 2048, 2048);

        assert_eq!(mask.dimensions(), (2048, 2048));
        assert_eq!(mask.get_pixel(0, 0)[0], 255);
        assert_eq!(mask.get_pixel(2000, 2000)[0], 0);
    }

    #[test]
    fn cut_out_crops_to_the_clothing_with_a_margin() {
        let image = RgbImage::from_pixel(200, 100, Rgb([10, 20, 30]));
        let mask = GrayImage::from_fn(200, 100, |x, y| {
            Luma([if (50..150).contains(&x) && (20..80).contains(&y) {
                255
            } else {
                0
            }])
        });

        let cut = cut_out(&image, &mask).unwrap();

        // 100 x 60 clothing plus a 2-pixel margin on each side.
        assert_eq!(cut.dimensions(), (104, 64));
        assert_eq!(cut.get_pixel(0, 0)[3], 0);
        assert_eq!(*cut.get_pixel(52, 32), Rgba([10, 20, 30, 255]));
    }

    #[test]
    fn cut_out_finds_nothing_in_an_empty_mask() {
        let image = RgbImage::new(100, 100);
        assert!(cut_out(&image, &GrayImage::new(100, 100)).is_none());
        let speck = GrayImage::from_fn(100, 100, |x, y| {
            Luma([if x < 2 && y < 2 { 255 } else { 0 }])
        });
        assert!(cut_out(&image, &speck).is_none());
    }

    #[test]
    fn clip_input_flattens_transparency_onto_white_and_normalises() {
        let transparent = DynamicImage::ImageRgba8(RgbaImage::new(300, 600));

        let input = clip_input(&transparent);

        assert_eq!(input.len(), 3 * 224 * 224);
        for channel in 0..3 {
            let expected = (1.0 - CLIP_MEAN[channel]) / CLIP_STD[channel];
            assert!((input[channel * 224 * 224] - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn normalized_scales_to_length_one() {
        assert_eq!(normalized(&[3.0, 4.0]).unwrap(), vec![0.6, 0.8]);
        assert!(normalized(&[0.0, 0.0]).is_none());
        assert!(normalized(&[f32::NAN]).is_none());
        assert!(normalized(&[]).is_none());
    }
}
