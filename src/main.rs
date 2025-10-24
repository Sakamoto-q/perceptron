use macroquad::prelude::*;
use std::time::{Duration, Instant};
use image::ImageReader;
use std::fs;
use ::rand::seq::SliceRandom;
use ::rand::thread_rng;

use crate::mlp::Layer;

mod mlp;
mod graphic;

const LABELS: [&str; 2] = ["cat", "dog"];

fn window_conf() -> Conf {
    Conf {
        window_title: "MLP".to_owned(),
        window_width: 995,
        window_height: 340,
        ..Default::default()
    }
}

fn softmax(values: &[f64]) -> Vec<f64> {
    let max_val = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exp_values: Vec<f64> = values.iter().map(|&x| (x - max_val).exp()).collect();
    let sum: f64 = exp_values.iter().sum();
    exp_values.iter().map(|&x| x / sum).collect()
}

fn load_image_as_vec(
    path: &str,
    grayscale: bool,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let img = ImageReader::open(path)?.decode()?;

    let data = if grayscale {
        let gray = img.to_luma8();
        gray.into_raw().into_iter().map(|p| p as f64 / 255.0).collect()
    } else {
        let rgb = img.to_rgb8();
        rgb.into_raw().into_iter().map(|v| v as f64 / 255.0).collect()
    };

    Ok(data)
}

fn load_images_from_folder(
    folder_path: &str,
    grayscale: bool,
) -> Result<Vec<Vec<f64>>, Box<dyn std::error::Error>> {
    let mut images: Vec<_> = fs::read_dir(folder_path)?
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| {
            let path = entry.path();
            if path.is_file() {
                if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                    let ext_lower = ext.to_ascii_lowercase();
                    if matches!(ext_lower.as_str(), "png" | "jpg" | "jpeg" | "bmp") {
                        return Some(path);
                    }
                }
            }
            None
        })
        .collect();

    let mut rng = thread_rng();
    images.shuffle(&mut rng);

    let all_images: Vec<Vec<f64>> = images
        .into_iter()
        .filter_map(|path| load_image_as_vec(path.to_str().unwrap(), grayscale).ok())
        .collect();

    Ok(all_images)
}


fn calculate_mean_std(dataset: &[Vec<f64>]) -> (f64, f64) {
    let total_count: usize = dataset.iter().map(|v| v.len()).sum();
    let sum: f64 = dataset.iter().flat_map(|v| v.iter()).sum();
    let mean = sum / total_count as f64;
    
    let variance: f64 = dataset
        .iter()
        .flat_map(|v| v.iter())
        .map(|&x| (x - mean).powi(2))
        .sum::<f64>() / total_count as f64;
    
    let std = variance.sqrt();
    (mean, std)
}

#[inline]
fn z_score_normalize(input: &mut [f64], mean: f64, std: f64) {
    if std == 0.0 {
        input.fill(0.0);
        return;
    }
    let inv_std = 1.0 / std;
    for val in input.iter_mut() {
        *val = (*val - mean) * inv_std;
    }
}

#[macroquad::main(window_conf)]
async fn main() {
    let mut last_run = Instant::now();
    let interval = Duration::from_millis(100);

    let cat_images = load_images_from_folder("./dataset/train/a_cats", true)
        .expect("Failed to load cat images");
    let dog_images = load_images_from_folder("./dataset/train/a_dogs", true)
        .expect("Failed to load dog images");

    let total_samples = cat_images.len() + dog_images.len();
    let mut train_x = Vec::with_capacity(total_samples);
    let mut train_y = Vec::with_capacity(total_samples);

    let cat_label = vec![1.0, 0.0];
    let dog_label = vec![0.0, 1.0];

    let cat_len = cat_images.len();
    let dog_len = dog_images.len();
    let max_batches = cat_len.max(dog_len).div_ceil(5);

    for batch in 0..max_batches {
        let cat_start = batch * 15;
        let cat_end = (cat_start + 15).min(cat_len);
        
        for i in cat_start..cat_end {
            train_x.push(cat_images[i].clone());
            train_y.push(cat_label.clone());
        }

        let dog_start = batch * 15;
        let dog_end = (dog_start + 15).min(dog_len);
        
        for i in dog_start..dog_end {
            train_x.push(dog_images[i].clone());
            train_y.push(dog_label.clone());
        }
    }

    let (mean, std) = calculate_mean_std(&train_x);
    for img in train_x.iter_mut() {
        z_score_normalize(img, mean, std);
    }

    let mut mlp_net = mlp::MLP {
        input_layer: mlp::Input::new(16384, 1024),
        hidden_layer: mlp::Hidden::new(vec![1024, 512, 256]),
        output_layer: mlp::Output::new(256, 2),
    };

    println!("Loaded {} training samples.", train_x.len());

    let mut sample_index = 0;
    let train_len = train_x.len();

    let size = 5.0;
    let cols = 64;
    let spacing = 5.0;
    let img_pixel_size = 2.5;
    let img_width = 128;

    let base_x = 10.0;
    let img_section_width = img_pixel_size * img_width as f32 + spacing;
    let bias_x = base_x + img_section_width;
    let output_x = bias_x + cols as f32 * size + spacing;
    let outputsize = 10.0;

    loop {
        clear_background(BLACK);

        let now = Instant::now();
        if now.duration_since(last_run) >= interval {
            let input = &train_x[sample_index];
            let target = &train_y[sample_index];

            let loss = mlp_net.train_step(input, target, 0.005);
            println!("Sample {sample_index} | Loss: {loss:.5}");

            sample_index = (sample_index + 1) % train_len;
            last_run = now;
        }

        let output = mlp_net.forward(&train_x[sample_index]);
        let probabilities = softmax(output);

        let mut y_offset = 10.0;
        Layer::draw_input_image(&train_x[sample_index], base_x, y_offset, img_pixel_size, img_width);

        y_offset = 10.0;
        mlp_net.input_layer.layer.draw_bias_grid_squares(bias_x, y_offset, size, cols);
        y_offset += (mlp_net.input_layer.layer.output.len() as f32 / cols as f32).ceil() * size + spacing;

        for hidden_layer in mlp_net.hidden_layer.layers.iter() {
            hidden_layer.draw_bias_grid_squares(bias_x, y_offset, size, cols);
            y_offset += (hidden_layer.output.len() as f32 / cols as f32).ceil() * size + spacing;
        }

        mlp_net.input_layer.layer.draw_weight_summary_grid(bias_x, y_offset, size, cols);
        y_offset += (mlp_net.input_layer.layer.output.len() as f32 / cols as f32).ceil() * size + spacing;

        for hidden_layer in mlp_net.hidden_layer.layers.iter() {
            hidden_layer.draw_weight_summary_grid(bias_x, y_offset, size, cols);
            y_offset += (hidden_layer.output.len() as f32 / cols as f32).ceil() * size + spacing;
        }


        y_offset = 10.0;
        mlp_net.input_layer.layer.draw_output_grid_squares(output_x, y_offset, size, cols);
        y_offset += (mlp_net.input_layer.layer.output.len() as f32 / cols as f32).ceil() * size + spacing;

        for hidden_layer in mlp_net.hidden_layer.layers.iter() {
            hidden_layer.draw_output_grid_squares(output_x, y_offset, size, cols);
            y_offset += (hidden_layer.output.len() as f32 / cols as f32).ceil() * size + spacing;
        }

        mlp_net.output_layer.layer.draw_output_grid_squares(output_x, y_offset, outputsize, 2);

        let bias_x_0: f32 = output_x + outputsize*2.0 + spacing;

        mlp_net.output_layer.layer.draw_bias_grid_squares(bias_x_0, y_offset, outputsize, 2);

        let bias_x_1 = bias_x_0 + outputsize*2.0 + spacing;

        mlp_net.output_layer.layer.draw_weight_summary_grid(bias_x_1, y_offset, outputsize, 2);

        let text_x = output_x as f32;
        let mut text_y= y_offset + 25.0;
        
        draw_text(
            &format!("{}: {:.2}%", LABELS[0], probabilities[0] * 100.0),
            text_x,
            text_y,
            20.0,
            WHITE,
        );
        
        text_y += 15.0;

        draw_text(
            &format!("{}: {:.2}%", LABELS[1], probabilities[1] * 100.0),
            text_x,
            text_y,
            20.0,
            WHITE,
        );

        text_y += 30.0;

        draw_text(
            "================",
            text_x,
            text_y,
            20.0,
            WHITE,
        );

        text_y += 15.0;

        let predicted_index = probabilities
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(idx, _)| idx)
            .unwrap_or(0);

        let predicted_label = LABELS[predicted_index];

        let actual_index = train_y[sample_index]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(idx, _)| idx)
            .unwrap_or(0);

        let actual_label = LABELS[actual_index];

        draw_text(
            &format!("actual    : {}", actual_label),
            text_x,
            text_y,
            20.0,
            WHITE,
        );

        text_y += 15.0;

        draw_text(
            &format!("prediction: {}", predicted_label),
            text_x,
            text_y,
            20.0,
            WHITE,
        );

        next_frame().await;
    }
}