use macroquad::prelude::Color;
use crate::graphic::Square;

pub struct Layer {
    pub weights: Vec<Vec<f64>>,
    pub bias: Vec<f64>,
    pub output: Vec<f64>,
    pub input_cache: Vec<f64>,
    weight_min_max_cache: Option<(f64, f64)>,
}

pub struct Input {
    pub layer: Layer,
}

pub struct Output {
    pub layer: Layer,
}

pub struct Hidden {
    pub layers: Vec<Layer>,
}

pub struct MLP {
    pub input_layer: Input,
    pub hidden_layer: Hidden,
    pub output_layer: Output,
}

impl Layer {
    pub fn new(input_size: usize, output_size: usize) -> Self {
        use rand::Rng;
        let mut rng = rand::thread_rng();
        let std_dev = (2.0 / input_size as f64).sqrt();
        let mut weights = vec![vec![0.0; input_size]; output_size];

        for weight_row in weights.iter_mut() {
            for weight in weight_row.iter_mut() {
                *weight = rng.gen_range(-std_dev..std_dev);
            }
        }

        let bias = vec![0.0; output_size];
        let output = vec![0.0; output_size];
        let input_cache = vec![0.0; input_size];

        Self { 
            weights, 
            bias, 
            output, 
            input_cache,
            weight_min_max_cache: None,
        }
    }

    #[inline]
    pub fn forward(&mut self, input: &[f64]) -> &[f64] {
        self.input_cache.copy_from_slice(input);
        
        // 벡터화된 연산으로 최적화
        for (i, weight_row) in self.weights.iter().enumerate() {
            let mut sum = self.bias[i];
            
            // 컴파일러가 SIMD 최적화를 적용할 수 있도록 명시적인 루프
            for (w, &inp) in weight_row.iter().zip(input.iter()) {
                sum += w * inp;
            }
            
            // ReLU를 branchless로 최적화
            self.output[i] = if sum > 0.0 { sum } else { 0.0 };
        }
        &self.output
    }

    #[inline(always)]
    fn relu_derivative(x: f64) -> f64 {
        if x > 0.0 { 1.0 } else { 0.0 }
    }

    pub fn backward(&mut self, grad_output: &[f64], learning_rate: f64) -> Vec<f64> {
        let output_size = self.weights.len();
        let input_size = self.weights[0].len();
        let mut grad_input = vec![0.0; input_size];

        // 캐시 무효화
        self.weight_min_max_cache = None;

        for i in 0..output_size {
            let grad_act = grad_output[i] * Self::relu_derivative(self.output[i]);
            
            // 한 번의 루프로 통합
            for j in 0..input_size {
                grad_input[j] += self.weights[i][j] * grad_act;
                self.weights[i][j] -= learning_rate * grad_act * self.input_cache[j];
            }
            self.bias[i] -= learning_rate * grad_act;
        }

        grad_input
    }

    // min/max 계산 최적화 (캐싱 사용)
    fn get_weight_min_max(&mut self) -> (f64, f64) {
        if let Some(cached) = self.weight_min_max_cache {
            return cached;
        }

        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        
        for row in &self.weights {
            for &w in row {
                min = min.min(w);
                max = max.max(w);
            }
        }
        
        self.weight_min_max_cache = Some((min, max));
        (min, max)
    }

    pub fn weight_to_color(&mut self, value: f64) -> Color {
        let (min, max) = self.get_weight_min_max();
        Self::value_to_color_internal(value, min, max)
    }

    pub fn output_to_color(&self, value: f64) -> Color {
        let (min, max) = Layer::get_min_max(&self.output);
        Self::value_to_color_internal(value, min, max)
    }

    pub fn bias_to_color(&self, value: f64) -> Color {
        let (min, max) = Layer::get_min_max(&self.bias);
        Self::value_to_color_internal(value, min, max)
    }

    #[inline]
    fn get_min_max(values: &[f64]) -> (f64, f64) {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        
        for &val in values {
            min = min.min(val);
            max = max.max(val);
        }
        
        (min, max)
    }

    #[inline]
    fn value_to_color_internal(value: f64, min: f64, max: f64) -> Color {
        let range = max - min;
        if range == 0.0 {
            return Color::from_rgba(128, 128, 128, 255);
        }

        let normalized = ((value - min) / range).clamp(0.0, 1.0);

        let (r, g, b) = if normalized < 0.5 {
            let t = normalized * 2.0;
            ((t * 255.0) as u8, 0u8, 255u8)
        } else {
            let t = (normalized - 0.5) * 2.0;
            (255u8, 0u8, (255.0 * (1.0 - t)) as u8)
        };

        Color::from_rgba(r, g, b, 255)
    }

    pub fn get_weight_squares(&mut self, x: f32, y: f32, size: f32) -> Vec<Square> {
        let output_size = self.weights.len();
        if output_size == 0 {
            return Vec::new();
        }
        let input_size = self.weights[0].len();
        
        let mut squares = Vec::with_capacity(output_size * input_size);
        let (min, max) = self.get_weight_min_max();

        for (i, row) in self.weights.iter().enumerate() {
            for (j, &weight) in row.iter().enumerate() {
                let color = Self::value_to_color_internal(weight, min, max);
                let sq_x = x + (j as f32) * size;
                let sq_y = y + (i as f32) * size;
                squares.push(Square::new(sq_x, sq_y, size, color));
            }
        }

        squares
    }

    pub fn get_bias_squares(&self, x: f32, y: f32, size: f32) -> Vec<Square> {
        let mut squares = Vec::with_capacity(self.bias.len());

        for (i, &bias_val) in self.bias.iter().enumerate() {
            let color = self.bias_to_color(bias_val);
            let sq_y = y + (i as f32) * size;
            squares.push(Square::new(x, sq_y, size, color));
        }

        squares
    }

    pub fn get_output_squares(&self, x: f32, y: f32, size: f32) -> Vec<Square> {
        let mut squares = Vec::with_capacity(self.output.len());

        for (i, &out_val) in self.output.iter().enumerate() {
            let color = self.output_to_color(out_val);
            let sq_x = x + (i as f32) * size;
            squares.push(Square::new(sq_x, y, size, color));
        }

        squares
    }

    pub fn draw_weight_squares(&mut self, x: f32, y: f32, size: f32) {
        for square in self.get_weight_squares(x, y, size) {
            square.draw();
        }
    }

    pub fn draw_bias_squares(&self, x: f32, y: f32, size: f32) {
        for square in self.get_bias_squares(x, y, size) {
            square.draw();
        }
    }

    pub fn draw_output_squares(&self, x: f32, y: f32, size: f32) {
        for square in self.get_output_squares(x, y, size) {
            square.draw();
        }
    }

    pub fn get_output_grid_squares(&self, x: f32, y: f32, size: f32, cols: usize) -> Vec<Square> {
        let mut squares = Vec::with_capacity(self.output.len());

        for (idx, &out_val) in self.output.iter().enumerate() {
            let color = self.output_to_color(out_val);
            let row = idx / cols;
            let col = idx % cols;
            let sq_x = x + (col as f32) * size;
            let sq_y = y + (row as f32) * size;
            squares.push(Square::new(sq_x, sq_y, size, color));
        }

        squares
    }

    pub fn get_bias_grid_squares(&self, x: f32, y: f32, size: f32, cols: usize) -> Vec<Square> {
        let mut squares = Vec::with_capacity(self.bias.len());

        for (idx, &bias_val) in self.bias.iter().enumerate() {
            let color = self.bias_to_color(bias_val);
            let row = idx / cols;
            let col = idx % cols;
            let sq_x = x + (col as f32) * size;
            let sq_y = y + (row as f32) * size;
            squares.push(Square::new(sq_x, sq_y, size, color));
        }

        squares
    }

    pub fn get_weight_grid_squares(&mut self, x: f32, y: f32, size: f32, cols: usize) -> Vec<Square> {
        let output_size = self.weights.len();
        if output_size == 0 {
            return Vec::new();
        }
        let input_size = self.weights[0].len();
        let total = output_size * input_size;

        let mut squares = Vec::with_capacity(total);
        let (min, max) = self.get_weight_min_max();

        for idx in 0..total {
            let i = idx / input_size;
            let j = idx % input_size;
            let color = Self::value_to_color_internal(self.weights[i][j], min, max);
            let row = idx / cols;
            let col = idx % cols;
            let sq_x = x + (col as f32) * size;
            let sq_y = y + (row as f32) * size;
            squares.push(Square::new(sq_x, sq_y, size, color));
        }

        squares
    }

    pub fn draw_output_grid_squares(&self, x: f32, y: f32, size: f32, cols: usize) {
        for square in self.get_output_grid_squares(x, y, size, cols) {
            square.draw();
        }
    }

    pub fn draw_bias_grid_squares(&self, x: f32, y: f32, size: f32, cols: usize) {
        for square in self.get_bias_grid_squares(x, y, size, cols) {
            square.draw();
        }
    }

    pub fn draw_weight_grid_squares(&mut self, x: f32, y: f32, size: f32, cols: usize) {
        for square in self.get_weight_grid_squares(x, y, size, cols) {
            square.draw();
        }
    }

    pub fn get_input_image_squares(input: &[f64], x: f32, y: f32, size: f32, width: usize) -> Vec<Square> {
        if input.is_empty() {
            return Vec::new();
        }

        let mut squares = Vec::with_capacity(input.len());
        let (min, max) = Self::get_min_max(input);
        let range = max - min;

        for (idx, &val) in input.iter().enumerate() {
            let row = idx / width;
            let col = idx % width;
            let sq_x = x + (col as f32) * size;
            let sq_y = y + (row as f32) * size;

            let color = if range == 0.0 {
                Color::from_rgba(128, 128, 128, 255)
            } else {
                let normalized = ((val - min) / range).clamp(0.0, 1.0);
                if normalized < 0.5 {
                    let t = normalized * 2.0;
                    Color::from_rgba((t * 255.0) as u8, 0, 255, 255)
                } else {
                    let t = (normalized - 0.5) * 2.0;
                    Color::from_rgba(255, 0, (255.0 * (1.0 - t)) as u8, 255)
                }
            };

            squares.push(Square::new(sq_x, sq_y, size, color));
        }

        squares
    }

    pub fn draw_input_image(input: &[f64], x: f32, y: f32, size: f32, width: usize) {
        for square in Self::get_input_image_squares(input, x, y, size, width) {
            square.draw();
        }
    }

    pub fn get_weight_summary(&self) -> Vec<f64> {
        self.weights
            .iter()
            .map(|row| {
                if row.is_empty() {
                    0.0
                } else {
                    row.iter().sum::<f64>() / row.len() as f64
                }
            })
            .collect()
    }

    pub fn get_weight_summary_grid_squares(&self, x: f32, y: f32, size: f32, cols: usize) -> Vec<Square> {
        let summary = self.get_weight_summary();
        if summary.is_empty() || cols == 0 {
            return Vec::new();
        }

        let (min, max) = Layer::get_min_max(&summary);

        summary
            .iter()
            .enumerate()
            .map(|(idx, &val)| {
                let color = Layer::value_to_color_internal(val, min, max);
                let row = idx / cols;
                let col = idx % cols;
                let sq_x = x + (col as f32) * size;
                let sq_y = y + (row as f32) * size;
                Square::new(sq_x, sq_y, size, color)
            })
            .collect()
    }

    pub fn draw_weight_summary_grid(&self, x: f32, y: f32, size: f32, cols: usize) {
        for square in self.get_weight_summary_grid_squares(x, y, size, cols) {
            square.draw();
        }
    }
}

impl Input {
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        Self {
            layer: Layer::new(input_size, hidden_size),
        }
    }

    #[inline]
    pub fn forward(&mut self, input: &[f64]) -> &[f64] {
        self.layer.forward(input)
    }

    pub fn backward(&mut self, grad_output: &[f64], lr: f64) -> Vec<f64> {
        self.layer.backward(grad_output, lr)
    }
}

impl Hidden {
    pub fn new(layer_sizes: Vec<usize>) -> Self {
        let mut layers = Vec::with_capacity(layer_sizes.len() - 1);
        for i in 0..layer_sizes.len() - 1 {
            layers.push(Layer::new(layer_sizes[i], layer_sizes[i + 1]));
        }
        Self { layers }
    }

    pub fn forward(&mut self, input: &[f64]) -> Vec<f64> {
        let mut current_input = input.to_vec();
        for layer in &mut self.layers {
            current_input = layer.forward(&current_input).to_vec();
        }
        current_input
    }

    pub fn backward(&mut self, grad_output: &[f64], lr: f64) -> Vec<f64> {
        let mut grad = grad_output.to_vec();
        for layer in self.layers.iter_mut().rev() {
            grad = layer.backward(&grad, lr);
        }
        grad
    }
}

impl Output {
    pub fn new(hidden_size: usize, output_size: usize) -> Self {
        Self {
            layer: Layer::new(hidden_size, output_size),
        }
    }

    #[inline]
    pub fn forward(&mut self, input: &[f64]) -> &[f64] {
        self.layer.forward(input)
    }

    pub fn backward(&mut self, grad_output: &[f64], lr: f64) -> Vec<f64> {
        self.layer.backward(grad_output, lr)
    }
}

impl MLP {
    #[inline]
    pub fn forward(&mut self, input: &[f64]) -> &[f64] {
        let hidden_output = self.input_layer.forward(input);
        let hidden_output = self.hidden_layer.forward(hidden_output);
        self.output_layer.forward(&hidden_output)
    }

    pub fn train_step(&mut self, input: &[f64], target: &[f64], lr: f64) -> f64 {
        let output = self.forward(input);
        let output_len = output.len() as f64;
        let mut loss = 0.0;
        let mut grad_output = vec![0.0; output.len()];

        // MSE 손실 계산 최적화
        for i in 0..output.len() {
            let diff = output[i] - target[i];
            loss += diff * diff;
            grad_output[i] = 2.0 * diff / output_len;
        }

        let grad_hidden = self.output_layer.backward(&grad_output, lr);
        let grad_mid = self.hidden_layer.backward(&grad_hidden, lr);
        let _ = self.input_layer.backward(&grad_mid, lr);

        loss
    }
}