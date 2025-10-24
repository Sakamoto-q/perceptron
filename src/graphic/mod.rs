use macroquad::prelude::*;

pub struct Square {
    x: f32,
    y: f32,
    size: f32,
    color: Color,
}

impl Square {
    pub fn new(x: f32, y: f32, size: f32, color: Color) -> Self {
        Square {
            x,
            y,
            size,
            color,
        }
    }

    pub fn draw(&self) {
        draw_rectangle(self.x, self.y, self.size, self.size, self.color);
    }
}