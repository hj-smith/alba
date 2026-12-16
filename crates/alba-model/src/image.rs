use crate::ColorDomain;

/// 交错 RGB 的 f32 图像（`data.len() == width * height * 3`），CPU 参考实现与渲染结果共用。
#[derive(Debug, Clone, PartialEq)]
pub struct ImageF32 {
    pub width: u32,
    pub height: u32,
    pub domain: ColorDomain,
    pub data: Vec<f32>,
}

impl ImageF32 {
    /// 全黑图。
    pub fn new(width: u32, height: u32, domain: ColorDomain) -> Self {
        Self {
            width,
            height,
            domain,
            data: vec![0.0; width as usize * height as usize * 3],
        }
    }

    pub fn pixel(&self, x: u32, y: u32) -> [f32; 3] {
        let i = (y as usize * self.width as usize + x as usize) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    pub fn set_pixel(&mut self, x: u32, y: u32, rgb: [f32; 3]) {
        let i = (y as usize * self.width as usize + x as usize) * 3;
        self.data[i..i + 3].copy_from_slice(&rgb);
    }
}
