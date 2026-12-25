use half::f16;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VectorStore {
    pub dim: usize,
    /// Flat row-major f16 bits (`u16`) of L2-normalized vectors.
    pub data: Vec<u16>,
}

impl VectorStore {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            data: Vec::new(),
        }
    }

    pub fn push_normalized(&mut self, vec: &[f32]) {
        if self.dim == 0 || vec.len() != self.dim {
            return;
        }
        let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        let inv = if norm > 1e-8 { 1.0 / norm } else { 1.0 };
        for &v in vec {
            self.data.push(f16::from_f32(v * inv).to_bits());
        }
    }

    pub fn search(&self, query: &[f32], limit: usize) -> Vec<(u32, f32)> {
        if self.dim == 0 || query.len() != self.dim || self.data.is_empty() {
            return Vec::new();
        }
        let q_norm: f32 = query.iter().map(|x| x * x).sum::<f32>().sqrt();
        if q_norm <= 1e-8 {
            return Vec::new();
        }
        let q_unit: Vec<f32> = query.iter().map(|x| x / q_norm).collect();
        let count = self.data.len() / self.dim;

        let mut scores = Vec::with_capacity(count);
        for idx in 0..count {
            let start = idx * self.dim;
            let slice = &self.data[start..start + self.dim];
            let mut dot = 0.0f32;
            for (a, &b_bits) in q_unit.iter().zip(slice.iter()) {
                dot += a * f16::from_bits(b_bits).to_f32();
            }
            scores.push((idx as u32, dot));
        }

        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scores.truncate(limit);
        scores
    }
}
