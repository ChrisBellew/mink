use crate::tokenizer::tokenize;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Bm25Index {
    pub postings: HashMap<String, Vec<(u32, u16)>>,
    pub doc_lens: Vec<u32>,
    pub avgdl: f32,
}

impl Bm25Index {
    pub fn rebuild(&mut self, texts: &[String]) {
        self.postings.clear();
        self.doc_lens.clear();
        let mut total_len = 0u64;

        for (doc_id, text) in texts.iter().enumerate() {
            let tokens = tokenize(text);
            let len = tokens.len() as u32;
            self.doc_lens.push(len);
            total_len += len as u64;

            let mut tf: HashMap<String, u16> = HashMap::new();
            for tok in tokens {
                *tf.entry(tok).or_insert(0) += 1;
            }
            for (term, freq) in tf {
                self.postings
                    .entry(term)
                    .or_default()
                    .push((doc_id as u32, freq));
            }
        }

        self.avgdl = if texts.is_empty() {
            0.0
        } else {
            total_len as f32 / texts.len() as f32
        };
    }

    pub fn search(&self, query: &str, limit: usize) -> Vec<(u32, f32)> {
        if self.doc_lens.is_empty() {
            return Vec::new();
        }
        let n = self.doc_lens.len() as f32;
        let k1 = 1.2f32;
        let b = 0.75f32;
        let avgdl = self.avgdl.max(1.0);

        let mut scores: HashMap<u32, f32> = HashMap::new();
        for term in tokenize(query) {
            let Some(list) = self.postings.get(&term) else {
                continue;
            };
            let df = list.len() as f32;
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
            for &(doc_id, tf) in list {
                let dl = self.doc_lens[doc_id as usize] as f32;
                let tf_f = tf as f32;
                let num = tf_f * (k1 + 1.0);
                let den = tf_f + k1 * (1.0 - b + b * (dl / avgdl));
                *scores.entry(doc_id).or_insert(0.0) += idf * (num / den);
            }
        }

        let mut ranked: Vec<(u32, f32)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(limit);
        ranked
    }
}
