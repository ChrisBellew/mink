use crate::hybrid::HybridIndex;
use anyhow::{Context, Result};
use std::io::{Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"MINKIDX1";
const VERSION: u32 = 1;

pub fn load_or_new(path: &Path) -> HybridIndex {
    if !path.exists() {
        return HybridIndex::default();
    }
    load_strict(path).unwrap_or_default()
}

fn load_strict(path: &Path) -> Result<HybridIndex> {
    let mut file = std::fs::File::open(path)?;
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic)?;
    if &magic != MAGIC {
        anyhow::bail!("invalid index magic");
    }
    let mut ver_bytes = [0u8; 4];
    file.read_exact(&mut ver_bytes)?;
    let ver = u32::from_le_bytes(ver_bytes);
    if ver != VERSION {
        anyhow::bail!("unsupported index version {ver}");
    }
    let mut payload = Vec::new();
    file.read_to_end(&mut payload)?;
    let idx: HybridIndex = serde_json::from_slice(&payload).context("corrupt index payload")?;
    Ok(idx)
}

pub fn save(path: &Path, index: &HybridIndex) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        "{}.tmp",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("index.bin")
    );
    let tmp_path = path.with_file_name(tmp_name);

    let payload = serde_json::to_vec(index)?;
    let mut file = std::fs::File::create(&tmp_path)?;
    file.write_all(MAGIC)?;
    file.write_all(&VERSION.to_le_bytes())?;
    file.write_all(&payload)?;
    file.sync_all()?;

    std::fs::rename(&tmp_path, path)?;
    Ok(())
}
