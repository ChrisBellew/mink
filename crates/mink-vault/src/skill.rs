use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub body: String,
    pub path: PathBuf,
}

#[derive(Debug, Deserialize, Default)]
struct SkillFrontmatter {
    name: Option<String>,
    description: Option<String>,
}

pub fn load_skills(skills_dir: &Path) -> Result<Vec<Skill>> {
    if !skills_dir.exists() {
        return Ok(Vec::new());
    }
    let mut skills = Vec::new();
    for entry in std::fs::read_dir(skills_dir)
        .with_context(|| format!("failed to read skills dir {}", skills_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("md") {
            continue;
        }
        if let Ok(skill) = parse_skill_file(&path) {
            skills.push(skill);
        }
    }
    skills.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(skills)
}

pub fn parse_skill_file(path: &Path) -> Result<Skill> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read skill {}", path.display()))?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("skill")
        .to_string();

    let (fm, body) = split_optional_frontmatter(&raw);
    let name = fm
        .name
        .map(|s| s.trim().trim_start_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or(stem);

    let description = fm
        .description
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| first_non_empty_line(&body));

    Ok(Skill {
        name,
        description,
        body: body.trim().to_string(),
        path: path.to_path_buf(),
    })
}

pub fn create_skill(skills_dir: &Path, name: &str, content: &str) -> Result<Skill> {
    std::fs::create_dir_all(skills_dir)?;
    let slug = sanitize_skill_name(name);
    let path = skills_dir.join(format!("{slug}.md"));
    crate::atomic_write(&path, content.as_bytes())?;
    parse_skill_file(&path)
}

fn sanitize_skill_name(name: &str) -> String {
    let s: String = name
        .trim()
        .trim_start_matches('/')
        .to_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = s.trim_matches('-');
    if trimmed.is_empty() {
        "custom-skill".to_string()
    } else {
        trimmed.to_string()
    }
}

fn split_optional_frontmatter(raw: &str) -> (SkillFrontmatter, String) {
    let normalized = raw.replace("\r\n", "\n");
    if let Some(rest) = normalized.strip_prefix("---\n")
        && let Some(end_idx) = rest.find("\n---\n")
    {
        let yaml_part = &rest[..end_idx];
        let body_part = &rest[end_idx + 5..];
        if let Ok(fm) = serde_yaml::from_str::<SkillFrontmatter>(yaml_part) {
            return (fm, body_part.to_string());
        }
    }
    (SkillFrontmatter::default(), normalized)
}

fn first_non_empty_line(body: &str) -> String {
    body.lines()
        .map(|l| l.trim().trim_start_matches('#').trim())
        .find(|l| !l.is_empty())
        .unwrap_or("Custom skill")
        .chars()
        .take(120)
        .collect()
}
