use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrustLevel {
    ReadOnly,
    #[default]
    #[serde(alias = "sandboxed", alias = "supervised")]
    ApproveForMe,
    FullAccess,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FolderAccess {
    #[default]
    ReadOnly,
    ReadWrite,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MountedFolder {
    pub id: String,
    pub name: String,
    pub path: String,
    #[serde(default)]
    pub access: FolderAccess,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ProviderKind {
    #[default]
    Local,
    #[serde(alias = "openai")]
    Cloud,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CloudConfig {
    pub active_provider: String,
    pub active_model: String,
    pub active_model_name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub openrouter_key: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub openai_key: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub anthropic_key: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub gemini_key: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OpenAiConfig {
    pub api_key: String,
    pub base_url: String,
    pub model: String,
}

impl Default for OpenAiConfig {
    fn default() -> Self {
        Self {
            api_key: String::new(),
            base_url: "https://api.openai.com/v1".to_string(),
            model: "gpt-4o-mini".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub setup_complete: bool,
    pub provider: ProviderKind,
    pub local_model: String,
    pub embed_model: String,
    pub context_tokens: usize,
    pub default_auto_approve: bool,
    #[serde(default)]
    pub default_trust_level: TrustLevel,
    #[serde(default)]
    pub folders: Vec<MountedFolder>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_model_size_gb: Option<f64>,
    #[serde(default)]
    pub cloud: CloudConfig,
    pub openai: OpenAiConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            setup_complete: false,
            provider: ProviderKind::Local,
            local_model: String::new(),
            embed_model: String::new(),
            context_tokens: 16384,
            default_auto_approve: true,
            default_trust_level: TrustLevel::ApproveForMe,
            folders: Vec::new(),
            max_model_size_gb: None,
            cloud: CloudConfig::default(),
            openai: OpenAiConfig::default(),
        }
    }
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read config at {}", path.display()))?;
        let cfg: Self = serde_yaml::from_str(&raw)
            .with_context(|| format!("failed to parse config at {}", path.display()))?;
        Ok(cfg)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let yaml_str = serde_yaml::to_string(self).context("failed to serialize config")?;
        crate::atomic_write(path, yaml_str.as_bytes())
    }

    /// Resolve OpenAI API key from config, falling back to `OPENAI_API_KEY` env var.
    pub fn resolved_openai_key(&self) -> Option<String> {
        self.resolved_provider_key("openai")
    }

    pub fn resolved_provider_key(&self, provider: &str) -> Option<String> {
        let (cfg_val, env_name) = match provider {
            "openrouter" => (self.cloud.openrouter_key.trim(), "OPENROUTER_API_KEY"),
            "openai" => {
                let k = self.cloud.openai_key.trim();
                if !k.is_empty() {
                    return Some(k.to_string());
                }
                (self.openai.api_key.trim(), "OPENAI_API_KEY")
            }
            "anthropic" => (self.cloud.anthropic_key.trim(), "ANTHROPIC_API_KEY"),
            "gemini" => (self.cloud.gemini_key.trim(), "GEMINI_API_KEY"),
            _ => return None,
        };
        if !cfg_val.is_empty() {
            return Some(cfg_val.to_string());
        }
        std::env::var(env_name)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    }

    pub fn connected_cloud_providers(&self) -> Vec<String> {
        ["openrouter", "openai", "anthropic", "gemini"]
            .iter()
            .filter(|p| self.resolved_provider_key(p).is_some())
            .map(|p| (*p).to_string())
            .collect()
    }

    pub fn set_provider_key(&mut self, provider: &str, key: String) {
        let trimmed = key.trim().to_string();
        match provider {
            "openrouter" => self.cloud.openrouter_key = trimmed,
            "openai" => {
                self.cloud.openai_key = trimmed.clone();
                self.openai.api_key = trimmed;
            }
            "anthropic" => self.cloud.anthropic_key = trimmed,
            "gemini" => self.cloud.gemini_key = trimmed,
            _ => {}
        }
    }

    pub fn clear_provider_key(&mut self, provider: &str) {
        match provider {
            "openrouter" => self.cloud.openrouter_key.clear(),
            "openai" => {
                self.cloud.openai_key.clear();
                self.openai.api_key.clear();
            }
            "anthropic" => self.cloud.anthropic_key.clear(),
            "gemini" => self.cloud.gemini_key.clear(),
            _ => {}
        }
        if self.cloud.active_provider == provider {
            self.cloud.active_provider.clear();
            self.cloud.active_model.clear();
            self.cloud.active_model_name.clear();
        }
    }
}
