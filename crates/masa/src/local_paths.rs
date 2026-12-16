//! Machine-local paths.
//!
//! Nothing in this repository names a home directory. Copy
//! `masa.local.toml.example` to `masa.local.toml` at the repository root.
//! That file may set `checkpoint`, `reference`, `reference_frames`, and
//! `masa_root`. A variable overrides the file: `MASA_CHECKPOINT`,
//! `MASA_REFERENCE`, `MASA_REFERENCE_FRAMES`, and `MASA_ROOT`. `MASA_CONFIG`
//! names a different file.
//!
//! A relative path is relative to the repository root. The file is a flat
//! table of quoted strings: `key = "value"`, with `#` comments.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Checkpoint, parity fixtures, and the upstream checkout for this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalPaths {
    checkpoint: PathBuf,
    reference: PathBuf,
    reference_frames: PathBuf,
    masa_root: Option<PathBuf>,
}

impl LocalPaths {
    /// Read `masa.local.toml` at the repository root, then apply the environment.
    pub fn load() -> Result<Self, String> {
        let root = repo_root();
        let env = process_env();
        let file = config_file(&root, &env)?;
        let text = match &file {
            Some(path) => std::fs::read_to_string(path)
                .map_err(|err| format!("cannot read {}: {err}", path.display()))?,
            None => String::new(),
        };
        Self::from_text(&root, &text, &env).map_err(|err| match &file {
            Some(path) => format!("{}: {err}", path.display()),
            None => err,
        })
    }

    /// `gdino_masa.pth`. Default `saved_models/masa_models/gdino_masa.pth`.
    pub fn checkpoint(&self) -> &Path {
        &self.checkpoint
    }

    /// One-frame parity fixture. Default `demo_outputs/reference/frame0.safetensors`.
    pub fn reference(&self) -> &Path {
        &self.reference
    }

    /// Eight-frame parity fixture. Default `demo_outputs/reference/frames0-7.safetensors`.
    pub fn reference_frames(&self) -> &Path {
        &self.reference_frames
    }

    /// Upstream MASA checkout, for `tools/reference_frame.py`. Unset until configured.
    pub fn masa_root(&self) -> Option<&Path> {
        self.masa_root.as_deref()
    }

    fn from_text(root: &Path, text: &str, env: &HashMap<String, String>) -> Result<Self, String> {
        let table = parse_table(text)?;
        Ok(Self {
            checkpoint: required(
                root,
                env,
                "MASA_CHECKPOINT",
                table.get("checkpoint").map(String::as_str),
                "saved_models/masa_models/gdino_masa.pth",
            ),
            reference: required(
                root,
                env,
                "MASA_REFERENCE",
                table.get("reference").map(String::as_str),
                "demo_outputs/reference/frame0.safetensors",
            ),
            reference_frames: required(
                root,
                env,
                "MASA_REFERENCE_FRAMES",
                table.get("reference_frames").map(String::as_str),
                "demo_outputs/reference/frames0-7.safetensors",
            ),
            masa_root: optional(root, env, "MASA_ROOT", table.get("masa_root").map(String::as_str)),
        })
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn process_env() -> HashMap<String, String> {
    ["MASA_CONFIG", "MASA_CHECKPOINT", "MASA_REFERENCE", "MASA_REFERENCE_FRAMES", "MASA_ROOT"]
        .into_iter()
        .filter_map(|key| {
            std::env::var(key)
                .ok()
                .filter(|value| !value.is_empty())
                .map(|value| (key.to_string(), value))
        })
        .collect()
}

fn config_file(root: &Path, env: &HashMap<String, String>) -> Result<Option<PathBuf>, String> {
    if let Some(raw) = env.get("MASA_CONFIG") {
        let path = locate(root, raw);
        if !path.is_file() {
            return Err(format!("MASA_CONFIG {} is not a file", path.display()));
        }
        return Ok(Some(path));
    }
    let path = root.join("masa.local.toml");
    Ok(path.is_file().then_some(path))
}

fn required(
    root: &Path,
    env: &HashMap<String, String>,
    key: &str,
    configured: Option<&str>,
    default_rel: &str,
) -> PathBuf {
    match env.get(key).map(String::as_str).or(configured) {
        Some(raw) => locate(root, raw),
        None => root.join(default_rel),
    }
}

fn optional(
    root: &Path,
    env: &HashMap<String, String>,
    key: &str,
    configured: Option<&str>,
) -> Option<PathBuf> {
    env.get(key).map(String::as_str).or(configured).map(|raw| locate(root, raw))
}

fn locate(root: &Path, raw: &str) -> PathBuf {
    let path = PathBuf::from(raw);
    if path.is_absolute() {
        path
    } else {
        root.join(path)
    }
}

fn parse_table(text: &str) -> Result<HashMap<String, String>, String> {
    let mut table = HashMap::new();
    for (index, raw) in text.lines().enumerate() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            return Err(format!("line {}: expected key = \"value\"", index + 1));
        };
        let key = key.trim();
        if key.is_empty() || key.contains(char::is_whitespace) {
            return Err(format!("line {}: invalid key", index + 1));
        }
        let value = unquote(value.trim()).map_err(|err| format!("line {}: {err}", index + 1))?;
        if table.insert(key.to_string(), value).is_some() {
            return Err(format!("line {}: duplicate key {key}", index + 1));
        }
    }
    Ok(table)
}

fn strip_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = line.char_indices();
    while let Some((index, ch)) = chars.next() {
        if ch == '\\' && (in_single || in_double) {
            chars.next();
            continue;
        }
        match ch {
            '"' if !in_single => in_double = !in_double,
            '\'' if !in_double => in_single = !in_single,
            '#' if !in_single && !in_double => return &line[..index],
            _ => {}
        }
    }
    line
}

fn unquote(value: &str) -> Result<String, String> {
    let mut chars = value.chars();
    let quote = match chars.next() {
        Some(quote @ ('"' | '\'')) => quote,
        _ => return Err("value must be a quoted string".to_string()),
    };
    let mut out = String::new();
    let mut escaped = false;
    let mut closed = false;
    for ch in chars {
        if closed {
            return Err("trailing characters after the string".to_string());
        }
        if escaped {
            match ch {
                '\\' | '"' | '\'' => out.push(ch),
                other => return Err(format!("unknown escape \\{other}")),
            }
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == quote {
            closed = true;
            continue;
        }
        out.push(ch);
    }
    if escaped || !closed {
        return Err("unterminated string".to_string());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolve(text: &str, env: &[(&str, &str)]) -> Result<LocalPaths, String> {
        let env = env.iter().map(|(key, value)| (key.to_string(), value.to_string())).collect();
        LocalPaths::from_text(Path::new("repo"), text, &env)
    }

    #[test]
    fn defaults_when_the_file_is_empty() {
        let paths = resolve("", &[]).unwrap();
        assert_eq!(paths.checkpoint(), Path::new("repo/saved_models/masa_models/gdino_masa.pth"));
        assert_eq!(paths.reference(), Path::new("repo/demo_outputs/reference/frame0.safetensors"));
        assert_eq!(
            paths.reference_frames(),
            Path::new("repo/demo_outputs/reference/frames0-7.safetensors")
        );
        assert_eq!(paths.masa_root(), None);
    }

    #[test]
    fn relative_config_joins_the_repository_root_and_env_wins() {
        let text = "\
checkpoint = \"weights/gdino_masa.pth\"
masa_root = \"upstream/masa\"
reference = \"fixtures/frame0.safetensors\"
";
        let paths = resolve(text, &[("MASA_CHECKPOINT", "other/gdino_masa.pth")]).unwrap();
        assert_eq!(paths.checkpoint(), Path::new("repo/other/gdino_masa.pth"));
        assert_eq!(paths.masa_root(), Some(Path::new("repo/upstream/masa")));
        assert_eq!(paths.reference(), Path::new("repo/fixtures/frame0.safetensors"));
    }

    #[test]
    fn an_absolute_value_is_kept() {
        let paths = resolve("checkpoint = \"/weights/gdino_masa.pth\"\n", &[]).unwrap();
        assert_eq!(paths.checkpoint(), Path::new("/weights/gdino_masa.pth"));
    }

    #[test]
    fn comments_and_escapes_parse() {
        let paths = resolve("checkpoint = \"weights/say \\\"hi\\\"\" # not a path\n", &[]).unwrap();
        assert_eq!(paths.checkpoint(), Path::new("repo/weights/say \"hi\""));
    }

    #[test]
    fn a_bad_line_names_its_number() {
        let err = resolve("checkpoint = weights/gdino_masa.pth\n", &[]).unwrap_err();
        assert!(err.contains("line 1"), "{err}");
    }

    #[test]
    fn the_example_file_parses_as_defaults() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../masa.local.toml.example");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("{}: {err}", path.display()));
        let paths = LocalPaths::from_text(Path::new("repo"), &text, &HashMap::new()).unwrap();
        assert_eq!(paths.checkpoint(), Path::new("repo/saved_models/masa_models/gdino_masa.pth"));
        assert_eq!(paths.masa_root(), None);
    }
}
