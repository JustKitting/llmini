use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use super::env_nonempty;
use crate::AppResult;

mod info;
mod paths;

pub(super) use crate::fs_utils::ensure_parent;
pub(super) use info::build_run_info;
use paths::default_run_dir;

#[derive(Clone)]
pub(super) struct RunOutput {
    dir: PathBuf,
}

impl RunOutput {
    pub(super) fn new(dataset: &str, label: &str) -> AppResult<Self> {
        let dir = match env_nonempty("TRAIN_RUN_DIR") {
            Some(dir) => {
                let dir = PathBuf::from(dir);
                if dir.exists() && fs::read_dir(&dir)?.next().is_some() {
                    return Err(
                        format!("run output directory is not empty: {}", dir.display()).into(),
                    );
                }
                fs::create_dir_all(&dir)?;
                dir
            }
            None => reserve_default_run_dir(default_run_dir(dataset, label))?,
        };
        Ok(Self { dir })
    }

    pub(super) fn dir(&self) -> &Path {
        &self.dir
    }

    pub(super) fn path(&self, file_name: &str) -> PathBuf {
        self.dir.join(file_name)
    }

    pub(super) fn write_info(&self, info: &str) -> AppResult {
        fs::write(self.path("run_info.txt"), info)?;
        Ok(())
    }
}

fn reserve_default_run_dir(base: PathBuf) -> io::Result<PathBuf> {
    if let Some(parent) = base.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut dir = base.clone();
    let mut suffix = 1_u64;
    loop {
        match fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                suffix += 1;
                let mut name = base.as_os_str().to_owned();
                name.push(format!("_{suffix}"));
                dir = PathBuf::from(name);
            }
            Err(error) => return Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn simultaneous_default_runs_keep_independent_outputs() {
        const RUNS: usize = 4;
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("nvfp4-runs-{}-{nonce}", std::process::id()));
        let base = root.join("20261128_000000Z_fineweb_450s");
        assert_eq!(reserve_default_run_dir(base.clone()).unwrap(), base);
        fs::write(base.join("run_info.txt"), b"existing run").unwrap();

        let barrier = Barrier::new(RUNS);
        let mut results = std::thread::scope(|scope| {
            let jobs = (0..RUNS)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        reserve_default_run_dir(base.clone()).unwrap()
                    })
                })
                .collect::<Vec<_>>();
            jobs.into_iter()
                .map(|job| job.join().unwrap())
                .collect::<Vec<_>>()
        });
        results.sort();
        results.dedup();
        assert_eq!(results.len(), RUNS);
        assert!(results.iter().all(|run| run != &base && run.is_dir()));
        assert_eq!(
            fs::read(base.join("run_info.txt")).unwrap(),
            b"existing run"
        );
        fs::remove_dir_all(root).unwrap();
    }
}

pub(super) fn save_model_path(run_output: &RunOutput) -> Option<PathBuf> {
    let value = env_nonempty("TRAIN_SAVE_MODEL")?;
    if value == "1" || value.eq_ignore_ascii_case("true") {
        Some(run_output.path("model.ckpt"))
    } else {
        Some(PathBuf::from(value))
    }
}

pub(super) fn write_generated_text(run_output: &RunOutput, text: &str) -> AppResult<PathBuf> {
    let path = run_output.path("generated.txt");
    ensure_parent(&path)?;
    fs::write(&path, text)?;
    Ok(path)
}
