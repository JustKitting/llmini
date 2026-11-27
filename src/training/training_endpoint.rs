use std::{
    fs,
    path::{Path, PathBuf},
};

use burn::serde::{Deserialize, Serialize};

use crate::{AppResult, reference_validation};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(crate = "burn::serde")]
pub(super) struct TrainingEndpoint {
    pub requested_attempts: usize,
    pub completed_attempts: usize,
    pub applied_updates: u32,
    pub train_elapsed_s: f64,
    pub stop_reason: String,
}

#[derive(Serialize, Deserialize)]
#[serde(crate = "burn::serde")]
struct EndpointRecord {
    checkpoint_sha256: String,
    training: TrainingEndpoint,
}

fn record_path(checkpoint: &Path) -> PathBuf {
    let mut path = checkpoint.as_os_str().to_owned();
    path.push(".training.json");
    path.into()
}

pub(super) fn write(checkpoint: &Path, training: TrainingEndpoint) -> AppResult {
    let record = EndpointRecord {
        checkpoint_sha256: reference_validation::sha256(checkpoint)?,
        training,
    };
    fs::write(
        record_path(checkpoint),
        serde_json::to_string_pretty(&record)? + "\n",
    )?;
    Ok(())
}

pub(super) fn for_checkpoint(checkpoint: &Path, sha256: &str) -> Option<TrainingEndpoint> {
    let contents = fs::read(record_path(checkpoint)).ok()?;
    let record: EndpointRecord = serde_json::from_slice(&contents).ok()?;
    (record.checkpoint_sha256 == sha256).then_some(record.training)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_hash_binds_the_actual_training_endpoint() -> AppResult {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("nvfp4-endpoint-{}-{nonce}", std::process::id()));
        fs::create_dir(&dir)?;
        let checkpoint = dir.join("model.ckpt");
        fs::write(&checkpoint, b"first checkpoint")?;
        let first_sha = reference_validation::sha256(&checkpoint)?;
        assert!(for_checkpoint(&checkpoint, &first_sha).is_none());
        write(
            &checkpoint,
            TrainingEndpoint {
                requested_attempts: 20_000,
                completed_attempts: 12_345,
                applied_updates: 12_249,
                train_elapsed_s: 8_640.0,
                stop_reason: "wall_clock".into(),
            },
        )?;
        let partial = for_checkpoint(&checkpoint, &first_sha).unwrap();
        assert_eq!(partial.requested_attempts, 20_000);
        assert_eq!(partial.completed_attempts, 12_345);
        assert_eq!(partial.applied_updates, 12_249);
        assert_eq!(partial.train_elapsed_s, 8_640.0);
        assert_eq!(partial.stop_reason, "wall_clock");

        fs::write(&checkpoint, b"second checkpoint")?;
        let second_sha = reference_validation::sha256(&checkpoint)?;
        assert!(for_checkpoint(&checkpoint, &second_sha).is_none());
        write(
            &checkpoint,
            TrainingEndpoint {
                requested_attempts: 20_000,
                completed_attempts: 20_000,
                applied_updates: 19_885,
                train_elapsed_s: 13_200.0,
                stop_reason: "step_cap".into(),
            },
        )?;
        let complete = for_checkpoint(&checkpoint, &second_sha).unwrap();
        assert_eq!(complete.completed_attempts, complete.requested_attempts);
        assert_eq!(complete.applied_updates, 19_885);
        assert!(for_checkpoint(&checkpoint, &first_sha).is_none());
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
