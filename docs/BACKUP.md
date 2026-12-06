# State backups

Last verified: 2026-12-06. Script: `scripts/backup_state.py`; units: `deploy/backup/`.

## What is backed up

| Host | Data (under `/home/jihua/quoridor-data`) | Why |
|---|---|---|
| Training | `jobs/jobs.sqlite`, `jobs/projects.sqlite`, `mlflow/mlflow.db` (SQLite online backup + `integrity_check`); `promotions.jsonl`, `catalog-jobs.json`, `models/verified.json` | Job records, project manifests, MLflow runs, promotion audit log, Job registrations |
| Training | `mlflow/artifacts` (incremental mirror, `--artifacts`) | write-once MLflow artifacts |
| Dev | `games/games.sqlite` | the only copy of played games |

Not copied: model checkpoints (`models/<sha>.pt`, immutable and hash-verified; the Dev evidence mirror holds a
second copy), experiment and Job run directories (also mirrored to Dev), games on Training (none: Dev owns them).

Daily at 03:30 (`quoridor-backup.timer`, user unit, both hosts): a snapshot in
`~/quoridor-backups/state/<host>/<UTC stamp>/` with `manifest.json` (source, size, SHA-256, integrity), the newest
14 kept, then the host directory is mirrored to the other host under `~/quoridor-backups/state-remote/<host>/`.
Training also mirrors the MLflow artifacts to Dev (`--remote-artifacts`; Dev `/home` is a separate 395 GB partition).

## Install or update (per host)

```sh
cp scripts/backup_state.py ~/quoridor-releases/main-current/backup_state.py    # from the deployed main commit
cp deploy/backup/<training|dev>.env ~/.config/quoridor-backup.env
cp deploy/backup/quoridor-backup.service deploy/backup/quoridor-backup.timer ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now quoridor-backup.timer
systemctl --user start quoridor-backup.service    # first run; check: journalctl --user -u quoridor-backup
```

## Restore

1. Pick a snapshot and check it: compare `sha256sum <file>` with `manifest.json`; integrity was `ok` when taken.
2. Stop the only writer of that file: Dev gameplay (`docker compose -p quoridor-entry ... stop gameplay`) for
   games, the Job controller (`systemctl --user stop quoridor-jobs`) for Jobs, projects, promotions and catalog,
   MLflow (`model-management` compose) for `mlflow.db`.
3. Keep the current file aside (never delete it: it may hold writes newer than the snapshot), copy the snapshot
   file into place, remove stale `-wal`/`-shm` files of that database, restore owner and mode, start the writer.
4. Run the release checks (`deploy/release/check.sh` from a release directory).
