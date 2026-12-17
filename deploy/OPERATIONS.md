# Local operation and recovery

This profile is one trusted operator, one application process and one job store. Application authentication, independent users, hosted egress enforcement and public TLS deployment remain separate work.

## Container

Run `docker compose up --build` from the project root. Compose accepts an optional `.env` (Compose 2.24+ supports the optional env-file form), publishes `127.0.0.1:5000`, and creates the `cv-engine-jobs` named volume. An existing host `./jobs` directory is not automatically mounted or modified. Use `docker compose config` before starting it.

The image includes the locked runtime profiles, LibreOffice, Poppler, Arabic fonts and Tesseract. It runs as UID/GID 10001, with writable job storage and `/tmp`. The default key/model fields are empty and can be supplied in the dashboard. Health/readiness check the application/store, not provider account access.

The Compose profile sets 1 GiB memory, two CPUs, 256 process/thread IDs, a 256 MiB temporary filesystem, no additional capabilities and a read-only root filesystem. Its 420-second stop grace period lets the default admitted jobs drain within their configured budgets. Increase that period if you deliberately increase job deadlines/capacity.

`deploy/nginx.conf` is an optional **localhost-only** proxy on port 8080. Its 25 MiB upload limit matches the default application body budget. It preserves Host and does not add WebSocket or public routing. The systemd example expects the package in `/opt/cv-engine/.venv`, a `cvengine` user, and state in `/var/lib/cv-engine`; adapt those paths explicitly before installing it.

## Storage and backup

Set `CV_ENGINE_RETENTION_DAYS=0` to preserve jobs until deletion, or 1–365 for expiry. Cleanup skips active work and readers. A failed filesystem deletion can leave an owned `.deleting_*` directory; cleanup retries it. Restrict host access to the store and use encrypted volumes/backups when your data policy requires them.

Stop the application before copying a backup. Include the complete job directories: uploads, answers, source records, review history, job state, manifests and immutable revisions. Do not copy only the top-level compatibility CV files. Use a private backup location and retain its original permissions.

Restore into a clean directory/volume, set `CV_ENGINE_JOBS_DIR` to that location, and start one process. Waiting and completed jobs restore; interrupted states become failed and require an explicit new run. Retention applies to restored timestamps too. Validate a synthetic restored job's draft, audit, hashes and downloads before restoring operational data.

The `.storage.lock` file is persistent. The OS lock establishes ownership; deleting the file while another process can access the store can split ownership across inodes. An active second process is rejected. Stop it cleanly before reacquiring the store.

## Failure recovery

- Queue full or concurrent mutation: wait for the active operation, then retry. Questionnaire answers and rejected editor text remain available in the current tab.
- Interrupted work: resubmit explicitly. Provider calls are not replayed during restoration.
- Blocked facts/structure: use the audit and editable draft, record an attributed correction, and reverify. The last immutable valid revision remains available when explicitly requested.
- Roadmap/PDF failure: keep the verified DOCX; retry the roadmap or install/select a functioning converter. PDF pages are measured when available.
- Corrupt authority or file hash: latest downloads fail closed. Preserve the store for inspection and restore a complete known backup instead of promoting arbitrary older files.
- Disk full/permission failure: free space or correct store access, retain the audit/draft, and retry. Operational errors are sanitized; private documents should not be added to general logs.

## Code rollback

The current local continuation has a source snapshot under `.qa/acceptance-20261108/source-snapshot/`, with a manifest of file hashes. It includes the current code, tests, dependency locks and documentation, and excludes operator credentials and runtime job data. `.qa/continuation-baseline/` is an older historical snapshot that omits later repairs. Stop the app and back up the complete job store before restoring source; the source snapshot does not back up candidate materials.

Restore the matching dependency/configuration files together with code. Use a compatible backup or fresh job store when downgrading: older code does not understand every new lifecycle/status field. Keep private uploads and immutable revisions intact. The owner authorized the local release commit on 8 November 2026; deployment and push remain separate actions.
