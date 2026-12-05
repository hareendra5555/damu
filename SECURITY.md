# Security and data handling

Damu processes medical images and reports. Treat any deployment that accepts uploads as a system that
handles PHI, and run it inside your institution's controls.

## Built-in protections
| Area | Control |
|---|---|
| Access | `X-API-Key` required (constant-time compare); fails closed when no keys are configured |
| Public demo mode | `DAMU_ALLOW_UPLOADS=false`: only synthetic patients can run, so no patient data can reach the server |
| Uploads | streamed to disk with per-file size limits; file-type checks; options whitelist; per-IP rate limit; bounded queue |
| Archives | zip-slip, absolute paths, symlinks, zip bombs and file-count bombs rejected, enforced on bytes actually written |
| DICOM | volume and slice-count limits; decode errors reported, never crash the API |
| Isolation | each job runs in its own process with a hard timeout; crashes cannot take down the API |
| Data minimisation | uploaded inputs deleted right after processing; results deleted after `DAMU_JOB_TTL_HOURS` |
| Model calls | only rendered PNG pixels go to Gemini (no DICOM headers); report text is redacted before Claude unless `DAMU_SEND_PDF=true`; per-job call budget |
| Wrong patient | refuses to run if the two CTs carry different PatientIDs |
| HTTP | security headers (CSP, nosniff, no-referrer), request ids, JSON logs that never contain report text or pixels |
| Container | non-root (uid 1000), read-only root filesystem in the compose file, all capabilities dropped |

## Before using real patient data
1. Use model endpoints covered by a BAA / zero-data-retention agreement, or run offline mode.
2. Put the service behind your TLS reverse proxy and SSO, on an internal network.
3. Route reports through your approved de-identification service; the built-in redactor is a safety net only.
4. Set `DAMU_JOB_TTL_HOURS` and backups according to your retention policy.
5. Complete clinical validation and your regulatory pathway. Outputs are UNAPPROVED drafts.

## Reporting
Report vulnerabilities privately to the repository owner rather than opening a public issue.
