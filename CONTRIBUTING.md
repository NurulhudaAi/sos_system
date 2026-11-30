# Contributing

This project runs in production. These conventions keep the codebase, history, and reviews consistent for every contributor.

## 1. Language: English only

Everything committed to this repository is written in **English**:

- Code identifiers, comments, and docstrings
- Log messages, CLI output, error messages, and HTML/UI text in this repo
- `README.md`, `CHANGES.md`, reports, and label files under `eval/`
- Branch names, commit messages, pull request titles and descriptions, and code review comments

Runtime data may still be Thai (for example camera or location names stored in MongoDB, rendered on snapshots by `utils.py`). If a test or fixture needs a Thai string, write it as an escape sequence (`"\u0e17\u0e32\u0e07"`) so the source stays ASCII.

The rule is enforced in CI by `scripts/check_english_only.py`. Run it locally before pushing:
```bash
python3 scripts/check_english_only.py --commits origin/main..HEAD
```

## 2. Branches

- `main` is protected and always deployable. **Never commit directly to `main`**; every change goes through a pull request.
- Branch from the latest `main` and name branches `<type>/<short-kebab-description>`:

| Type | Use for | Example |
|---|---|---|
| `feat/` | New functionality | `feat/stair-fall-recovery` |
| `fix/` | Bug fixes | `fix/zone-config-validation` |
| `perf/` | Performance work | `perf/frame-skip-adaptive` |
| `refactor/` | Code restructuring without behaviour change | `refactor/split-pipeline-module` |
| `docs/` | Documentation only | `docs/deployment-guide` |
| `test/` | Tests only | `test/object-guardian-theft` |
| `chore/` | Tooling, CI, dependencies | `chore/english-only-codebase` |

Delete branches after they are merged.

## 3. Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<optional scope>): <imperative summary, lower case, no period>

<optional body: what changed and why, wrapped at ~72 chars>

<optional footer: Refs #123, BREAKING CHANGE: ...>
```

- **Types:** `feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `chore`, `ci`, `build`, `revert`
- **Scopes** (examples): `fall`, `hand-sos`, `pose-sos`, `object-guardian`, `pipeline`, `model-server`, `database`, `zones`, `security`, `docker`, `eval`
- Keep the summary under ~72 characters and use the imperative mood ("add", not "added").
- One logical change per commit. Do not mix refactors with behaviour changes.

Examples:
```
fix(zones): validate zone configs so bad data can't crash a camera
feat(fall): add stair-fall recovery window
perf(model-server): reuse CUDA stream across requests
```

## 4. Pull requests

- Title follows the commit format above.
- Fill in the pull request template: summary, how it was tested, risk / rollback.
- Keep pull requests focused; split unrelated changes.
- Required before merge: CI green, at least one review, no unresolved comments.
- Prefer **squash merge** so `main` keeps one Conventional Commit per pull request.

## 5. Code standards

- Python 3.10+. Follow PEP 8; keep functions small and side-effect free where practical.
- Use the `logging` module for runtime messages in production code paths; `print` is acceptable only in CLI/eval scripts.
- Never hard-code secrets, RTSP credentials, or personal paths. Read them from `.env` via `config/env_manager.py`.
- Detector thresholds belong in `config/thresholds.yaml`, not in code.
- Every bug fix or behaviour change ships with a unit test in `tests/` (no models, DB, or network required).

## 6. Before you push

```bash
python3 -m unittest discover -s tests -v
```
```bash
python3 scripts/check_english_only.py --commits origin/main..HEAD
```
