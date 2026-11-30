## Summary
<!-- What does this change do and why? (English only) -->

## Changes
-

## How was this tested?
- [ ] `python3 -m unittest discover -s tests -v`
- [ ] `python3 scripts/check_english_only.py --commits origin/main..HEAD`
- [ ] Detection change? Ran the regression suite (`eval/README.md`) and pasted its summary table below; no regression vs `eval/baselines/eval_videos.json`
- [ ] Manual / eval run (describe):

## Risk and rollback
<!-- What could break in production? How do we roll back? -->

## Checklist
- [ ] Branch name follows `<type>/<short-description>`
- [ ] Commit messages follow Conventional Commits, in English
- [ ] No secrets, credentials, or personal paths committed
- [ ] Thresholds changed only in `config/thresholds.yaml`
