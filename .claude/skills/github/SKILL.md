---
name: github
description: 'Git commit and push workflow for this project. Use when committing changes, staging files, writing commit messages, or pushing to GitHub. Commit messages must describe features and behavior only — never include experimental metrics, sample counts, scores, or benchmark numbers.'
argument-hint: 'Describe what changed (e.g. "add Phase 3 translation script")'
---

# GitHub Commit Workflow

## Commit Message Rules

**Focus on WHAT the code does, not experimental results.**

### ✅ Write about
- What feature, script, or behavior was added / changed / fixed
- What inputs the script accepts, what outputs it produces
- What logic or algorithm was implemented
- Config fields, CLI flags, file paths

### ❌ Never include
- Sample counts (e.g. "2165 samples", "772 flagged")
- LaBSE scores, accuracy numbers, loss values
- Benchmark results, evaluation metrics
- Dataset statistics or distribution numbers

These belong in experiment logs and reports, not commit history.

---

## Format

```
<type>(<scope>): <short summary>

- <bullet describing behavior/feature, not numbers>
- <bullet describing behavior/feature, not numbers>
```

**Types:** `feat` · `fix` · `chore` · `docs` · `refactor` · `test`

**Scope examples:** `phase2-spider` · `phase3-gpt` · `utils` · `config` · `readme`

---

## Examples

**Good:**
```
feat(phase2-spider): implement Phase 2 QA pipeline and produce gold seed

- 01_parse_label_studio.py: extract question_vi_edit from Label Studio export
- 02_compute_embeddings.py: compute LaBSE scores for all (EN, VI) pairs
- 03_analyze_quality.py: distribution report per sql_class, flags low-score samples
- 04_filter.py: export L5_vi.json; --include-flagged to include all samples
- filter_level.py: derive L1–L4 subsets from translated L5
```

**Bad (never do this):**
```
feat(phase2-spider): add QA pipeline — 2165 samples, mean LaBSE=0.858, 772 flagged
```

---

## Procedure

1. Stage the relevant files: `git add <files>`
2. Write commit message following the format above
3. `git commit -m "..."`
4. `git push origin main`
