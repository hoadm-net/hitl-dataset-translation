#!/usr/bin/env bash
# ── run_phase5.sh ─────────────────────────────────────────────────────────────
# Phase 5 — Spider: full downstream validation pipeline
#
# Runs all 3 Phase 5 scripts in sequence:
#   5a  01_quality_check.py   — bt_sim + LLR on full dev corpus
#   5b  02_nl2sql_finetune.py — QLoRA NL2SQL fine-tune on VI hybrid corpus + EA eval
#   5c  03_nl2sql_compare.py  — TOST hybrid vs full-GPT comparison
#
# After all scripts succeed, auto-commits results and pushes to origin/main.
#
# Usage:
#   bash scripts/spider/run_phase5.sh
#   bash scripts/spider/run_phase5.sh --skip-train        (re-eval only, no finetune)
#   bash scripts/spider/run_phase5.sh --dry-run           (dry-run all scripts, no commit)
#   bash scripts/spider/run_phase5.sh --no-push           (run + commit, skip push)
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

# ── Parse args ────────────────────────────────────────────────────────────────
SKIP_TRAIN=""
DRY_RUN=""
NO_PUSH=""
for arg in "$@"; do
    case "$arg" in
        --skip-train) SKIP_TRAIN="--skip-train" ;;
        --dry-run)    DRY_RUN="--dry-run" ;;
        --no-push)    NO_PUSH="1" ;;
    esac
done

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LOG_DIR="$ROOT/logs"
PHASE5_SCRIPTS="$ROOT/scripts/spider/phase5_evaluate"

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/phase5_$(date +%Y%m%d_%H%M%S).log"

# ── Logging ───────────────────────────────────────────────────────────────────
exec > >(tee -a "$LOG_FILE") 2>&1
echo "════════════════════════════════════════════════"
echo "  Phase 5 — Spider Downstream Validation"
echo "  Started: $(date)"
echo "  Log: $LOG_FILE"
[[ -n "$DRY_RUN" ]]    && echo "  Mode: DRY-RUN"
[[ -n "$SKIP_TRAIN" ]] && echo "  NL2SQL fine-tune: SKIPPED (using existing adapter)"
echo "════════════════════════════════════════════════"
echo ""

cd "$ROOT"

# ── Step 5a: Translation quality check ───────────────────────────────────────
echo "─── Step 5a: Translation Quality Check ───"
python3 "$PHASE5_SCRIPTS/01_quality_check.py" $DRY_RUN
echo "✔  Step 5a complete"
echo ""

# ── Step 5b: NL2SQL fine-tune + EA eval ──────────────────────────────────────
echo "─── Step 5b: NL2SQL Fine-tune + EA Eval ───"
python3 "$PHASE5_SCRIPTS/02_nl2sql_finetune.py" $SKIP_TRAIN $DRY_RUN
echo "✔  Step 5b complete"
echo ""

# ── Step 5c: Hybrid vs Full-GPT TOST comparison ──────────────────────────────
echo "─── Step 5c: Hybrid vs Full-GPT TOST ───"
python3 "$PHASE5_SCRIPTS/03_nl2sql_compare.py" $DRY_RUN
echo "✔  Step 5c complete"
echo ""

# ── Done: skip commit in dry-run mode ─────────────────────────────────────────
if [[ -n "$DRY_RUN" ]]; then
    echo "════════════════════════════════════════════════"
    echo "  DRY-RUN complete — no files committed"
    echo "  Finished: $(date)"
    echo "════════════════════════════════════════════════"
    exit 0
fi

echo "════════════════════════════════════════════════"
echo "  All Phase 5 steps succeeded."
echo "  Finished: $(date)"
echo "════════════════════════════════════════════════"

# ── Commit results ────────────────────────────────────────────────────────────
echo ""
echo "─── Git: committing Phase 5 results ───"

git add \
    data/spider/phase5/ \
    models/qwen25_spider_nl2sql/ \
    logs/phase5_*.log 2>/dev/null || true

git add \
    scripts/spider/phase5_evaluate/ \
    scripts/spider/run_phase5.sh 2>/dev/null || true

git diff --cached --quiet && {
    echo "[git] Nothing to commit — Phase 5 already up-to-date."
    exit 0
}

git commit -m "feat(phase5-spider): run complete Phase 5 downstream validation

- 01_quality_check.py: bt_sim + LLR on full OSS dev corpus vs GPT R5 baseline
- 02_nl2sql_finetune.py: QLoRA NL2SQL fine-tune on full VI hybrid corpus, EA eval
- 03_nl2sql_compare.py: TOST equivalence test hybrid vs full-GPT downstream quality
- Results written to data/spider/phase5/"

if [[ -z "$NO_PUSH" ]]; then
    echo "─── Git: pushing to origin/main ───"
    git push origin main
    echo "✔  Pushed."
else
    echo "[git] --no-push set — skipping git push"
fi
