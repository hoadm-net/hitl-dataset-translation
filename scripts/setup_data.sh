#!/usr/bin/env bash
# setup_data.sh — Download, extract, and place raw databases for Spider and BIRD.
#
# Usage:
#   bash scripts/setup_data.sh            # download everything
#   bash scripts/setup_data.sh spider     # Spider only
#   bash scripts/setup_data.sh bird_dev   # BIRD dev only
#   bash scripts/setup_data.sh bird_train # BIRD train only
#
# Run from the repo root:
#   cd /workspace/hitl-dataset-translation
#   bash scripts/setup_data.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

log()  { echo "[setup_data] $*"; }
die()  { echo "[setup_data] ERROR: $*" >&2; exit 1; }

# ── helpers ────────────────────────────────────────────────────────────────────

download() {
    local url="$1" dest="$2"
    if [[ -f "$dest" ]]; then
        log "Already downloaded: $(basename "$dest") — skipping."
        return
    fi
    log "Downloading $(basename "$dest") ..."
    wget -q --show-progress "$url" -O "$dest"
}

count_sqlite() { find "$1" -name "*.sqlite" 2>/dev/null | wc -l; }

# ── Spider ─────────────────────────────────────────────────────────────────────

setup_spider() {
    local out_dir="$ROOT/data/spider/database"
    local existing=0
    [[ -d "$out_dir" ]] && existing=$(count_sqlite "$out_dir")
    if [[ "$existing" -ge 160 ]]; then
        log "Spider: $existing databases already present — skipping."
        return
    fi

    # Google Drive serves an HTML confirmation page to wget for large files → use gdown.
    if [[ ! -f "$TMP/spider.zip" ]]; then
        command -v gdown >/dev/null 2>&1 || pip install -q gdown
        log "Downloading spider.zip (gdown) ..."
        gdown -q 1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J -O "$TMP/spider.zip"
    fi

    log "Extracting Spider ..."
    unzip -q "$TMP/spider.zip" -d "$TMP/spider_extracted"

    local db_src
    db_src="$(find "$TMP/spider_extracted" -type d -name "database" | head -1)"
    [[ -n "$db_src" ]] || die "Could not find 'database/' folder in Spider zip."

    mkdir -p "$out_dir"
    cp -r "$db_src"/. "$out_dir/"

    local n
    n=$(count_sqlite "$out_dir")
    log "Spider: $n sqlite files → $out_dir"
}

# ── BIRD dev ───────────────────────────────────────────────────────────────────

setup_bird_dev() {
    local out_dir="$ROOT/data/bird/dev/dev_databases"
    local existing=0
    [[ -d "$out_dir" ]] && existing=$(count_sqlite "$out_dir")
    if [[ "$existing" -ge 11 ]]; then
        log "BIRD dev: $existing databases already present — skipping."
        return
    fi

    download \
        "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip" \
        "$TMP/bird_dev.zip"

    log "Extracting BIRD dev (outer) ..."
    unzip -q "$TMP/bird_dev.zip" -d "$TMP/bird_dev"

    # The zip contains a nested dev_databases.zip
    local inner
    inner="$(find "$TMP/bird_dev" -name "dev_databases.zip" | head -1)"
    [[ -n "$inner" ]] || die "Could not find dev_databases.zip inside bird dev zip."

    log "Extracting BIRD dev databases (inner) ..."
    unzip -q "$inner" -d "$(dirname "$inner")"

    local db_src
    db_src="$(find "$TMP/bird_dev" -type d -name "dev_databases" | head -1)"
    [[ -n "$db_src" ]] || die "Could not find dev_databases/ folder."

    mkdir -p "$out_dir"
    cp -r "$db_src"/. "$out_dir/"

    local n
    n=$(count_sqlite "$out_dir")
    log "BIRD dev: $n sqlite files → $out_dir"
}

# ── BIRD train ─────────────────────────────────────────────────────────────────

setup_bird_train() {
    local out_dir="$ROOT/data/bird/train/train_databases"
    local existing=0
    [[ -d "$out_dir" ]] && existing=$(count_sqlite "$out_dir")
    if [[ "$existing" -ge 60 ]]; then
        log "BIRD train: $existing databases already present — skipping."
        return
    fi

    download \
        "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip" \
        "$TMP/bird_train.zip"

    log "Extracting BIRD train (outer) ..."
    unzip -q "$TMP/bird_train.zip" -d "$TMP/bird_train"

    # The zip may contain a nested train_databases.zip
    local inner
    inner="$(find "$TMP/bird_train" -name "train_databases.zip" | head -1)"

    if [[ -n "$inner" ]]; then
        log "Extracting BIRD train databases (inner) ..."
        unzip -q "$inner" -d "$(dirname "$inner")"
    fi

    local db_src
    db_src="$(find "$TMP/bird_train" -type d -name "train_databases" | head -1)"
    [[ -n "$db_src" ]] || die "Could not find train_databases/ folder."

    mkdir -p "$out_dir"
    cp -r "$db_src"/. "$out_dir/"

    local n
    n=$(count_sqlite "$out_dir")
    log "BIRD train: $n sqlite files → $out_dir"
}

# ── main ───────────────────────────────────────────────────────────────────────

TARGET="${1:-all}"

case "$TARGET" in
    spider)     setup_spider ;;
    bird_dev)   setup_bird_dev ;;
    bird_train) setup_bird_train ;;
    all)
        setup_spider
        setup_bird_dev
        setup_bird_train
        ;;
    *)
        echo "Usage: bash scripts/setup_data.sh [spider|bird_dev|bird_train|all]"
        exit 1
        ;;
esac

log "Done."
