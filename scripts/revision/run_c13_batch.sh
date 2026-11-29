#!/usr/bin/env bash
# Run a list of c13 jobs (one per line in $1); stop the batch on a fatal LLM error (exit 2).
set -u
cd "$(dirname "$0")/../.."
. venv/bin/activate
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  echo "=== $(date '+%F %T') $line"
  python scripts/revision/c13_translate_spider_ml.py $line 2>&1 | grep -v "Batches\|warn(\|Warning:"
  rc=${PIPESTATUS[0]}
  echo "=== rc=$rc"
  if [[ $rc -eq 2 ]]; then echo "FATAL — batch stopped"; exit 2; fi
done < "$1"
echo "=== batch done $(date '+%F %T')"
