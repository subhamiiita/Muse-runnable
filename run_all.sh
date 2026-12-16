#!/usr/bin/env bash
# Run the whole Muse pipeline end to end: products -> conversations -> train/test split.
#
#   export MUSE_API_KEY=sk-...
#   ./run_all.sh                                   # 4,000 products, 1,200 profiles (~1,000 conversations)
#   NUM_PROFILES=120 ./run_all.sh                  # pilot first; re-run later with a bigger number
#   nohup ./run_all.sh > run_all.log 2>&1 &        # keeps running after you log out
#
# Safe to re-run: every step skips finished work, so after an interruption or error
# just run the same command again. Finished conversations are never regenerated.
set -euo pipefail
cd "$(dirname "$0")"

NUM_PRODUCTS="${NUM_PRODUCTS:-4000}"
NUM_PROFILES="${NUM_PROFILES:-1200}"
TEST_FRACTION="${TEST_FRACTION:-0.1}"
PY="${PYTHON:-python}"
export PYTHONWARNINGS=ignore TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1  # show progress live through | tee

log() { echo; echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

if [ -z "${MUSE_API_KEY:-${OPENAI_API_KEY:-}}" ]; then
    echo "Set MUSE_API_KEY first:  export MUSE_API_KEY=sk-..." >&2
    exit 1
fi

# Steps whose output depends on the product catalogue are skipped once they exist.
# If you change the catalogue, delete those outputs (the message tells you which).
log "Step 0: products and images ($NUM_PRODUCTS)"
if [ -f item_profile.json ]; then
    echo "item_profile.json exists, skipping. To rebuild: rm -rf item_profile.json images_main new_descriptions.json updated_item_profile.json categories.json category2items.json item_db"
else
    "$PY" prepare_items.py --num "$NUM_PRODUCTS"
fi

log "Step 1: caption product images"
"$PY" item_recaption_for_retriever.py

log "Step 2: fashion categories"
if [ -f categories.json ]; then echo "categories.json exists, skipping."; else "$PY" extract_categories.py; fi

log "Step 3: category -> products map"
if [ -f category2items.json ]; then echo "category2items.json exists, skipping."; else "$PY" get_categories2item.py; fi

log "Step 4: retriever index"
if [ -d item_db ]; then echo "item_db/ exists, skipping."; else "$PY" create_local_item_database.py; fi

log "Step 5: user profiles ($NUM_PROFILES)"
"$PY" generate_user_profiles.py --num "$NUM_PROFILES"

# Steps 6-9 skip finished files; a second and third pass retry anything that failed.
for attempt in 1 2 3; do
    log "Step 6: conversations (pass $attempt)"
    "$PY" main.py --end "$NUM_PROFILES"
done

for attempt in 1 2; do
    log "Step 7: rewrite (pass $attempt)"
    "$PY" conv_optimization.py rewrite
done

for attempt in 1 2; do
    log "Step 8: quality score filter (pass $attempt)"
    "$PY" conv_optimization.py score
done

for attempt in 1 2; do
    log "Step 9: consistency review (pass $attempt)"
    "$PY" reviewer.py
done

log "Step 10: merge and split"
"$PY" make_splits.py --test "$TEST_FRACTION"

log "ALL DONE. Dataset in dataset/ (train.json, test.json, items.json)"
