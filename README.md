# Muse
Code for 'Muse: A Multimodal Conversational Recommendation Dataset with Scenario-Grounded User Profiles'

> **Runnable fork.** Modified from [wzhwzhwzh0921/Muse](https://github.com/wzhwzhwzh0921/Muse)
> (Apache-2.0). Changes: bug fixes, shared config, parallel and resumable steps, and a data
> preparation script (`prepare_items.py`). See "Generating the dataset" below. All credit for the
> method and dataset design goes to the original authors.

Data Case:

![example](https://github.com/user-attachments/assets/3bd2f940-dc3f-4618-afd5-8c1f068c269b)

Data Synthesis Framework:

![MUSE](https://github.com/user-attachments/assets/d4bfbda3-8db7-4094-977b-ee0133705508)

## Generating the dataset

### Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export MUSE_API_KEY=sk-...                  # any OpenAI-compatible endpoint
# export MUSE_API_BASE=https://.../v1       # optional, defaults to OpenAI
# export MUSE_MODEL=gpt-4o-mini             # must accept images
# export MUSE_WORKERS=8                     # parallel API calls; lower it if you hit rate limits
```

Every setting (file paths, models, output folders, number of profiles) is in
[config.py](config.py) and can be overridden with the `MUSE_*` environment variable shown there.

### Input data

The products come from the "Clothing, Shoes and Jewelry" metadata of
[Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (Hou et al., 2024),
as in the paper. `prepare_items.py` streams that file (about 18 GB, never fully downloaded), samples
products, and writes `item_profile.json` and `images_main/<item_id>.jpg`:

```bash
python prepare_items.py --num 1500
```

`scenarios.json` (the purchase reasons) is already in the repo.

### Run everything with one command

```bash
export MUSE_API_KEY=sk-...
NUM_PROFILES=120 ./run_all.sh            # pilot (~100 conversations)
nohup ./run_all.sh > run_all.log 2>&1 &  # full run: 4,000 products, 1,200 profiles (~1,000 conversations)
```

`run_all.sh` runs the steps below in order, skips finished work and retries failed
conversations. If it stops, run the same command again.

### Pipeline

Run from the repo root, in order. Every step saves its progress and skips finished work,
so if a step is interrupted, run the same command again.

| Step | Command | Output |
|---|---|---|
| 0. Sample products + images | `python prepare_items.py --num 1500` | `item_profile.json`, `images_main/` |
| 1. Caption item images | `python item_recaption_for_retriever.py` | `updated_item_profile.json` |
| 2. Keep fashion categories | `python extract_categories.py` | `categories.json` |
| 3. Category to items map | `python get_categories2item.py` | `category2items.json` |
| 4. Build retriever index | `python create_local_item_database.py` | `item_db/` |
| 5. User profiles (7,005) | `python generate_user_profiles.py` | `user_profiles.json` |
| 6. Simulate conversations | `python main.py` | `convs/`, `detail_convs/` |
| 7. Rewrite for diversity | `python conv_optimization.py rewrite` | `rewrite_detail_convs/` |
| 8. Quality-score filter | `python conv_optimization.py score` | `scored_convs/` |
| 9. Consistency review | `python reviewer.py` | `final_convs/` (the dataset) |
| 10. Merge + train/test split | `python make_splits.py` | `dataset/` (`train.json`, `test.json`, `items.json`) |

**Brand leaks.** The simulated user sometimes names the target product's brand before the
system recommends it, which gives a model a shortcut. `make_splits.py` flags these
(`Brand_leak` in `all.json`) and by default keeps them out of `test.json`
(`--leaks clean-test`; also `drop` or `keep`). Catalogues made before brands were stored
need `python add_brands.py` once (no API calls).

Try a small run first, for example `python item_recaption_for_retriever.py --limit 200`,
`python generate_user_profiles.py --num 20` and `python main.py --end 20`. Then check the
output in `detail_convs/` before starting the full run.

Step 4 downloads `BAAI/bge-m3` (about 2 GB) and uses a GPU if one is available. Steps 7–9
filter conversations out, so the final count is below the number of profiles.
