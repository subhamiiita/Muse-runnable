# -*- coding: utf-8 -*-
"""Add each product's brand ("store") to an existing catalogue, without any API calls.

Only needed for catalogues made before prepare_items.py kept the brand. It re-reads
the Amazon metadata stream until every product is found (about a minute), then adds
"store" to item_profile.json and updated_item_profile.json.

    python add_brands.py
"""
import argparse
import json
import os

from tqdm import tqdm

import config
from prepare_items import META_URL, stream_lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default=META_URL, help='URL or local path of the metadata .jsonl')
    args = parser.parse_args()

    paths = [p for p in (config.RAW_ITEM_PROFILE, config.ITEM_PROFILE) if os.path.exists(p)]
    if not paths:
        raise SystemExit(f'Neither {config.RAW_ITEM_PROFILE} nor {config.ITEM_PROFILE} exists.')
    catalogues = {}
    for path in paths:
        with open(path, 'r', encoding='utf-8') as file:
            catalogues[path] = json.load(file)

    wanted = set()
    for items in catalogues.values():
        wanted.update(items)
    stores = {}
    with tqdm(total=len(wanted), desc='finding brands') as bar:
        for line in stream_lines(args.source):
            # Cheap pre-check before parsing: parent_asin is always present in the line.
            start = line.rfind('"parent_asin": "')
            asin = line[start + 16:line.find('"', start + 16)] if start >= 0 else None
            if asin in wanted and asin not in stores:
                stores[asin] = json.loads(line).get('store')
                bar.update(1)
                if len(stores) == len(wanted):
                    break

    for path, items in catalogues.items():
        for item_id, item in items.items():
            item['store'] = stores.get(item_id)
        with open(path + '.tmp', 'w', encoding='utf-8') as file:
            json.dump(items, file, ensure_ascii=False, indent=2 if path == config.RAW_ITEM_PROFILE else 4)
        os.replace(path + '.tmp', path)

    named = sum(1 for s in stores.values() if s)
    print(f'Brands found for {named}/{len(wanted)} products; written to {", ".join(paths)}')
    if len(stores) < len(wanted):
        print(f'{len(wanted) - len(stores)} products were not found in the metadata (left without a brand).')


if __name__ == '__main__':
    main()
