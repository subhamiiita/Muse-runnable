# -*- coding: utf-8 -*-
"""Step 0: build item_profile.json and images_main/ from Amazon Reviews 2023.

The paper uses the "Clothing, Shoes and Jewelry" metadata of Amazon Reviews 2023
(Hou et al., 2024). The full file is ~18 GB, so this script streams it and stops
after scanning --scan usable products, then samples --num of them at random.

    python prepare_items.py --num 1500
    python prepare_items.py --num 1500 --source meta_Clothing_Shoes_and_Jewelry.jsonl  # local copy

Output: item_profile.json  {parent_asin: {title, description, features, categories, price, store, images}}
        images_main/<parent_asin>.jpg  (main product image)
"""
import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

import config

META_URL = ("https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/"
            "raw/meta_categories/meta_Clothing_Shoes_and_Jewelry.jsonl")


def main_image_url(images):
    """The MAIN image at 'large' size (~500px): enough detail, far fewer image tokens than hi_res."""
    if not images:
        return None
    main = next((im for im in images if im.get('variant') == 'MAIN'), images[0])
    return main.get('large') or main.get('hi_res')


def usable(record):
    categories = record.get('categories') or []
    return (record.get('title')
            and main_image_url(record.get('images'))
            and len(categories) >= 3)  # top-level only ("Clothing, Shoes & Jewelry") is useless


def stream_lines(source):
    if os.path.exists(source):
        with open(source, 'r', encoding='utf-8') as file:
            yield from file
    else:
        with requests.get(source, stream=True, timeout=60) as response:
            response.raise_for_status()
            for line in response.iter_lines():  # bytes, split on newlines
                if line:
                    yield line.decode('utf-8')


def download(url, path):
    if os.path.exists(path):
        return True
    response = requests.get(url, timeout=30)
    if response.status_code != 200 or not response.content:
        return False
    with open(path + '.tmp', 'wb') as file:
        file.write(response.content)
    os.replace(path + '.tmp', path)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num', type=int, default=1500, help='number of products to keep')
    parser.add_argument('--scan', type=int, default=None,
                        help='usable products to read before sampling (default: 20x --num, min 20000)')
    parser.add_argument('--source', default=META_URL, help='URL or local path of the metadata .jsonl')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    scan = args.scan or max(20000, 20 * args.num)

    if os.path.exists(config.RAW_ITEM_PROFILE):
        raise SystemExit(f'{config.RAW_ITEM_PROFILE} already exists; delete it to rebuild.')

    pool_items = {}
    with tqdm(total=scan, desc='scanning metadata') as bar:
        for line in stream_lines(args.source):
            record = json.loads(line)
            if usable(record) and record['parent_asin'] not in pool_items:
                pool_items[record['parent_asin']] = record
                bar.update(1)
                if len(pool_items) >= scan:
                    break

    random.seed(args.seed)
    chosen = random.sample(list(pool_items), min(args.num + args.num // 10, len(pool_items)))  # 10% spare

    os.makedirs(config.IMAGE_DIR, exist_ok=True)
    items = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download, main_image_url(pool_items[a]['images']), config.image_path(a)): a
                   for a in chosen}
        for future in tqdm(as_completed(futures), total=len(futures), desc='downloading images'):
            asin = futures[future]
            try:
                ok = future.result()
            except requests.RequestException:
                ok = False
            if ok:
                record = pool_items[asin]
                items[asin] = {
                    'title': record['title'],
                    'description': record.get('description') or [],
                    'features': record.get('features') or [],
                    'categories': record['categories'],
                    'price': record.get('price'),
                    'store': record.get('store'),  # brand, used to detect target leaks
                    'images': main_image_url(record['images']),
                }

    # Keep exactly --num products (the spares covered failed downloads), in a stable order.
    kept = [a for a in chosen if a in items][:args.num]
    for asin in set(items) - set(kept):
        os.remove(config.image_path(asin))
    with open(config.RAW_ITEM_PROFILE, 'w', encoding='utf-8') as file:
        json.dump({a: items[a] for a in kept}, file, ensure_ascii=False, indent=2)
    print(f'Saved {len(kept)} products to {config.RAW_ITEM_PROFILE} and their images to {config.IMAGE_DIR}/')


if __name__ == '__main__':
    main()
