# -*- coding: utf-8 -*-
"""Step 1: write a visual description ("new_description") for every item.

Input : item_profile.json  {item_id: {title, description, features, categories, price, ...}}
        images_main/<item_id>.jpg  (downloaded here if missing and the item has an image URL)
Output: new_descriptions.json (progress, resumable) and updated_item_profile.json

    python item_recaption_for_retriever.py
    python item_recaption_for_retriever.py --limit 50   # test run
"""
import argparse
import base64
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

import config

PROGRESS_PATH = 'new_descriptions.json'


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def generate_product_description(client, text, image_path):
    content_system = "You are a item feature extractor. " \
                     "Given the information: \n" \
                     "1. The Image of the item. " \
                     "2. The Text information of the item" \
                     "You need to follow the steps below: \n" \
                     "1. Identify the part of the product in the image. " \
                     "2. Focus on the product itself and ignore other objects in the image. " \
                     "3. Generate a detail description of the product including all basic features and visual features. \n" \
                     "Output the only the description of the item."
    content_user = [{"type": "text", "text": f"Text information:{text},"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpg;base64,{encode_image(image_path)}"}}]
    completion = client.chat.completions.create(
        model=config.MODEL,
        messages=[{"role": "system", "content": content_system},
                  {"role": "user", "content": content_user}],
        temperature=0.4,
    )
    return completion.choices[0].message.content


def image_url_of(item):
    """Best-effort lookup of an image URL in common Amazon-metadata layouts."""
    for key in ('image_url', 'imUrl', 'imageURLHighRes', 'imageURL', 'image', 'images'):
        value = item.get(key)
        if isinstance(value, str) and value.startswith('http'):
            return value
        if isinstance(value, list) and value:
            first = value[0]
            if isinstance(first, str) and first.startswith('http'):
                return first
            if isinstance(first, dict):
                for k in ('large', 'hi_res', 'thumb'):  # 'large' keeps image tokens down
                    if isinstance(first.get(k), str) and first[k].startswith('http'):
                        return first[k]
    return None


def ensure_image(item_id, item):
    path = config.image_path(item_id)
    if os.path.exists(path):
        return path
    url = image_url_of(item)
    if not url:
        return None
    response = requests.get(url, timeout=30)
    if response.status_code != 200:
        return None
    with open(path, 'wb') as file:
        file.write(response.content)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None, help='only caption the first N items')
    parser.add_argument('--workers', type=int, default=config.WORKERS)
    args = parser.parse_args()

    with open(config.RAW_ITEM_PROFILE, 'r', encoding='utf-8') as file:
        items = json.load(file)
    os.makedirs(config.IMAGE_DIR, exist_ok=True)

    new_descriptions = {}
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH, 'r', encoding='utf-8') as file:
            new_descriptions = json.load(file)

    item_ids = list(items.keys())[:args.limit] if args.limit else list(items.keys())
    todo = [i for i in item_ids if i not in new_descriptions]
    print(f'{len(item_ids) - len(todo)} items already captioned, {len(todo)} to go.')

    client = config.make_client()
    lock = threading.Lock()
    skipped_no_image = 0

    def save():
        tmp = PROGRESS_PATH + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as file:
            json.dump(new_descriptions, file, ensure_ascii=False)
        os.replace(tmp, PROGRESS_PATH)

    def work(item_id):
        item = items[item_id]
        image_path = ensure_image(item_id, item)
        if image_path is None:
            return item_id, None
        text_information = f"Title:{item.get('title')}; Description: {item.get('description')}; " \
                           f"Feature: {item.get('features')}; Categories: {item.get('categories')}"
        return item_id, generate_product_description(client, text_information, image_path)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, i) for i in todo]
        for n, future in enumerate(tqdm(as_completed(futures), total=len(futures)), 1):
            try:
                item_id, description = future.result()
            except Exception as e:
                print('caption failed:', repr(e)[:200])
                continue
            if description is None:
                skipped_no_image += 1
                continue
            with lock:
                new_descriptions[item_id] = description
            if n % 200 == 0:
                save()
    save()
    if skipped_no_image:
        print(f'{skipped_no_image} items skipped: no image file and no image URL.')

    for item_id, description in new_descriptions.items():
        if item_id in items:
            items[item_id]['new_description'] = description
    with open(config.ITEM_PROFILE, 'w', encoding='utf-8') as f_out:
        json.dump(items, f_out, ensure_ascii=False, indent=4)
    print(f'{len(new_descriptions)} captioned items written to {config.ITEM_PROFILE}')


if __name__ == '__main__':
    main()
