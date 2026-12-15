# -*- coding: utf-8 -*-
"""Step 2: keep only category tags that are clothing, footwear or accessories."""
import json

from tqdm import tqdm

import config

with open(config.ITEM_PROFILE, 'r') as file:
    data = json.load(file)
cate_counts = {}
for item_id, metadata in data.items():
    for i in metadata.get('categories', []) or []:
        cate_counts[i] = cate_counts.get(i, 0) + 1
client = config.make_client()
cate_li = []
for cate, num in tqdm(cate_counts.items()):
    if num < 5:
        continue
    content_system = "You are an AI assistant specialized in identifying categories of clothing, footwear, and accessories. " \
                     "I will give you a label, and you need to determine if this label belongs to one of the following three categories: \n" \
                     "1. Types of clothing (e.g., jacket, down coat, T-shirt, etc. " \
                     "2. Types of footwear (e.g., high heels, sneakers, sandals, etc. " \
                     "3. Types of accessories/decorative items (e.g., necklace, handbag, hat, etc.) \n" \
                     "If the given label belongs to any of the above three categories, please answer 'Yes'. " \
                     "If it does not belong, please answer 'No'. " \
                     "Please only answer 'Yes' or 'No' without any additional explanation. " \
                     "For example: \n" \
                     "Input: jacket " \
                     "Output: Yes " \
                     "Input: high heels " \
                     "Output: Yes " \
                     "Input: necklace " \
                     "Output: Yes " \
                     "Input: clothing " \
                     "Output: No \n " \
                     "Output only 'Yes' or 'No'. "

    content_user = [{"type": "text", "text": f"Tag: {cate}"}]

    response = client.chat.completions.create(
        model=config.MODEL,
        messages=[
            {"role": "system", "content": content_system},
            {"role": "user", "content": content_user}
        ],
        temperature=0.2,
    )
    if 'Yes' in response.choices[0].message.content:
        cate_li.append(cate)
with open(config.CATEGORIES, 'w') as file:
    json.dump(cate_li, file)
print(f'{len(cate_li)} fashion categories saved to {config.CATEGORIES}')
