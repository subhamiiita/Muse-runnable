# -*- coding: utf-8 -*-
"""Step 3: map each fashion category to the item ids in it."""
import json

import config

with open(config.CATEGORIES, 'r') as f:
    categories = json.load(f)

with open(config.ITEM_PROFILE, 'r') as f:
    item_categories = json.load(f)

category_items = {category: [] for category in categories}
for item_id, item_inf in item_categories.items():
    if not item_inf.get('new_description'):
        continue  # uncaptioned items cannot be used as targets
    for category in item_inf.get('categories', []) or []:
        if category in category_items:
            category_items[category].append(item_id)

with open(config.CATEGORY2ITEMS, 'w') as f:
    json.dump(category_items, f, indent=4)

print(f"Saved {config.CATEGORY2ITEMS}")
