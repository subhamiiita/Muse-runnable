# -*- coding: utf-8 -*-
"""Step 10: merge final_convs/ into one dataset and split it into train/test.

    python make_splits.py                      # 90% train / 10% test
    python make_splits.py --test 0.2 --val 0.1 # 70 / 10 / 20

Output (in dataset/):
    all.json     every conversation, each with a "conv_id"
    train.json   test.json   (and val.json if --val > 0)
    items.json   details of every product mentioned: title, description, features,
                 categories, price, new_description (the caption) and image path

Conversations that share a target product always go to the same split, so a
test conversation never asks for a product that was the answer in training.
"""
import argparse
import glob
import json
import os
import random
import re
from collections import defaultdict

import config


def conv_id_of(path):
    return int(re.search(r'conv_(\d+)\.json$', path).group(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=config.FINAL_DIR)
    parser.add_argument('--output', default='dataset')
    parser.add_argument('--test', type=float, default=0.1, help='fraction for the test split')
    parser.add_argument('--val', type=float, default=0.0, help='fraction for an optional validation split')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if not 0 < args.test < 1 or not 0 <= args.val < 1 or args.test + args.val >= 1:
        raise SystemExit('--test and --val must be fractions that add up to less than 1.')

    paths = sorted(glob.glob(os.path.join(args.input, 'conv_*.json')), key=conv_id_of)
    if not paths:
        raise SystemExit(f'No conv_*.json files in {args.input}/; run the pipeline first.')
    conversations = []
    for path in paths:
        with open(path, 'r') as file:
            data = json.load(file)
        conversations.append({'conv_id': conv_id_of(path), **data})

    # Split by target product (grouped), not by single conversation.
    groups = defaultdict(list)
    for conv in conversations:
        groups[conv['Target_item']].append(conv)
    targets = sorted(groups)
    random.Random(args.seed).shuffle(targets)

    n_total = len(conversations)
    splits = {'test': [], 'val': [], 'train': []}
    quota = {'test': round(n_total * args.test), 'val': round(n_total * args.val)}
    for target in targets:
        if len(splits['test']) < quota['test']:
            name = 'test'
        elif len(splits['val']) < quota['val']:
            name = 'val'
        else:
            name = 'train'
        splits[name].extend(groups[target])
    for name in splits:
        splits[name].sort(key=lambda c: c['conv_id'])

    with open(config.ITEM_PROFILE, 'r', encoding='utf-8') as file:
        item_profiles = json.load(file)
    mentioned = set()
    for conv in conversations:
        mentioned.add(conv['Target_item'])
        mentioned.update(conv.get('Mentioned_items', []))
    keep = ('title', 'description', 'features', 'categories', 'price', 'new_description')
    items = {}
    for item_id in sorted(mentioned):
        profile = item_profiles.get(item_id, {})
        items[item_id] = {k: profile.get(k) for k in keep}
        items[item_id]['image'] = config.image_path(item_id)

    os.makedirs(args.output, exist_ok=True)

    def write(name, data):
        with open(os.path.join(args.output, f'{name}.json'), 'w', encoding='utf-8') as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

    write('all', conversations)
    write('train', splits['train'])
    write('test', splits['test'])
    if args.val > 0:
        write('val', splits['val'])
    write('items', items)

    utterances = sum(len(c['Conversations']) for c in conversations)
    print(f'{n_total} conversations, {utterances} utterances, {len(items)} products -> {args.output}/')
    for name in ('train', 'val', 'test'):
        if name == 'val' and args.val == 0:
            continue
        print(f'  {name}: {len(splits[name])} conversations')


if __name__ == '__main__':
    main()
