# -*- coding: utf-8 -*-
"""Step 9: keep only conversations whose recommendations fit the context.

    python reviewer.py    # scored_convs/ -> final_convs/  (the finished dataset)
"""
import argparse
import json
import os

import config
from conv_optimization import conv_files, run_parallel, write_json


def build_context(conversations):
    context = ""
    for conversation in conversations:
        if "Assistant" in conversation:
            context += f"Assistant: {conversation['Assistant']}\n"
        else:
            context += f"User: {conversation['User']}\n"
    return context


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=config.WORKERS)
    args = parser.parse_args()

    client = config.make_client()
    in_dir, out_dir = config.SCORED_DIR, config.FINAL_DIR
    os.makedirs(out_dir, exist_ok=True)
    rejected_log = os.path.join(out_dir, '_rejected.txt')
    rejected = set()
    if os.path.exists(rejected_log):
        with open(rejected_log) as log:
            rejected = {line.strip() for line in log if line.strip()}

    def review(in_path):
        name = os.path.basename(in_path)
        with open(in_path, 'r') as file:
            data = json.load(file)
        content_system_check = "You are a conversation screener. " \
                               "Given a conversation between a user and a recommendation assistant. " \
                               "In the recommendation, the recommendation assistant has recommended some items to the user. " \
                               "Please check these recommendations to see if the recommended products are consistent with the context." \
                               "Output only 'Yes' or 'No'."
        response = client.chat.completions.create(
            model=config.MODEL,
            messages=[{"role": "system", "content": content_system_check},
                      {"role": "user", "content": build_context(data['Conversations'])}],
            temperature=0.2,
        )
        if 'Yes' in (response.choices[0].message.content or ''):
            write_json(os.path.join(out_dir, name), data)
        else:
            with open(rejected_log, 'a') as log:
                log.write(name + '\n')

    todo = [p for p in conv_files(in_dir)
            if os.path.basename(p) not in rejected
            and not os.path.exists(os.path.join(out_dir, os.path.basename(p)))]
    print(f'Reviewing {len(todo)} conversations from {in_dir}')
    failed = run_parallel(review, todo, args.workers)
    print(f'{len(conv_files(out_dir))} conversations in the final dataset ({out_dir}); {failed} failed.')


if __name__ == '__main__':
    main()
