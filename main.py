# -*- coding: utf-8 -*-
"""Step 6: simulate one user/recommender conversation per user profile.

    python main.py                    # all profiles
    python main.py --start 0 --end 50 # a small test batch first

Output: convs/conv_N.json (plain dialogue) and detail_convs/conv_N.json
(dialogue with actions, mentioned items, persona, scenario), where N is the
profile's index in user_profiles.json. Re-running skips finished conversations,
so an interrupted run can simply be restarted.
"""
import argparse
import json
import os
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

import config
from conv_manager import Cmanager
from create_local_item_database import load_item_db
from system_chat import Recsys
from user_chat import User


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=None)
    parser.add_argument('--workers', type=int, default=config.WORKERS)
    args = parser.parse_args()

    with open(config.PROFILES_PATH, 'r') as file:
        users = json.load(file)
    os.makedirs(config.CONVS_DIR, exist_ok=True)
    os.makedirs(config.DETAIL_CONVS_DIR, exist_ok=True)

    end = len(users) if args.end is None else min(args.end, len(users))
    todo = [i for i in range(args.start, end)
            if not os.path.exists(os.path.join(config.DETAIL_CONVS_DIR, f'conv_{i}.json'))]
    print(f'{end - args.start - len(todo)} already done, {len(todo)} to generate.')
    if not todo:
        return

    client = config.make_client()
    item_db = load_item_db()

    local = threading.local()

    def get_manager():
        # Conversation state lives on the manager, so each thread gets its own.
        if not hasattr(local, 'cmanager'):
            local.cmanager = Cmanager(user=User(client), recsys=Recsys(item_db, client), client=client)
        return local.cmanager

    def run(i):
        get_manager().conv_process(users[i], conv_num=i)

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run, i): i for i in todo}
        for future in tqdm(as_completed(futures), total=len(futures)):
            i = futures[future]
            try:
                future.result()
            except Exception:
                failed.append(i)
                print(f'[conv {i}] failed:\n{traceback.format_exc(limit=3)}')

    print(f'Done. {len(todo) - len(failed)} generated, {len(failed)} failed.')
    if failed:
        print('Re-run the same command to retry the failed ones:', failed[:50])


if __name__ == '__main__':
    main()
