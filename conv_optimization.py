# -*- coding: utf-8 -*-
"""Steps 7-8: rewrite conversations for diversity, then score-filter them.

    python conv_optimization.py rewrite   # detail_convs/        -> rewrite_detail_convs/
    python conv_optimization.py score     # rewrite_detail_convs/ -> scored_convs/

Both steps skip files that are already done, so they can be re-run safely.
"""
import argparse
import glob
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

from pydantic import BaseModel
from tqdm import tqdm

import config


def conv_files(directory):
    return sorted(glob.glob(os.path.join(directory, 'conv_*.json')))


def write_json(path, data):
    with open(path + '.tmp', 'w') as file:
        json.dump(data, file, indent=4)
    os.replace(path + '.tmp', path)


def run_parallel(fn, paths, workers):
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, p): p for p in paths}
        for future in tqdm(as_completed(futures), total=len(futures)):
            try:
                future.result()
            except Exception as e:
                failed += 1
                print(f'{os.path.basename(futures[future])} failed: {e!r}'[:300])
    return failed


class Rewriter:
    def __init__(self, client):
        self.client = client

    def rewrite_file(self, in_path, out_path):
        with open(in_path, 'r') as file:
            data = json.load(file)
        conversations = data['Conversations']
        new_data = json.loads(json.dumps(data))
        for conv_id in range(len(conversations)):
            conversation = conversations[conv_id]
            if random.random() < 0.2:
                oral = "(4) You may use some colloquial expression. \n"
            else:
                oral = "\n"
            content_system_user = "You are a helpful rewrite assistant " \
                                  "Please rewrite the following conversation from a user to a recommendation assistant.\n" \
                                  "Rules are followed: \n" \
                                  "   (1) Maintain main content of the conversation " \
                                  "   (2) Use different sentence structures and diverse words. " \
                                  "   (3) try not to increase the length of the conversation . " \
                                  f"{oral}" \
                                  "Output only the rewritten conversation!. Do not output anything else!"
            content_system_rec = "Please rewrite the following conversation from a recommendation assistant to a user.\n" \
                                 "Rules are followed: \n" \
                                 "   (1) Maintain main content of the conversation. " \
                                 "   (2) Use different sentence structures and diverse words. " \
                                 "   (3) try not to increase the length of the conversation . " \
                                 f"{oral}" \
                                 "Output only the rewritten conversation!. Do not output anything else!"
            if "Assistant" in conversation:
                content_system_rewrite = content_system_rec
                content_user_rewrite = f"Conversation: {conversation['Assistant']}"
            else:
                content_system_rewrite = content_system_user
                content_user_rewrite = f"Conversation: {conversation['User']}"

            response_rewrite = self.client.chat.completions.create(
                model=config.REWRITE_MODEL,
                messages=[{"role": "system", "content": content_system_rewrite},
                          {"role": "user", "content": content_user_rewrite}],
                temperature=0.9,
            )
            rewritten_conversation = response_rewrite.choices[0].message.content

            content_system_check = "Given a original conversation and a rewritten conversation. " \
                                   "Please Check: " \
                                   "1. Whether the rewritten version keep the main content of the original conversation. " \
                                   "2. The rewritten conversation don't have anything else like 'Here is a written version'." \
                                   "If both conditions are met, answer 'Yes'. " \
                                   "If not, answer with 'No'. " \
                                   "Output only 'Yes' or 'No'. "
            content_user_check = f"Original conversation: {content_user_rewrite}. \n" \
                                 f"Rewritten conversation: {rewritten_conversation}"
            response_check = self.client.chat.completions.create(
                model=config.MODEL,
                messages=[{"role": "system", "content": content_system_check},
                          {"role": "user", "content": content_user_check}],
                temperature=0.1,
            )
            check_result = response_check.choices[0].message.content or ''
            if 'Yes' in check_result:
                key = "Assistant" if "Assistant" in conversation else "User"
                new_data['Conversations'][conv_id][key] = rewritten_conversation
        write_json(out_path, new_data)

    def rewrite(self, in_dir, out_dir, workers):
        os.makedirs(out_dir, exist_ok=True)
        todo = [p for p in conv_files(in_dir) if not os.path.exists(os.path.join(out_dir, os.path.basename(p)))]
        print(f'Rewriting {len(todo)} conversations from {in_dir} into {out_dir}')
        failed = run_parallel(lambda p: self.rewrite_file(p, os.path.join(out_dir, os.path.basename(p))),
                              todo, workers)
        print(f'Done, {failed} failed (re-run to retry).')


class Answer(BaseModel):
    aspect_id: int
    score: float


class MathResponse(BaseModel):
    score: list[Answer]


class Reviewer:
    """Scores each conversation on 3 aspects (0-2 each); keeps those totalling >= MIN_SCORE."""
    MIN_SCORE = 4

    def __init__(self, client):
        self.client = client

    @staticmethod
    def extract_dialogues(detail_conversation):
        dialogues = []
        for conversation in detail_conversation:
            if "Assistant" in conversation:
                dialogues.append(f"Assistant:{conversation['Assistant']}")
            if "User" in conversation:
                dialogues.append(f"User:{conversation['User']}")
        return dialogues

    def score_file(self, in_path, out_path, rejected_log):
        with open(in_path, 'r') as file:
            data = json.load(file)
        conversation = self.extract_dialogues(data['Conversations'])
        content_system = "You are a conversation score assistant. " \
                         "Given a conversation, please score the conversation from three aspects, scoring from 0 to 2 points (using 0.05 increments): " \
                         "Aspect 1. Content Quality" \
                         "2 score: Rich, detailed content with specific and helpful information" \
                         "1 score: Basic content with adequate but limited details" \
                         "0 score: Poor or irrelevant content lacking substance" \
                         "Aspect 2. Logical Fluency" \
                         "2 score: Perfect logical flow with coherent reasoning and smooth transitions" \
                         "1 score: Generally logical with minor inconsistencies" \
                         "0 score: Significant logical breaks or disjointed responses" \
                         "Aspect 3. User Consistency" \
                         "2 score: Responses fully aligned with user's stated preferences and needs" \
                         "1 score: Partially aligned with user's requirements" \
                         "0 score: Misaligned with or ignoring user's expressed preferences. " \
                         "Please output the score of the three aspects with no explanation."
        completion = self.client.beta.chat.completions.parse(
            model=config.MODEL,
            messages=[{"role": "system", "content": content_system},
                      {"role": "user", "content": f"Conversation: {conversation}"}],
            temperature=0.2,
            response_format=MathResponse,
        )
        parsed = completion.choices[0].message.parsed
        total = sum(a.score for a in parsed.score)
        if total >= self.MIN_SCORE:
            data['Quality_score'] = total
            write_json(out_path, data)
        else:
            with open(rejected_log, 'a') as log:
                log.write(f'{os.path.basename(in_path)}\t{total}\n')

    def fileter(self, in_dir, out_dir, workers):
        os.makedirs(out_dir, exist_ok=True)
        rejected_log = os.path.join(out_dir, '_rejected.tsv')
        rejected = set()
        if os.path.exists(rejected_log):
            with open(rejected_log) as log:
                rejected = {line.split('\t')[0] for line in log if line.strip()}
        todo = [p for p in conv_files(in_dir)
                if os.path.basename(p) not in rejected
                and not os.path.exists(os.path.join(out_dir, os.path.basename(p)))]
        print(f'Scoring {len(todo)} conversations from {in_dir}')
        failed = run_parallel(
            lambda p: self.score_file(p, os.path.join(out_dir, os.path.basename(p)), rejected_log), todo, workers)
        kept = len(conv_files(out_dir))
        print(f'{kept} conversations kept in {out_dir}; low scores listed in {rejected_log}; {failed} failed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['rewrite', 'score'])
    parser.add_argument('--workers', type=int, default=config.WORKERS)
    args = parser.parse_args()
    client = config.make_client()
    if args.step == 'rewrite':
        Rewriter(client).rewrite(config.DETAIL_CONVS_DIR, config.REWRITE_DIR, args.workers)
    else:
        Reviewer(client).fileter(config.REWRITE_DIR, config.SCORED_DIR, args.workers)
