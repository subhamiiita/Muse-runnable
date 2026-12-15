# -*- coding: utf-8 -*-
"""Step 5: generate scenario-grounded user profiles (7,005 by default).

    python generate_user_profiles.py            # until MUSE_NUM_PROFILES profiles exist
    python generate_user_profiles.py --num 20   # small test run

Progress is saved to user_profiles.json every few profiles; re-running resumes.
"""
import argparse
import base64
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

from faker import Faker
from nltk.tokenize import NLTKWordTokenizer
from nltk.translate.bleu_score import sentence_bleu
from pydantic import BaseModel

import config

BLEU_THRESHOLD = 0.15  # a new scenario this similar to an existing one is dropped

fake = Faker()
ages = list(range(5, 71))
genders = ['male', 'female', 'unknown']
gender_weights = [45, 45, 10]

# Probability of each purchase reason group (keys of scenarios.json).
reason_weights = {
    'Worn-out': 0.02,
    'Work': 0.01,
    'Season': 0.01,
    'Trend': 0.03,
    'Sports': 0.2,
    'Gifts': 0.2,
    'Attend': 0.33,
    'Celebrate': 0.2
}

with open(config.CATEGORY2ITEMS, 'r') as file:
    cloth_types = json.load(file)
with open(config.ITEM_PROFILE, 'r') as file:
    item_profiles = json.load(file)
with open(config.REASONS, 'r') as file:
    reasons = json.load(file)


def usable(item_id):
    item = item_profiles.get(item_id)
    return bool(item and item.get('new_description') and os.path.exists(config.image_path(item_id)))


# Keep only items that have a caption and an image, and drop empty categories,
# so sampling can never loop forever.
cloth_types = {c: [i for i in ids if usable(i)] for c, ids in cloth_types.items()}
cloth_types = {c: ids for c, ids in cloth_types.items() if ids}
if not cloth_types:
    raise SystemExit('No usable items: check updated_item_profile.json and the image folder.')
category_weights = {category: len(items) for category, items in cloth_types.items()}


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def weighted_random_choice():
    keys = list(reasons.keys())
    selected_key = random.choices(keys, weights=[reason_weights.get(key, 0) for key in keys], k=1)[0]
    return random.choice(reasons[selected_key])


def generate_user_profile():
    selected_category = random.choices(list(category_weights.keys()),
                                       weights=list(category_weights.values()), k=1)[0]
    selected_item_id = random.choice(cloth_types[selected_category])
    selected_item = dict(item_profiles[selected_item_id])
    profession = fake.job()
    reason = weighted_random_choice()
    age = random.choice(ages)
    gender = random.choices(genders, weights=gender_weights, k=1)[0]
    if gender == 'male':
        name = fake.name_male()
    elif gender == 'female':
        name = fake.name_female()
    else:
        name = fake.name()
    if age <= 15:
        profession = 'no-profession'
    selected_item['item_id'] = selected_item_id
    selected_item['images'] = config.image_path(selected_item_id)
    return {'name': name, 'gender': gender, 'age': age,
            'profession': profession, 'reason': reason, 'cloth_type': selected_category,
            'target_item': selected_item}


class Scenario(BaseModel):
    scenario: str
    requirement: str


def make_candidate(client):
    """Sample a user + item, check they fit, and write a scenario. None if rejected."""
    user = generate_user_profile()
    content_system_pre = "Given a user's basic information, a scenario, and a product's text/image information. " \
                         "Please judge: " \
                         "1. Whether the product can match the user's basici information. " \
                         "2. Whether the product can match the Scenario. " \
                         "Output format: " \
                         "1. If both criteria are satisfied: output 'Yes'. " \
                         "2. If either criterion is not met: output 'No'. " \
                         "3. No other output is permitted."
    content_system_user_pre = [{"type": "text", "text": f"1. gender: {user['gender']}, age: {user['age']}, "
                                                        f"profession:{user['profession']} \n "
                                                        f"2. Purchase Scenario: {user['reason']}"
                                                        f"3. Target item for the purchase trip: <Image> {user['target_item']['new_description']}"}]
    base64_image_target = encode_image(user['target_item']['images'])
    content_system_user_pre.append({"type": "image_url", "image_url": {"url": f"data:image/jpg;base64,{base64_image_target}"}})
    response_pre = client.chat.completions.create(
        model=config.MODEL,
        messages=[
            {"role": "system", "content": content_system_pre},
            {"role": "user", "content": content_system_user_pre}
        ],
        temperature=0.2,
    )
    if 'Yes' not in (response_pre.choices[0].message.content or ''):
        return None

    user_profile = f"'Name: {user['name']}, Gender: {user['gender']}, Age: {user['age']},Profession: {user['profession']}"
    content_system = "You are scenarios generator for a consumer's purchase motivation. \n" \
                     "Your goal is to create a scenario that could naturally lead to a online purchase, \n" \
                     "without explicitly mentioning the actual item bought. " \
                     "Remember, the scenario happened before the user's online purchase!" \
                     "You will be given three information:" \
                     "1. User information. 2. Basic reason for the backstory. 3. Information of the target item." \
                     "Use the provided user information to craft a believable and engaging narrative. \n" \
                     "The descriptions should: " \
                     "1. An upcoming event (It can be a significant life event or a minor everyday occurrence.)" \
                     "2. Include relevant contextual details such as events, emotions. " \
                     "3. Reveal the user's requirements for the product, but only towards two features!, no more!" \
                     "4. Related to the revealed requirements. " \
                     "Warning: Do not mention or describe the actual purchased item. \n " \
                     "Please generate a backstory suits the case."
    content_user = f"1. User information: f{user_profile}\n " \
                   f"2. Basic reason for this purchase trip: '{user['reason']}' \n" \
                   f"3. Target item: Cloth_type: {user['cloth_type']}; Descriptions:{user['target_item']['new_description']}"
    completion = client.beta.chat.completions.parse(
        model=config.MODEL,
        messages=[
            {"role": "system", "content": content_system},
            {"role": "user", "content": content_user}
        ],
        response_format=Scenario,
        temperature=0.7
    )
    response = completion.choices[0].message.parsed
    if response is None:
        return None
    return {'profile': user_profile, 'scenario': response.scenario,
            'requirements': response.requirement, 'target_item': user['target_item']}


_tokenizer = NLTKWordTokenizer()  # word_tokenize's tokenizer, without the punkt download


def tokenize(text):
    return _tokenizer.tokenize(text.lower())


def too_similar(candidate_tokens, existing_tokens):
    # Same comparison as the original code: BLEU of each existing scenario
    # against the new one as reference.
    return any(sentence_bleu([candidate_tokens], tokens) > BLEU_THRESHOLD for tokens in existing_tokens)


def save(profiles):
    tmp = config.PROFILES_PATH + '.tmp'
    with open(tmp, 'w') as file:
        json.dump(profiles, file, indent=4)
    os.replace(tmp, config.PROFILES_PATH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num', type=int, default=config.NUM_PROFILES)
    parser.add_argument('--workers', type=int, default=config.WORKERS)
    args = parser.parse_args()

    user_scenarios = []
    if os.path.exists(config.PROFILES_PATH):
        with open(config.PROFILES_PATH, 'r') as file:
            user_scenarios = json.load(file)
        print(f'Resuming from {len(user_scenarios)} existing profiles.')
    existing_tokens = [tokenize(s['scenario']) for s in user_scenarios]

    client = config.make_client()
    attempts = rejected_fit = rejected_dup = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while len(user_scenarios) < args.num:
            batch = [pool.submit(make_candidate, client) for _ in range(args.workers * 2)]
            for future in batch:
                attempts += 1
                try:
                    sce = future.result()
                except Exception as e:
                    print('candidate failed:', repr(e)[:200])
                    continue
                if sce is None:
                    rejected_fit += 1
                    continue
                tokens = tokenize(sce['scenario'])
                if too_similar(tokens, existing_tokens):
                    rejected_dup += 1
                    continue
                if len(user_scenarios) < args.num:
                    user_scenarios.append(sce)
                    existing_tokens.append(tokens)
            save(user_scenarios)
            print(f'{len(user_scenarios)}/{args.num} profiles '
                  f'(attempts {attempts}, rejected: fit {rejected_fit}, duplicate {rejected_dup})')

    print(f'Saved {len(user_scenarios)} profiles to {config.PROFILES_PATH}')


if __name__ == '__main__':
    main()
