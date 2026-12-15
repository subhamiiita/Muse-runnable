# -*- coding: utf-8 -*-
"""Shared settings for the Muse data-generation pipeline.

Every value can be overridden with an environment variable, so nothing needs
to be edited in the scripts themselves. See README.md for the full pipeline.
"""
import os

from openai import OpenAI


def _env(name, default=None):
    value = os.environ.get(name)
    return value if value not in (None, "") else default


# ---- LLM endpoint (any OpenAI-compatible API) ------------------------------
API_BASE = _env("MUSE_API_BASE", _env("OPENAI_BASE_URL", "https://api.openai.com/v1"))
API_KEY = _env("MUSE_API_KEY", _env("OPENAI_API_KEY"))
MODEL = _env("MUSE_MODEL", "gpt-4o-mini")              # must accept images
REWRITE_MODEL = _env("MUSE_REWRITE_MODEL", MODEL)      # paper used claude-3-5-haiku
MAX_RETRIES = int(_env("MUSE_MAX_RETRIES", "6"))
WORKERS = int(_env("MUSE_WORKERS", "8"))               # parallel API workers

# ---- Item data --------------------------------------------------------------
RAW_ITEM_PROFILE = _env("MUSE_RAW_ITEM_PROFILE", "item_profile.json")
ITEM_PROFILE = _env("MUSE_ITEM_PROFILE", "updated_item_profile.json")
IMAGE_DIR = _env("MUSE_IMAGE_DIR", "images_main")
CATEGORIES = _env("MUSE_CATEGORIES", "categories.json")
CATEGORY2ITEMS = _env("MUSE_CATEGORY2ITEMS", "category2items.json")
REASONS = _env("MUSE_REASONS", "scenarios.json")

# ---- Retriever ----------------------------------------------------------------
EMBED_MODEL = _env("MUSE_EMBED_MODEL", "BAAI/bge-m3")  # HF id or local path
DB_PATH = _env("MUSE_DB_PATH", "item_db")
EMBED_DEVICE = _env("MUSE_EMBED_DEVICE")               # auto-detected if unset

# ---- Outputs ------------------------------------------------------------------
NUM_PROFILES = int(_env("MUSE_NUM_PROFILES", "7005"))
PROFILES_PATH = _env("MUSE_PROFILES", "user_profiles.json")
CONVS_DIR = _env("MUSE_CONVS_DIR", "convs")
DETAIL_CONVS_DIR = _env("MUSE_DETAIL_CONVS_DIR", "detail_convs")
REWRITE_DIR = _env("MUSE_REWRITE_DIR", "rewrite_detail_convs")
SCORED_DIR = _env("MUSE_SCORED_DIR", "scored_convs")
FINAL_DIR = _env("MUSE_FINAL_DIR", "final_convs")


def image_path(item_id):
    return os.path.join(IMAGE_DIR, f"{item_id}.jpg")


def make_client():
    if not API_KEY:
        raise SystemExit("Set MUSE_API_KEY (or OPENAI_API_KEY) before running.")
    return OpenAI(base_url=API_BASE, api_key=API_KEY, max_retries=MAX_RETRIES)


def embed_device():
    if EMBED_DEVICE:
        return EMBED_DEVICE
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"
