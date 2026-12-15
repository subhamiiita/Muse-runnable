# -*- coding: utf-8 -*-
"""FAISS item index used as the recommender's retriever.

Run directly to build the index once:  python create_local_item_database.py
"""
import json
import logging
import os
import threading
import warnings
from typing import Dict, List

import tenacity
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

import config

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class ItemVector:
    def __init__(self, db_path: str, model_name: str, llm=None, data_path: str = None,
                 verbose: bool = True, force_create: bool = True, use_multi_query: bool = False) -> None:
        self.db_path = db_path
        self.verbose = verbose
        self.embeddings = self.load_embeddings(model_name)
        if verbose:
            print(f"Load Embedding Model: {model_name} successful!")

        if os.path.exists(db_path) and force_create is False:
            if verbose:
                print(f"Detected the DB: {db_path} exists, loading the local DB!")
            self.load_local_db()
        else:
            metadatas, text = self.load_data(data_path)
            self.create_db(metadatas=metadatas, text=text)

        self.retriever = self.db.as_retriever()
        # The embedding model and FAISS index are shared between worker threads.
        self._lock = threading.Lock()

    def load_data(self, data_path):
        with open(data_path, 'r', encoding='utf-8') as file:
            item_data = json.load(file)
        metadatas = []
        text = []
        for item_id, data in item_data.items():
            if not data.get('new_description'):
                continue  # only items with an image caption can be recommended
            if not os.path.exists(config.image_path(item_id)):
                continue  # the conversation steps send the item image to the LLM
            text.append(str(data.get('title')) + str(data.get('new_description')) + str(data.get('category'))
                        + str(data.get('features')) + str(data.get('description')))
            metadatas.append(
                {
                    "item_id": item_id,
                    "title": data.get('title'),
                    "categories": data.get('categories', []),
                    "description": data.get('description'),
                    "new_description": data.get('new_description'),
                    "price": data.get('price'),
                    "features": data.get('features'),
                }
            )
        if self.verbose:
            print(f"Load Data Success, Total Data Number: {len(text)}.")
        return metadatas, text

    def load_embeddings(self, model_name):
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": config.embed_device()},
            encode_kwargs={"batch_size": 32},
        )

    def create_db(self, metadatas: List[Dict], text: List[str]):
        self.db = FAISS.from_texts(
            texts=text,
            embedding=self.embeddings,
            metadatas=metadatas,
            ids=[str(i) for i in range(len(text))],
        )
        self.db.save_local(self.db_path)

    def load_local_db(self):
        self.db = FAISS.load_local(
            folder_path=self.db_path,
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,  # the index is built locally by this script
        )

    @tenacity.retry(reraise=True, stop=tenacity.stop_after_attempt(5),
                    wait=tenacity.wait_exponential(multiplier=1, min=10, max=120))
    def search_retriever(self, query: str, k: int = 4):
        with self._lock:
            retriever_result = self.db.similarity_search(query, k=k)
        if not retriever_result:
            return None
        return retriever_result


def load_item_db(force_create=False):
    return ItemVector(
        db_path=config.DB_PATH,
        model_name=config.EMBED_MODEL,
        data_path=config.ITEM_PROFILE,
        force_create=force_create,
    )


if __name__ == '__main__':
    myDB = load_item_db(force_create=True)
    result = myDB.search_retriever("red summer dress", k=5)
    for i in result:
        print(i.metadata['item_id'], i.metadata['title'])
