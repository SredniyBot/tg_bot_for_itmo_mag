import os
from dataclasses import dataclass
from typing import List
from dotenv import load_dotenv

load_dotenv()


@dataclass
class BotConfig:
    """Конфигурация бота"""
    telegram_token: str = os.getenv("TELEGRAM_BOT_TOKEN")
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    model_name: str = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct")


@dataclass
class ParsingConfig:
    """Конфигурация парсинга"""
    urls: List[str] = None

    def __post_init__(self):
        self.urls = [
            "https://abit.itmo.ru/program/master/ai",
            "https://abit.itmo.ru/program/master/ai_product"
        ]


@dataclass
class VectorStoreConfig:
    """Конфигурация векторного хранилища"""
    persist_directory: str = "./data/chroma_db"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    collection_name: str = "master_programs"
    chunk_size: int = 1000
    chunk_overlap: int = 200


@dataclass
class AppConfig:
    """Основная конфигурация приложения"""
    bot: BotConfig = BotConfig()
    parsing: ParsingConfig = ParsingConfig()
    vector_store: VectorStoreConfig = VectorStoreConfig()


config = AppConfig()