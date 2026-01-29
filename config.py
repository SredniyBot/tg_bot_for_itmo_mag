import os
from dataclasses import dataclass, field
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
    urls: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.urls:
            self.urls = [
                "https://abit.itmo.ru/program/master/ai",
                "https://abit.itmo.ru/program/master/ai_product"
            ]


@dataclass
class VectorStoreConfig:
    """Конфигурация векторного хранилища"""
    persist_directory: str = "./data/chroma_db"
    # Используем современную локальную модель эмбеддингов
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    collection_name: str = "master_programs"
    chunk_size: int = 800
    chunk_overlap: int = 100


@dataclass
class AppConfig:
    """Основная конфигурация приложения"""
    bot: BotConfig = field(default_factory=BotConfig)
    parsing: ParsingConfig = field(default_factory=ParsingConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)


config = AppConfig()