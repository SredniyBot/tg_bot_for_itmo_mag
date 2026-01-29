import logging
import sys
import asyncio
import argparse
from pathlib import Path
from core.parsing.parser import ProgramParser
from core.vector_store.manager import VectorStoreManager
from telegram_bot.bot import MasterBot
from config import config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('bot.log')
    ]
)
logger = logging.getLogger(__name__)


def setup_directories():
    """Создание необходимых директорий"""
    directories = ["./data/parsed", "./data/chroma_db"]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"Создана директория: {directory}")


def parse_programs():
    """Парсинг программ и построение векторного хранилища"""
    logger.info("Начало парсинга программ...")

    try:
        parser = ProgramParser(use_headless=True)
        programs = []

        for url in config.parsing.urls:
            logger.info(f"Парсинг {url}")
            program = parser.parse_program(url)
            if program:
                programs.append(program)
                logger.info(f"Загружено: {program.name}")

        parser.close()

        if not programs:
            logger.error("Не удалось загрузить ни одну программу")
            return False

        # Сохранение в JSON
        ProgramParser.save_to_json(programs, "./data/parsed/programs.json")
        logger.info(f"Сохранено {len(programs)} программ в JSON")

        # Построение векторного хранилища
        logger.info("Построение векторного хранилища...")
        vector_store = VectorStoreManager(config.vector_store)
        vector_store.build_vector_store(programs)

        logger.info("Парсинг и построение хранилища завершены успешно")
        return True

    except Exception as e:
        logger.error(f"Ошибка при парсинге: {e}")
        return False


async def run_bot():
    """Запуск Telegram бота"""
    try:
        bot = MasterBot()
        logger.info("Бот инициализирован")
        await bot.run()
    except Exception as e:
        logger.error(f"Ошибка при запуске бота: {e}")
        raise


def main():
    """Основная функция"""
    parser = argparse.ArgumentParser(description='Master Program Bot')
    parser.add_argument('--setup', action='store_true', help='Выполнить парсинг и построение RAG')
    parser.add_argument('--bot', action='store_true', help='Запустить Telegram бота')

    args = parser.parse_args()

    if not (args.setup or args.bot):
        parser.print_help()
        return

    # Создание директорий
    setup_directories()

    # Парсинг и построение RAG
    if args.setup:
        success = parse_programs()
        if not success:
            logger.error("Не удалось выполнить setup. Проверьте логи.")
            return

    # Запуск бота
    if args.bot:
        # Проверка наличия токенов
        if not config.bot.telegram_token:
            logger.error("Не задан TELEGRAM_BOT_TOKEN в переменных окружения")
            return
        if not config.bot.openrouter_api_key:
            logger.error("Не задан OPENROUTER_API_KEY в переменных окружения")
            return

        asyncio.run(run_bot())


if __name__ == "__main__":
    main()