import logging
from typing import Dict, Any, List
from aiogram import Bot, Dispatcher, types, F
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import ReplyKeyboardMarkup, KeyboardButton, InlineKeyboardMarkup, InlineKeyboardButton
from aiogram.enums import ParseMode
import asyncio
from config import config
from core.parsing.parser import ProgramParser
from core.vector_store.manager import VectorStoreManager
from core.llm.client import OpenRouterClient
from agents.supervisor import SupervisorAgent
from agents.qa_agent import QAAgent
from agents.recommendation_agent import RecommendationAgent
from workflow import DialogWorkflow

logger = logging.getLogger(__name__)


class UserStates(StatesGroup):
    """Состояния пользователя"""
    waiting_for_input = State()
    collecting_profile = State()
    profile_background = State()
    profile_interests = State()
    profile_goals = State()


class MasterBot:
    """Telegram бот для помощи абитуриентам"""

    def __init__(self):
        # Исправленная инициализация бота для aiogram 3.7+
        self.bot = Bot(token=config.bot.telegram_token)
        self.storage = MemoryStorage()
        self.dp = Dispatcher(bot=self.bot, storage=self.storage)

        # Инициализация компонентов
        self.llm_client = OpenRouterClient(config.bot)
        self.vector_store = VectorStoreManager(config.vector_store)

        # Загрузка векторного хранилища
        if not self.vector_store.load_vector_store():
            logger.warning("Векторное хранилище не найдено. Используем пустое хранилище.")

        # Инициализация агентов
        self.supervisor = SupervisorAgent(self.llm_client)
        self.qa_agent = QAAgent(self.llm_client, self.vector_store)
        self.recommendation_agent = RecommendationAgent(self.llm_client, self.vector_store)

        # Инициализация диалогового графа
        self.workflow = DialogWorkflow(
            supervisor=self.supervisor,
            qa_agent=self.qa_agent,
            recommendation_agent=self.recommendation_agent
        )

        # Хранилище профилей пользователей
        self.user_profiles: Dict[int, Dict[str, Any]] = {}

        # Регистрация обработчиков
        self._register_handlers()

    def _register_handlers(self):
        """Регистрация обработчиков команд"""
        self.dp.message.register(self._start_handler, Command("start"))
        self.dp.message.register(self._help_handler, Command("help"))
        self.dp.message.register(self._profile_handler, Command("profile"))
        self.dp.message.register(self._programs_handler, Command("programs"))
        self.dp.message.register(self._parse_handler, Command("parse"))
        self.dp.message.register(self._message_handler)

    async def _start_handler(self, message: types.Message):
        """Обработчик команды /start"""
        welcome_text = (
            "👋 <b>Привет! Я бот-помощник для абитуриентов магистратуры ИТМО.</b>\n\n"
            "Я могу:\n"
            "• Ответить на вопросы о программах <b>AI и AI Product</b>\n"
            "• Порекомендовать выборные курсы на основе вашего бэкграунда\n"
            "• Помочь сравнить программы\n\n"
            "Используйте команды:\n"
            "/profile - указать информацию о себе\n"
            "/programs - выбрать программу для обсуждения\n"
            "/help - справка\n\n"
            "<i>Просто напишите ваш вопрос!</i>"
        )

        keyboard = ReplyKeyboardMarkup(
            keyboard=[
                [KeyboardButton(text="❓ Задать вопрос о программе")],
                [KeyboardButton(text="🎯 Получить рекомендации курсов")],
                [KeyboardButton(text="👤 Заполнить профиль")]
            ],
            resize_keyboard=True
        )

        await message.answer(welcome_text, reply_markup=keyboard, parse_mode=ParseMode.HTML)

    async def _help_handler(self, message: types.Message):
        """Обработчик команды /help"""
        help_text = (
            "📚 <b>Доступные команды:</b>\n\n"
            "/start - начать работу с ботом\n"
            "/profile - заполнить профиль для персонализированных рекомендаций\n"
            "/programs - выбрать программу для обсуждения\n"
            "/parse - обновить данные парсинга (только для админов)\n\n"
            "<b>Примеры вопросов:</b>\n"
            "• Какие обязательные курсы в программе AI?\n"
            "• Расскажи про курсы по машинному обучению\n"
            "• Какие выборные курсы посоветуешь для работы с данными?\n"
            "• Сравни программы AI и AI Product\n\n"
            "<i>Для рекомендаций сначала заполните профиль командой /profile</i>"
        )
        await message.answer(help_text, parse_mode=ParseMode.HTML)

    async def _profile_handler(self, message: types.Message, state: FSMContext):
        """Обработчик команды /profile"""
        await state.set_state(UserStates.profile_background)

        profile_text = (
            "📋 <b>Давайте заполним ваш профиль для персонализированных рекомендаций.</b>\n\n"
            "Шаг 1/3: <b>Расскажите о вашем образовании и бэкграунде.</b>\n"
            "<i>Например: 'Бакалавр компьютерных наук, 2 года опыта в анализе данных'</i>"
        )
        await message.answer(profile_text, parse_mode=ParseMode.HTML)

    async def _programs_handler(self, message: types.Message):
        """Обработчик команды /programs"""
        keyboard = InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text="🤖 AI", callback_data="program_ai")],
                [InlineKeyboardButton(text="📱 AI Product", callback_data="program_ai_product")],
                [InlineKeyboardButton(text="Обе программы", callback_data="program_both")],
                [InlineKeyboardButton(text="Сбросить выбор", callback_data="program_none")]
            ]
        )

        await message.answer(
            "Выберите программу для обсуждения:",
            reply_markup=keyboard
        )

    async def _parse_handler(self, message: types.Message):
        """Обработчик команды /parse (админ)"""
        # Проверка прав (в MVP проверяем по ID пользователя)
        admin_id = 123456789  # Замените на реальный ID админа
        if message.from_user.id != admin_id:
            await message.answer("У вас нет прав для этой команды.")
            return

        await message.answer("Начинаю парсинг программ... Это может занять несколько минут.")

        try:
            # Парсинг программ
            parser = ProgramParser(use_headless=True)
            programs = []

            for url in config.parsing.urls:
                await message.answer(f"Парсинг {url}...")
                program = parser.parse_program(url)
                if program:
                    programs.append(program)
                    await message.answer(f"✅ Загружено: {program.name} ({len(program.courses)} курсов)")

            parser.close()

            # Сохранение в JSON
            ProgramParser.save_to_json(programs, "./data/parsed/programs.json")

            # Построение векторного хранилища
            await message.answer("Построение векторного хранилища...")
            vector_store = VectorStoreManager(config.vector_store)
            vector_store.build_vector_store(programs)

            await message.answer(f"✅ Готово! Загружено {len(programs)} программ с общим количеством {sum(len(p.courses) for p in programs)} курсов.")

            # Обновление векторного хранилища в боте
            self.vector_store = vector_store
            self.qa_agent = QAAgent(self.llm_client, vector_store)
            self.recommendation_agent = RecommendationAgent(self.llm_client, vector_store)
            self.workflow = DialogWorkflow(
                supervisor=self.supervisor,
                qa_agent=self.qa_agent,
                recommendation_agent=self.recommendation_agent
            )

        except Exception as e:
            logger.error(f"Ошибка парсинга: {e}")
            await message.answer(f"Ошибка: {str(e)}")

    async def _message_handler(self, message: types.Message, state: FSMContext):
        """Обработчик текстовых сообщений"""
        user_id = message.from_user.id

        # Проверка состояния сбора профиля
        current_state = await state.get_state()

        if current_state == UserStates.profile_background:
            await self._handle_profile_step(message, state, "background")
            return
        elif current_state == UserStates.profile_interests:
            await self._handle_profile_step(message, state, "interests")
            return
        elif current_state == UserStates.profile_goals:
            await self._handle_profile_step(message, state, "goals")
            return

        # Получение профиля пользователя
        user_profile = self.user_profiles.get(user_id)
        program_focus = self._get_user_program_focus(user_id)

        # Обработка кнопок
        if message.text == "❓ Задать вопрос о программе":
            await message.answer("Напишите ваш вопрос о программах или курсах:")
            return
        elif message.text == "🎯 Получить рекомендации курсов":
            if not user_profile:
                await message.answer("Для рекомендаций сначала заполните профиль командой /profile")
                return
            await message.answer("Напишите ваши интересы или цели для подбора курсов:")
            return
        elif message.text == "👤 Заполнить профиль":
            await self._profile_handler(message, state)
            return

        # Показываем индикатор "печатает"
        await self.bot.send_chat_action(message.chat.id, "typing")
        await asyncio.sleep(0.5)  # Небольшая задержка для эффекта

        # Обработка обычного сообщения через диалоговый граф
        try:
            result = self.workflow.invoke(
                user_input=message.text,
                user_profile=user_profile,
                program_focus=program_focus
            )

            await message.answer(result.get("response", "Не удалось сгенерировать ответ."))

        except Exception as e:
            logger.error(f"Ошибка обработки сообщения: {e}")
            await message.answer("Произошла ошибка при обработке вашего запроса.")

    async def _handle_profile_step(self, message: types.Message, state: FSMContext, step: str):
        """Обработка шага заполнения профиля"""
        user_id = message.from_user.id

        if user_id not in self.user_profiles:
            self.user_profiles[user_id] = {
                "background": "",
                "interests": [],
                "career_goals": [],
                "preferred_program": None
            }

        if step == "background":
            self.user_profiles[user_id]["background"] = message.text
            await state.set_state(UserStates.profile_interests)
            await message.answer(
                "Шаг 2/3: <b>Какие области ИИ вас интересуют?</b>\n"
                "<i>Например: 'машинное обучение, компьютерное зрение, NLP'</i>",
                parse_mode=ParseMode.HTML
            )

        elif step == "interests":
            interests = [i.strip() for i in message.text.split(',')]
            self.user_profiles[user_id]["interests"] = interests
            await state.set_state(UserStates.profile_goals)
            await message.answer(
                "Шаг 3/3: <b>Какие у вас карьерные цели?</b>\n"
                "<i>Например: 'работа ML-инженером, развитие в продуктовой аналитике'</i>",
                parse_mode=ParseMode.HTML
            )

        elif step == "goals":
            goals = [g.strip() for g in message.text.split(',')]
            self.user_profiles[user_id]["career_goals"] = goals
            await state.set_state(UserStates.waiting_for_input)

            # Создание объекта UserProfile
            from core.domain import UserProfile
            profile_data = self.user_profiles[user_id]
            user_profile = UserProfile(
                background=profile_data["background"],
                interests=profile_data["interests"],
                career_goals=profile_data["career_goals"],
                preferred_program=profile_data["preferred_program"]
            )

            self.user_profiles[user_id] = user_profile.__dict__

            await message.answer(
                "✅ <b>Профиль сохранен!</b> Теперь я могу давать персонализированные рекомендации.\n\n"
                "Используйте кнопку '🎯 Получить рекомендации курсов' или просто спросите о курсах.",
                parse_mode=ParseMode.HTML
            )

    def _get_user_program_focus(self, user_id: int) -> List[str]:
        """Получение выбранных пользователем программ"""
        # В MVP используем заглушку
        # В реальной реализации здесь было бы хранилище выбора программ
        return []

    async def run(self):
        """Запуск бота"""
        logger.info("Запуск бота...")
        await self.dp.start_polling(self.bot)