import logging
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.callbacks import BaseCallbackHandler
import json

logger = logging.getLogger(__name__)


class OpenRouterClient:
    """Клиент для работы с OpenRouter API"""

    def __init__(self, config):
        self.config = config
        self.llm = ChatOpenAI(
            model=config.model_name,
            openai_api_key=config.openrouter_api_key,
            openai_api_base=config.openrouter_base_url,
            temperature=0.1,
            streaming=False
        )

    def generate_response(self, messages: List[Dict[str, str]]) -> str:
        """Генерация ответа на основе истории сообщений"""
        try:
            langchain_messages = []

            for msg in messages:
                if msg['role'] == 'user':
                    langchain_messages.append(HumanMessage(content=msg['content']))
                elif msg['role'] == 'assistant':
                    langchain_messages.append(AIMessage(content=msg['content']))
                elif msg['role'] == 'system':
                    langchain_messages.append(SystemMessage(content=msg['content']))

            response = self.llm.invoke(langchain_messages)
            return response.content

        except Exception as e:
            logger.error(f"Ошибка при генерации ответа: {e}")
            return "Извините, произошла ошибка при обработке вашего запроса."

    def classify_intent(self, user_input: str) -> Dict[str, Any]:
        """Классификация намерения пользователя"""
        system_prompt = """Ты классификатор намерений для чат-бота магистерских программ.
        Определи тип запроса пользователя и извлеки соответствующую информацию.

        Возможные типы:
        1. question_program - вопрос о программе или курсах
        2. recommendation - запрос рекомендации по выбору курсов
        3. compare - сравнение программ
        4. other - другой запрос

        Верни JSON в формате:
        {
            "intent": "тип_запроса",
            "programs": ["список", "программ"],
            "needs_profile": true/false
        }
        """

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ]

        try:
            response = self.generate_response(messages)
            # Извлечение JSON из ответа
            start = response.find('{')
            end = response.rfind('}') + 1
            if start != -1 and end != 0:
                json_str = response[start:end]
                return json.loads(json_str)
        except:
            pass

        # Фолбэк
        return {
            "intent": "other",
            "programs": [],
            "needs_profile": False
        }