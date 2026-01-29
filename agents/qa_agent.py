from typing import Dict, Any, List
from core.llm.client import OpenRouterClient
from core.vector_store.manager import VectorStoreManager


class QAAgent:
    """Агент для ответов на вопросы на основе RAG[citation:6]"""

    def __init__(self, llm_client: OpenRouterClient, vector_store: VectorStoreManager):
        self.llm_client = llm_client
        self.vector_store = vector_store

    def answer_question(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Ответ на вопрос пользователя с использованием RAG"""
        messages = state.get('messages', [])
        programs = state.get('current_program_focus', [])

        if not messages:
            return {"retrieved_context": [], "response": "Не понимаю вопрос."}

        # Извлечение последнего вопроса
        user_input = messages[-1]['content']

        # Поиск релевантного контекста
        filters = {}
        if programs:
            filters["program"] = {"$in": programs}

        context_docs = self.vector_store.similarity_search(
            query=user_input,
            k=4,
            filters=filters if filters else None
        )

        # Формирование контекста
        context = "\n\n".join([
            f"Источник: {doc.metadata.get('program', 'Неизвестно')}\n"
            f"Курс: {doc.metadata.get('course_name', 'Неизвестно')}\n"
            f"Контент: {doc.page_content}"
            for doc in context_docs
        ])

        # Формирование промпта для LLM
        system_prompt = f"""Ты помощник абитуриента магистратуры ИТМО. Отвечай на вопросы, используя предоставленный контекст.

        Контекст из учебных планов:
        {context}

        Если информация в контексте недостаточна, скажи об этом честно.
        Будь точным и полезным.
        """

        # Генерация ответа
        response = self.llm_client.generate_response([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ])

        return {
            "retrieved_context": [doc.page_content for doc in context_docs],
            "response": response
        }