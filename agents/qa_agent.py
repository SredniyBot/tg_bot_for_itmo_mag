from typing import Dict, Any, List
from core.llm.client import OpenRouterClient
from core.vector_store.manager import VectorStoreManager


class QAAgent:
    """Агент для ответов на вопросы на основе RAG"""

    def __init__(self, llm_client: OpenRouterClient, vector_store: VectorStoreManager):
        self.llm_client = llm_client
        self.vector_store = vector_store

    def answer_question(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Ответ на вопрос пользователя с использованием RAG"""
        messages = state.get('messages', [])
        programs = state.get('current_program_focus', [])
        user_profile = state.get('user_profile', {})

        if not messages:
            return {"retrieved_context": [], "response": "Не понимаю вопрос."}

        # Извлечение последнего вопроса
        user_input = messages[-1]['content']

        # Поиск релевантного контекста
        filters = {}
        if programs:
            filters["program"] = {"$in": programs}

        # Если вопрос о выборных курсах, добавляем фильтр
        question_lower = user_input.lower()
        if any(word in question_lower for word in ['выборн', 'электив', 'по выбору', 'optional', 'elective']):
            filters["is_elective"] = True

        # Если вопрос об обязательных курсах
        if any(word in question_lower for word in ['обязательн', 'основн', 'базов', 'mandatory', 'required']):
            filters["is_mandatory"] = True

        context_docs = self.vector_store.similarity_search(
            query=user_input,
            k=6,  # Увеличиваем количество для лучшего контекста
            filters=filters if filters else None
        )

        # Формирование контекста
        if context_docs:
            context_parts = []
            for doc in context_docs:
                program = doc.metadata.get('program', 'Неизвестно')
                course_name = doc.metadata.get('course_name', '')
                semester = doc.metadata.get('semester', '')
                credits = doc.metadata.get('credits', '')

                info = f"Программа: {program}\n"
                if course_name:
                    info += f"Курс: {course_name}\n"
                if semester:
                    info += f"Семестр: {semester}\n"
                if credits:
                    info += f"Кредиты: {credits}\n"
                info += f"Информация: {doc.page_content[:300]}..."
                context_parts.append(info)

            context = "\n\n".join(context_parts)
        else:
            context = "Информация по вашему запросу не найдена в базе данных программ."

        # Добавляем информацию о профиле пользователя, если есть
        profile_context = ""
        if user_profile:
            if user_profile.get('background'):
                profile_context += f"\nБэкграунд пользователя: {user_profile['background']}"
            if user_profile.get('interests'):
                profile_context += f"\nИнтересы: {', '.join(user_profile['interests'])}"

        # Формирование промпта для LLM
        system_prompt = f"""Ты помощник абитуриента магистратуры ИТМО. 
        Отвечай на вопросы вежливо, информативно и точно, используя предоставленный контекст.

        Контекст из учебных планов:
        {context}
        {profile_context}

        Инструкции:
        1. Отвечай на русском языке
        2. Будь максимально полезным и конкретным
        3. Если информации в контексте недостаточно, честно скажи об этом
        4. Если вопрос не связан с магистерскими программами ИТМО, вежливо отклони его
        5. Фокусируйся на программах AI и AI Product
        6. При ответе о курсах указывай программу, тип курса, семестр и кредиты
        7. Не придумывай информацию, которой нет в контексте
        """

        # Генерация ответа
        response = self.llm_client.generate_response([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ])

        return {
            "retrieved_context": [doc.page_content[:500] for doc in context_docs] if context_docs else [],
            "response": response
        }