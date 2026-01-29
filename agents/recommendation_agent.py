from typing import Dict, Any, List
from core.llm.client import OpenRouterClient
from core.vector_store.manager import VectorStoreManager
from core.domain import UserProfile


class RecommendationAgent:
    """Агент рекомендаций курсов"""

    def __init__(self, llm_client: OpenRouterClient, vector_store: VectorStoreManager):
        self.llm_client = llm_client
        self.vector_store = vector_store

    def generate_recommendations(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Генерация рекомендаций курсов"""
        user_profile = state.get('user_profile')
        programs = state.get('current_program_focus', [])

        if not user_profile:
            return {
                "response": "Пожалуйста, сначала расскажите о своем бэкграунде и интересах."
            }

        # Поиск релевантных курсов
        query_parts = []
        if user_profile.background:
            query_parts.append(user_profile.background)
        if user_profile.interests:
            query_parts.extend(user_profile.interests)
        if user_profile.career_goals:
            query_parts.extend(user_profile.career_goals)

        query = " ".join(query_parts)

        # Фильтры по программам
        filters = {"is_elective": True}
        if programs:
            filters["program"] = {"$in": programs}

        # Поиск курсов
        relevant_courses = self.vector_store.similarity_search(
            query=query,
            k=8,
            filters=filters
        )

        # Группировка курсов по программам
        courses_by_program = {}
        for doc in relevant_courses:
            program = doc.metadata.get('program', 'Неизвестно')
            if program not in courses_by_program:
                courses_by_program[program] = []
            courses_by_program[program].append(doc)

        # Формирование ответа
        response_parts = []

        for program, courses in courses_by_program.items():
            response_parts.append(f"**Программа: {program}**")

            for i, doc in enumerate(courses[:3], 1):  # Показываем топ-3 на программу
                course_info = (
                    f"{i}. {doc.metadata.get('course_name')}\n"
                    f"   Тип: {'Выборный' if doc.metadata.get('is_elective') else 'Обязательный'}\n"
                    f"   Семестр: {doc.metadata.get('semester', 'Не указан')}\n"
                    f"   Описание: {doc.page_content[:150]}..."
                )
                response_parts.append(course_info)

            response_parts.append("")

        if not response_parts:
            response = "К сожалению, не удалось найти подходящие выборные курсы по вашим критериям."
        else:
            response = "\n".join(response_parts)

        return {
            "retrieved_context": [doc.page_content for doc in relevant_courses],
            "response": response
        }