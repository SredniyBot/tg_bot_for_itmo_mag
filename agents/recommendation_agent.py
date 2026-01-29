from typing import Dict, Any, List
from core.llm.client import OpenRouterClient
from core.vector_store.manager import VectorStoreManager


class RecommendationAgent:
    """Агент рекомендаций курсов"""

    def __init__(self, llm_client: OpenRouterClient, vector_store: VectorStoreManager):
        self.llm_client = llm_client
        self.vector_store = vector_store

    def generate_recommendations(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Генерация рекомендаций курсов"""
        user_profile = state.get('user_profile', {})
        programs = state.get('current_program_focus', [])

        if not user_profile or (not user_profile.get('interests') and not user_profile.get('career_goals')):
            return {
                "response": "Для персонализированных рекомендаций расскажите о своих интересах и карьерных целях. Используйте команду /profile или просто напишите о своих интересах."
            }

        # Формируем запрос на основе профиля
        query_parts = []
        if user_profile.get('background'):
            query_parts.append(f"бэкграунд: {user_profile['background']}")
        if user_profile.get('interests'):
            query_parts.append(f"интересы: {', '.join(user_profile['interests'])}")
        if user_profile.get('career_goals'):
            query_parts.append(f"цели: {', '.join(user_profile['career_goals'])}")

        query = "Рекомендуйте выборные курсы для: " + ", ".join(query_parts)

        # Фильтры по программам
        filters = {"is_elective": True}
        if programs:
            filters["program"] = {"$in": programs}

        # Поиск курсов
        relevant_courses = self.vector_store.similarity_search(
            query=query,
            k=10,
            filters=filters
        )

        # Группировка курсов по программам
        courses_by_program = {}
        for doc in relevant_courses:
            program = doc.metadata.get('program', 'Общие курсы')
            if program not in courses_by_program:
                courses_by_program[program] = []

            course_info = {
                "name": doc.metadata.get('course_name', 'Неизвестный курс'),
                "description": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                "semester": doc.metadata.get('semester', 'Не указан'),
                "credits": doc.metadata.get('credits', 'Не указано'),
                "relevance_score": doc.metadata.get('score', 0)
            }
            courses_by_program[program].append(course_info)

        # Формирование ответа с помощью LLM
        system_prompt = f"""Ты помощник по рекомендации курсов для магистратуры ИТМО.
        На основе профиля пользователя и найденных курсов составь персонализированные рекомендации.

        Профиль пользователя:
        - Бэкграунд: {user_profile.get('background', 'Не указан')}
        - Интересы: {', '.join(user_profile.get('interests', []))}
        - Карьерные цели: {', '.join(user_profile.get('career_goals', []))}

        Найденные курсы:
        """

        for program, courses in courses_by_program.items():
            system_prompt += f"\n\nПрограмма: {program}\n"
            for i, course in enumerate(courses[:4], 1):  # Берем топ-4 на программу
                system_prompt += f"{i}. {course['name']}\n"
                system_prompt += f"   Семестр: {course['semester']}, Кредиты: {course['credits']}\n"
                system_prompt += f"   Описание: {course['description']}\n"

        system_prompt += """
        Инструкции:
        1. Представься и объясни, что рекомендации основаны на профиле пользователя
        2. Сгруппируй рекомендации по программам
        3. Для каждого курса кратко объясни, почему он подходит
        4. Дай 3-5 основных рекомендаций
        5. Будь дружелюбным и мотивирующим
        6. В конце предложи заполнить профиль более подробно, если информации недостаточно
        """

        response = self.llm_client.generate_response([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Сгенерируй персонализированные рекомендации курсов на основе моего профиля."}
        ])

        return {
            "retrieved_context": [f"{doc.metadata.get('program', '')}: {doc.metadata.get('course_name', '')}"
                                  for doc in relevant_courses],
            "response": response
        }