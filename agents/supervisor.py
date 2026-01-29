from typing import Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage
from core.llm.client import OpenRouterClient


class SupervisorAgent:
    """Агент-супервизор для определения намерений и маршрутизации"""

    def __init__(self, llm_client: OpenRouterClient):
        self.llm_client = llm_client

    def analyze_request(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Анализ запроса пользователя"""
        messages = state.get('messages', [])

        if not messages:
            return {"next_step": "collect_profile"}

        last_message = messages[-1]
        if last_message['role'] != 'user':
            return {"next_step": "waiting"}

        user_input = last_message['content']

        # Классификация намерения
        intent_info = self.llm_client.classify_intent(user_input)

        # Определение следующего шага
        if intent_info['intent'] == 'question_program':
            return {
                "next_step": "retrieve_qa",
                "programs": intent_info['programs']
            }
        elif intent_info['intent'] == 'recommendation':
            if state.get('user_profile'):
                return {
                    "next_step": "generate_recommendation",
                    "programs": intent_info['programs']
                }
            else:
                return {"next_step": "collect_profile"}
        else:
            return {"next_step": "general_response"}