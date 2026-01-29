from typing import TypedDict, Annotated, Dict, Any, List
from langgraph.graph import StateGraph, END
import operator
from agents.supervisor import SupervisorAgent
from agents.qa_agent import QAAgent
from agents.recommendation_agent import RecommendationAgent


class AgentState(TypedDict):
    """Состояние агента для LangGraph"""
    messages: Annotated[List[Dict[str, str]], operator.add]
    user_profile: Dict[str, Any]
    current_program_focus: List[str]
    retrieved_context: List[str]
    next_step: str
    response: str


class DialogWorkflow:
    """Диалоговый граф на LangGraph"""

    def __init__(self, supervisor: SupervisorAgent, qa_agent: QAAgent, recommendation_agent: RecommendationAgent):
        self.supervisor = supervisor
        self.qa_agent = qa_agent
        self.recommendation_agent = recommendation_agent
        self.graph = self._build_graph()

    def _build_graph(self):
        """Построение графа диалога"""

        # Создание графа
        workflow = StateGraph(AgentState)

        # Добавление узлов
        workflow.add_node("supervisor", self._supervisor_node)
        workflow.add_node("retrieve_qa", self._retrieve_qa_node)
        workflow.add_node("generate_recommendation", self._generate_recommendation_node)
        workflow.add_node("collect_profile", self._collect_profile_node)
        workflow.add_node("general_response", self._general_response_node)

        # Начальный узел
        workflow.set_entry_point("supervisor")

        # Условные переходы
        workflow.add_conditional_edges(
            "supervisor",
            self._route_based_on_next_step,
            {
                "retrieve_qa": "retrieve_qa",
                "generate_recommendation": "generate_recommendation",
                "collect_profile": "collect_profile",
                "general_response": "general_response",
                "waiting": END
            }
        )

        # Прямые переходы
        workflow.add_edge("retrieve_qa", END)
        workflow.add_edge("generate_recommendation", END)
        workflow.add_edge("collect_profile", END)
        workflow.add_edge("general_response", END)

        return workflow.compile()

    def _supervisor_node(self, state: AgentState) -> Dict[str, Any]:
        """Узел супервизора"""
        return self.supervisor.analyze_request(state)

    def _retrieve_qa_node(self, state: AgentState) -> Dict[str, Any]:
        """Узел вопросов-ответов"""
        result = self.qa_agent.answer_question(state)

        # Добавление ответа в историю сообщений
        if "response" in result:
            return {
                "messages": [{"role": "assistant", "content": result["response"]}],
                "retrieved_context": result.get("retrieved_context", []),
                "response": result["response"]
            }

        return state

    def _generate_recommendation_node(self, state: AgentState) -> Dict[str, Any]:
        """Узел генерации рекомендаций"""
        result = self.recommendation_agent.generate_recommendations(state)

        if "response" in result:
            return {
                "messages": [{"role": "assistant", "content": result["response"]}],
                "retrieved_context": result.get("retrieved_context", []),
                "response": result["response"]
            }

        return state

    def _collect_profile_node(self, state: AgentState) -> Dict[str, Any]:
        """Узел сбора профиля"""
        profile_message = (
            "📋 <b>Для персонализированных рекомендаций расскажите о себе:</b>\n\n"
            "1. <b>Ваше образование и бэкграунд</b>\n"
            "2. <b>Интересы в области ИИ</b>\n"
            "3. <b>Карьерные цели</b>\n\n"
            "<i>Например: 'Я бакалавр компьютерных наук, интересуюсь машинным обучением, хочу работать в продуктовой аналитике'</i>"
        )

        return {
            "messages": [{"role": "assistant", "content": profile_message}],
            "response": profile_message
        }

    def _general_response_node(self, state: AgentState) -> Dict[str, Any]:
        """Узел общих ответов"""
        from core.llm.client import OpenRouterClient
        from config import config

        llm_client = OpenRouterClient(config.bot)

        system_prompt = """Ты помощник абитуриента магистратуры ИТМО.
        Отвечай на вопросы вежливо и информативно.
        Если вопрос не связан с магистерскими программами, вежливо отклони его.
        Фокусируйся на программах AI и AI Product.
        Отвечай на русском языке.
        Будь полезным и конкретным.
        Используй HTML теги для форматирования ответа: <b> для жирного текста, <i> для курсива.
        """

        messages = state.get('messages', [])
        if messages:
            last_message = messages[-1]
            if last_message['role'] == 'user':
                response = llm_client.generate_response([
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": last_message['content']}
                ])

                return {
                    "messages": [{"role": "assistant", "content": response}],
                    "response": response
                }

        return state

    def _route_based_on_next_step(self, state: AgentState) -> str:
        """Маршрутизация на основе next_step"""
        return state.get("next_step", "general_response")

    def invoke(self, user_input: str, user_profile: Dict = None, program_focus: List[str] = None) -> Dict[str, Any]:
        """Вызов графа с пользовательским вводом"""
        initial_state = {
            "messages": [{"role": "user", "content": user_input}],
            "user_profile": user_profile or {},
            "current_program_focus": program_focus or [],
            "retrieved_context": [],
            "next_step": "supervisor",
            "response": ""
        }

        return self.graph.invoke(initial_state)