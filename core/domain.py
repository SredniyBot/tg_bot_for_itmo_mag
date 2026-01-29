from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class CourseType(Enum):
    """Тип курса"""
    MANDATORY = "mandatory"
    ELECTIVE = "elective"
    PRACTICE = "practice"


@dataclass
class Course:
    """Модель курса"""
    name: str
    type: CourseType
    semester: int
    credits: int
    description: Optional[str] = None
    prerequisites: List[str] = None

    def __post_init__(self):
        if self.prerequisites is None:
            self.prerequisites = []


@dataclass
class Program:
    """Модель образовательной программы"""
    name: str
    url: str
    description: str
    courses: List[Course]
    duration: str
    degree: str
    parsed_at: datetime = None

    def __post_init__(self):
        if self.parsed_at is None:
            self.parsed_at = datetime.now()


@dataclass
class UserProfile:
    """Профиль пользователя"""
    background: str
    interests: List[str]
    career_goals: List[str]
    preferred_program: Optional[str] = None


@dataclass
class DialogState:
    """Состояние диалога для LangGraph"""
    messages: List[Dict[str, Any]]
    user_profile: Optional[UserProfile]
    current_program_focus: List[str]
    retrieved_context: List[str]
    next_step: str = "supervisor"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "messages": self.messages,
            "user_profile": self.user_profile.__dict__ if self.user_profile else None,
            "current_program_focus": self.current_program_focus,
            "retrieved_context": self.retrieved_context,
            "next_step": self.next_step
        }