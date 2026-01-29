import logging
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from ..domain import Program
import os

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Менеджер векторного хранилища с ChromaDB"""

    def __init__(self, config):
        self.config = config
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        # Используем современный импорт HuggingFaceEmbeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.vector_store = None

    def create_documents_from_programs(self, programs: List[Program]) -> List[Document]:
        """Создание документов из программ для индексации"""
        documents = []

        for program in programs:
            # Основная информация о программе
            program_text = f"""
            Программа: {program.name}
            Описание: {program.description}
            URL: {program.url}
            Степень: {program.degree}
            Длительность: {program.duration}
            """

            document = Document(
                page_content=program_text,
                metadata={
                    "program": program.name,
                    "type": "program_info",
                    "source": "ITMO"
                }
            )
            documents.append(document)

            # Информация о курсах
            for course in program.courses:
                course_type_str = ""
                if course.type.value == "mandatory":
                    course_type_str = "обязательный курс"
                elif course.type.value == "elective":
                    course_type_str = "выборный курс"
                else:
                    course_type_str = "практика/стажировка"

                course_text = f"""
                Курс: {course.name}
                Тип: {course_type_str}
                Программа: {program.name}
                Семестр: {course.semester}
                Кредиты: {course.credits}
                """

                if course.description and course.description != course.name:
                    course_text += f"Описание: {course.description}"

                document = Document(
                    page_content=course_text,
                    metadata={
                        "program": program.name,
                        "program_url": program.url,
                        "course_name": course.name,
                        "course_type": course.type.value,
                        "semester": course.semester,
                        "credits": course.credits,
                        "is_elective": course.type.value == "elective",
                        "is_mandatory": course.type.value == "mandatory",
                        "type": "course"
                    }
                )
                documents.append(document)

        return documents

    def build_vector_store(self, programs: List[Program]):
        """Построение векторного хранилища из программ"""
        try:
            # Создание документов
            documents = self.create_documents_from_programs(programs)

            # Разбиение на чанки
            chunks = self.text_splitter.split_documents(documents)
            logger.info(f"Создано {len(chunks)} чанков из {len(documents)} документов")

            # Создание векторного хранилища
            self.vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=self.config.persist_directory,
                collection_name=self.config.collection_name
            )

            # В новых версиях Chroma не требует явного вызова persist()
            logger.info(f"Векторное хранилище создано в {self.config.persist_directory}")
            return True

        except Exception as e:
            logger.error(f"Ошибка при построении векторного хранилища: {e}")
            raise

    def load_vector_store(self):
        """Загрузка существующего векторного хранилища"""
        try:
            if os.path.exists(self.config.persist_directory):
                self.vector_store = Chroma(
                    persist_directory=self.config.persist_directory,
                    embedding_function=self.embeddings,
                    collection_name=self.config.collection_name
                )
                logger.info("Векторное хранилище загружено")
                return True
            return False
        except Exception as e:
            logger.error(f"Ошибка при загрузке векторного хранилища: {e}")
            return False

    def similarity_search(self, query: str, k: int = 4, filters: Dict = None) -> List[Document]:
        """Поиск похожих документов"""
        if not self.vector_store:
            raise ValueError("Векторное хранилище не инициализировано")

        try:
            return self.vector_store.similarity_search(
                query=query,
                k=k,
                filter=filters
            )
        except Exception as e:
            logger.error(f"Ошибка при поиске: {e}")
            return []

    def search_elective_courses(self, interests: List[str], program_filter: str = None) -> List[Document]:
        """Поиск выборных курсов по интересам"""
        query = "Выборные курсы: " + ", ".join(interests)
        filters = {"is_elective": True}

        if program_filter:
            filters["program"] = program_filter

        return self.similarity_search(query, k=5, filters=filters)