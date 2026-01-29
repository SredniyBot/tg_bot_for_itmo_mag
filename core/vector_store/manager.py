import logging
from typing import List, Dict, Any
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from ..domain import Program
import os

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Менеджер векторного хранилища с ChromaDB[citation:2][citation:5]"""

    def __init__(self, config):
        self.config = config
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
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
            Степень: {program.degree}
            Длительность: {program.duration}
            """

            # Информация о курсах
            for course in program.courses:
                course_text = f"""
                Курс: {course.name}
                Тип: {course.type.value}
                Семестр: {course.semester}
                Кредиты: {course.credits}
                Описание: {course.description or course.name}
                """

                document = Document(
                    page_content=course_text,
                    metadata={
                        "program": program.name,
                        "program_url": program.url,
                        "course_name": course.name,
                        "course_type": course.type.value,
                        "semester": course.semester,
                        "is_elective": course.type.value == "elective"
                    }
                )
                documents.append(document)

        return documents

    def build_vector_store(self, programs: List[Program]):
        """Построение векторного хранилища из программ[citation:10]"""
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

        # Сохранение
        self.vector_store.persist()
        logger.info(f"Векторное хранилище создано в {self.config.persist_directory}")

    def load_vector_store(self):
        """Загрузка существующего векторного хранилища"""
        if os.path.exists(self.config.persist_directory):
            self.vector_store = Chroma(
                persist_directory=self.config.persist_directory,
                embedding_function=self.embeddings,
                collection_name=self.config.collection_name
            )
            logger.info("Векторное хранилище загружено")
            return True
        return False

    def similarity_search(self, query: str, k: int = 4, filters: Dict = None) -> List[Document]:
        """Поиск похожих документов[citation:2]"""
        if not self.vector_store:
            raise ValueError("Векторное хранилище не инициализировано")

        return self.vector_store.similarity_search(
            query=query,
            k=k,
            filter=filters
        )

    def search_elective_courses(self, interests: List[str], program_filter: str = None) -> List[Document]:
        """Поиск выборных курсов по интересам"""
        query = " ".join(interests)
        filters = {"is_elective": True}

        if program_filter:
            filters["program"] = program_filter

        return self.similarity_search(query, k=5, filters=filters)