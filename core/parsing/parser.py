import json
import logging
from typing import List, Optional
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup
import time
from ..domain import Program, Course, CourseType

logger = logging.getLogger(__name__)


class ProgramParser:
    """Парсер образовательных программ с поддержкой динамического контента"""

    def __init__(self, use_headless: bool = True):
        self.use_headless = use_headless
        self.driver = None

    def _init_driver(self):
        """Инициализация Selenium WebDriver[citation:3]"""
        from selenium.webdriver.chrome.options import Options
        from selenium.webdriver.chrome.service import Service
        from webdriver_manager.chrome import ChromeDriverManager

        options = Options()
        if self.use_headless:
            options.add_argument("--headless")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")

        self.driver = webdriver.Chrome(
            service=Service(ChromeDriverManager().install()),
            options=options
        )

    def parse_program(self, url: str) -> Optional[Program]:
        """Парсинг программы по URL"""
        try:
            if self.driver is None:
                self._init_driver()

            self.driver.get(url)
            time.sleep(3)  # Ожидание загрузки динамического контента

            # Используем Selenium для получения полного HTML[citation:7]
            page_source = self.driver.page_source
            soup = BeautifulSoup(page_source, 'html.parser')

            # Извлечение названия программы
            title_elem = soup.find('h1')
            program_name = title_elem.text.strip() if title_elem else "Неизвестная программа"

            # Извлечение описания
            description = self._extract_description(soup)

            # Извлечение курсов (предполагаем определенную структуру таблиц)
            courses = self._extract_courses(soup)

            return Program(
                name=program_name,
                url=url,
                description=description,
                courses=courses,
                duration="2 года",
                degree="Магистр"
            )

        except Exception as e:
            logger.error(f"Ошибка при парсинге {url}: {e}")
            return None

    def _extract_description(self, soup: BeautifulSoup) -> str:
        """Извлечение описания программы"""
        # Поиск блока с описанием (адаптируйте под структуру сайта)
        desc_selectors = ['.program-description', '.content-block', 'article']

        for selector in desc_selectors:
            element = soup.select_one(selector)
            if element:
                return element.text.strip()[:1000]  # Ограничиваем длину

        return "Описание не найдено"

    def _extract_courses(self, soup: BeautifulSoup) -> List[Course]:
        """Извлечение курсов из таблицы учебного плана[citation:7]"""
        courses = []

        # Поиск таблиц с курсами
        tables = soup.find_all('table')

        for table in tables:
            rows = table.find_all('tr')[1:]  # Пропускаем заголовок

            for row in rows:
                cols = row.find_all('td')
                if len(cols) >= 4:
                    try:
                        course_name = cols[0].text.strip()
                        course_type_str = cols[1].text.strip().lower()

                        # Определение типа курса
                        if 'обязательн' in course_type_str:
                            course_type = CourseType.MANDATORY
                        elif 'выборн' in course_type_str:
                            course_type = CourseType.ELECTIVE
                        else:
                            course_type = CourseType.PRACTICE

                        semester = int(cols[2].text.strip()) if cols[2].text.strip().isdigit() else 1
                        credits = int(cols[3].text.strip()) if cols[3].text.strip().isdigit() else 3

                        course = Course(
                            name=course_name,
                            type=course_type,
                            semester=semester,
                            credits=credits,
                            description=course_name  # В качестве описания используем название
                        )
                        courses.append(course)

                    except (ValueError, IndexError) as e:
                        continue

        return courses

    def close(self):
        """Закрытие драйвера"""
        if self.driver:
            self.driver.quit()

    @staticmethod
    def save_to_json(programs: List[Program], filename: str):
        """Сохранение программ в JSON"""
        data = []
        for program in programs:
            program_data = {
                "name": program.name,
                "url": program.url,
                "description": program.description,
                "duration": program.duration,
                "degree": program.degree,
                "courses": [
                    {
                        "name": course.name,
                        "type": course.type.value,
                        "semester": course.semester,
                        "credits": course.credits,
                        "description": course.description
                    }
                    for course in program.courses
                ],
                "parsed_at": program.parsed_at.isoformat()
            }
            data.append(program_data)

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def load_from_json(filename: str) -> List[Program]:
        """Загрузка программ из JSON"""
        import json
        from datetime import datetime

        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)

        programs = []
        for item in data:
            courses = []
            for course_data in item.get('courses', []):
                course = Course(
                    name=course_data['name'],
                    type=CourseType(course_data['type']),
                    semester=course_data['semester'],
                    credits=course_data['credits'],
                    description=course_data.get('description')
                )
                courses.append(course)

            program = Program(
                name=item['name'],
                url=item['url'],
                description=item['description'],
                courses=courses,
                duration=item['duration'],
                degree=item['degree'],
                parsed_at=datetime.fromisoformat(item['parsed_at'])
            )
            programs.append(program)

        return programs