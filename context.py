"""Сборка контекста для бота Qoima: версия промпта, отбор документов, бюджет токенов, сжатие истории."""
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import tiktoken

ENC = tiktoken.get_encoding("o200k_base")  # оценка; точное число — usage из ответа API
BASE = Path(__file__).parent


def count_tokens(text: str) -> int:
    return len(ENC.encode(text))


@dataclass(frozen=True)
class Prompt:
    name: str
    text: str

    @property
    def version(self) -> str:
        # Версия = имя файла + короткий хэш содержимого: любое изменение текста видно в журнале
        return f"{self.name}@{hashlib.sha256(self.text.encode()).hexdigest()[:8]}"


def load_prompt(name: str) -> Prompt:
    return Prompt(name, (BASE / "prompts" / f"{name}.md").read_text(encoding="utf-8").strip())


@dataclass(frozen=True)
class Section:
    title: str
    body: str

    def render(self) -> str:
        return f"## {self.title}\n{self.body}"


def load_sections(path: str = "data/faq.md") -> list[Section]:
    text = (BASE / path).read_text(encoding="utf-8")
    parts = re.split(r"^## ", text, flags=re.MULTILINE)[1:]  # первая часть — заголовок файла
    sections = []
    for part in parts:
        title, _, body = part.partition("\n")
        sections.append(Section(title.strip(), body.strip()))
    return sections


WORD_RE = re.compile(r"[a-zа-яёәғқңөұүһі0-9]+")


def stems(text: str) -> set[str]:
    """Грубая «основа» слова: первые 5 букв. Для русского сойдёт, для казахского — плохо (модуль 4)."""
    return {w[:5] for w in WORD_RE.findall(text.lower()) if len(w) >= 3}


# --- Домашнее задание, п. 2: улучшение отбора без внешних библиотек -------------------------------

# Слова вопроса, которые есть почти в любом разделе и ничего не говорят о теме
STOP_WORDS = {
    "можно", "нужно", "чтобы", "как", "что", "это", "или", "если", "ли", "для", "при", "мой", "моя", "мне",
    "хочу", "надо", "будет", "есть", "груз", "груза", "грузы",
    # «посылка» в стоп-слова не кладём: первая версия списка с ней потеряла раздел «Тариф на посылки»
    "отправить", "отправка", "отправки", "сколько", "стоит", "какой", "какая", "делать", "qoima",
    # казахские служебные и общие слова
    "қалай", "қанша", "неше", "бола", "болады", "керек", "және", "үшін", "жүк", "жүкті", "жүгім",
}

# Приставка слова вопроса -> русские слова справочника, которые нужно добавить к запросу.
# Синонимы и разговорные варианты:
SYNONYMS = {
    "повербанк": ["пауэрбанки", "аккумуляторы"],
    "powerbank": ["пауэрбанки", "аккумуляторы"],
    "power": ["пауэрбанки", "аккумуляторы"],
    "батаре": ["аккумуляторы"],
    "сломал": ["повреждении", "претензию"],
    "разбил": ["повреждении", "претензию", "хрупкий"],
    "повред": ["претензию"],
    "потеря": ["утрате", "претензию"],
    "компенсац": ["претензию"],
    "застрах": ["страхование", "страховка"],
    "забра": ["курьер", "забор"],
    "перенаправ": ["переадресовать", "переадресация"],
    "отказал": ["отказ", "возврат"],
    "закрыва": ["часы", "работы"],
    "открыва": ["часы", "работы"],
    "трек": ["отслеживание", "номер", "статус"],
    "цена": ["тариф"],
    "стоит": ["тариф"],
    "стоимост": ["тариф"],
}
# Простой казахско-русский словарь (тоже по приставке: казахский язык агглютинативный, окончаний много)
KK_RU = {
    "қойма": ["склад"],
    "сақта": ["хранение"],
    "ақылы": ["тенге", "бесплатны"],
    "жеткіз": ["доставки", "сроки"],
    "күн": ["дня", "сроки"],
    "сынғыш": ["хрупкие", "хрупкий"],
    "сақтандыр": ["страхование", "страховка"],
    "курьер": ["курьер", "забор"],
    "баға": ["тариф"],
    "тұрады": ["тариф", "стоит"],
    "шағым": ["претензию", "претензии"],
    "бүлін": ["повреждении", "претензию"],
    "төле": ["оплата", "оплачивают"],
    "қайтар": ["возврат"],
    "тыйым": ["запрещены", "запрещённые"],
    "жұмыс": ["часы", "работы"],
    "уақыт": ["часы", "работы"],
}


def expand_query(question: str) -> set[str]:
    """Основы слов вопроса без стоп-слов + основы синонимов и переводов."""
    result: set[str] = set()
    for word in WORD_RE.findall(question.lower()):
        for table in (SYNONYMS, KK_RU):
            for prefix, extra in table.items():
                if word.startswith(prefix):
                    result |= stems(" ".join(extra))
        if len(word) >= 3 and word not in STOP_WORDS:
            result.add(word[:5])
    return result


def select_sections(question: str, sections: list[Section], budget: int, top_k: int = 4,
                    improved: bool = False) -> list[Section]:
    """Берём самые похожие на вопрос разделы, пока не кончится бюджет токенов.

    improved=False — отбор из методички; improved=True — со стоп-словами, синонимами и казахским словарём.
    """
    q = expand_query(question) if improved else stems(question)
    scored = []
    for s in sections:
        score = 2 * len(q & stems(s.title)) + len(q & stems(s.body))
        if score > 0:
            scored.append((score, s))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    chosen, used = [], 0
    for _, s in scored[:top_k]:
        cost = count_tokens(s.render())
        if used + cost > budget:
            break
        chosen.append(s)
        used += cost
    return chosen


def render_documents(sections: list[Section]) -> str:
    body = "\n\n".join(s.render() for s in sections) if sections else "(подходящих разделов не найдено)"
    return f"<documents>\n{body}\n</documents>"


def build_messages(prompt: Prompt, question: str, sections: list[Section],
                   history: list[dict] | None = None) -> list[dict]:
    """Порядок: стабильное (инструкции) -> документы -> история -> вопрос."""
    return [
        {"role": "system", "content": prompt.text + "\n\n" + render_documents(sections)},
        *(history or []),
        {"role": "user", "content": question},
    ]


def compress_history(history: list[dict], keep_last: int, summarize) -> list[dict]:
    """Старые реплики заменяем кратким резюме, последние keep_last оставляем дословно."""
    if len(history) <= keep_last:
        return history
    old, recent = history[:-keep_last], history[-keep_last:]
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in old)
    summary = summarize(transcript)
    return [{"role": "user", "content": f"Краткое содержание предыдущего разговора: {summary}"},
            {"role": "assistant", "content": "Понял, продолжаю с учётом этого."}, *recent]
