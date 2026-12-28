"""Диалог в консоли со сжатием истории: старые реплики заменяются резюме от дешёвой модели."""
import os

from dotenv import load_dotenv
from openai import OpenAI

from context import (build_messages, compress_history, count_tokens, load_prompt, load_sections,
                     select_sections)

load_dotenv()
client = OpenAI(base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
                api_key=os.environ["OPENROUTER_API_KEY"], timeout=60.0)
MODEL = os.environ["MODEL"]
HISTORY_BUDGET = int(os.getenv("HISTORY_BUDGET", "800"))  # токенов на историю


def summarize(transcript: str) -> str:
    # Исправлено после прогона сценария (см. README): при max_tokens=150 из методички резюме обрывалось,
    # а на третьем сжатии пришло пустым — в лимит входят скрытые reasoning-токены модели. Номер терялся.
    resp = client.chat.completions.create(
        model=MODEL, temperature=0, max_tokens=600,
        messages=[{"role": "system", "content":
                   "Сожми диалог поддержки в 2–3 предложения. Первой строкой обязательно выпиши факты клиента "
                   "в виде «Отправление: KZ-…; маршрут: …; вес: …» — дословно, включая те, что уже есть в "
                   "прежнем кратком содержании. Затем — суммы и нерешённые вопросы. Справочные ответы "
                   "(тарифы, правила) не пересказывай."},
                  {"role": "user", "content": transcript}],
    )
    return (resp.choices[0].message.content or "").strip()


def read_question() -> str:
    try:
        return input("> ").strip()
    except EOFError:  # вопросы подали через конвейер (сценарий из файла) и они закончились
        return ""


def main() -> None:
    prompt, sections = load_prompt("support_v1"), load_sections()
    history: list[dict] = []
    print("Пустая строка — выход.")
    while question := read_question():
        if not os.isatty(0):
            print(question)  # при вводе из файла показываем вопрос в протоколе
        if sum(count_tokens(m["content"]) for m in history) > HISTORY_BUDGET:
            compressed = compress_history(history, keep_last=4, summarize=summarize)
            if compressed is not history and not compressed[0]["content"].split(":", 1)[1].strip():
                print("  (резюме пустое — историю не сжимаем, чтобы не потерять факты)")
            else:
                history = compressed
                print("  (история сжата)")
                print(f"  резюме: {history[0]['content']}")
        docs = select_sections(question, sections, budget=600)
        resp = client.chat.completions.create(model=MODEL, temperature=0, max_tokens=400,
                                              messages=build_messages(prompt, question, docs, history))
        answer = resp.choices[0].message.content or ""
        print(answer, f"\n  [вход {resp.usage.prompt_tokens} ток.]")
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


if __name__ == "__main__":
    main()
