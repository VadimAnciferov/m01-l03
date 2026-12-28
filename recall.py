"""Recall отбора: в какой доле вопросов select_sections положил в контекст нужный раздел. API не нужен."""
import json
from pathlib import Path

from context import count_tokens, load_sections, select_sections

BUDGET = 600


def main() -> None:
    sections = load_sections()
    items = [json.loads(line) for line in Path("questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    titles = {s.title for s in sections}
    assert all(i["section"] in titles for i in items), "в разметке есть раздел, которого нет в справочнике"

    hits = {False: 0, True: 0}
    tokens = {False: 0, True: 0}
    for item in items:
        line = []
        for improved in (False, True):
            chosen = select_sections(item["question"], sections, budget=BUDGET, improved=improved)
            got = [s.title for s in chosen]
            ok = item["section"] in got
            hits[improved] += ok
            tokens[improved] += sum(count_tokens(s.render()) for s in chosen)
            line.append(f"{'+' if ok else '-'} {got}")
        print(f"{item['question']}\n   нужен: {item['section']}\n   базовый:    {line[0]}\n   улучшенный: {line[1]}\n")

    n = len(items)
    print("отбор | recall | среднее число токенов документов на вопрос")
    print(f"базовый (методичка) | {hits[False]}/{n} = {hits[False] / n:.0%} | {tokens[False] / n:.0f}")
    print(f"улучшенный | {hits[True]}/{n} = {hits[True] / n:.0%} | {tokens[True] / n:.0f}")


if __name__ == "__main__":
    main()
