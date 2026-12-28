"""Сравнение версий промпта support_v1 и support_v2 на 10 вопросах из questions.jsonl.

Отбор разделов — улучшенный, одинаковый для обеих версий: меняется только промпт.
Пишет compare_prompts.jsonl; версия промпта (имя@хэш) — в каждой записи.
"""
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from context import build_messages, load_prompt, load_sections, select_sections

load_dotenv()
client = OpenAI(base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
                api_key=os.environ["OPENROUTER_API_KEY"], timeout=60.0)
MODEL = os.environ["MODEL"]


def main() -> None:
    sections = load_sections()
    prompts = [load_prompt("support_v1"), load_prompt("support_v2")]
    items = [json.loads(line) for line in Path("questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for item in items:
        q = item["question"]
        docs = select_sections(q, sections, budget=600, improved=True)
        print(q)
        for prompt in prompts:
            t0 = time.perf_counter()
            resp = client.chat.completions.create(model=MODEL, max_tokens=400,
                                                  messages=build_messages(prompt, q, docs))
            answer = (resp.choices[0].message.content or "").strip()
            rows.append({"question": q, "prompt_version": prompt.version, "answer": answer,
                         "docs": [s.title for s in docs], "prompt_tokens": resp.usage.prompt_tokens,
                         "completion_tokens": resp.usage.completion_tokens,
                         "cost_usd": getattr(resp.usage, "cost", None) or 0.0,
                         "latency_s": round(time.perf_counter() - t0, 2)})
            print(f"  [{prompt.version}] {answer}")
        print()

    with open("compare_prompts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    for prompt in prompts:
        mine = [r for r in rows if r["prompt_version"] == prompt.version]
        print(f"{prompt.version}: вход {sum(r['prompt_tokens'] for r in mine)} ток., "
              f"выход {sum(r['completion_tokens'] for r in mine)} ток., ${sum(r['cost_usd'] for r in mine):.5f}")


if __name__ == "__main__":
    main()
