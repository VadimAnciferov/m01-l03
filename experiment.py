"""Эксперимент: весь справочник в контексте против отобранных разделов. Токены, кэш, стоимость, ответы."""
import json
import os
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI

from context import build_messages, count_tokens, load_prompt, load_sections, select_sections

load_dotenv()
client = OpenAI(base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
                api_key=os.environ["OPENROUTER_API_KEY"], timeout=60.0)
MODEL = os.environ["MODEL"]
BUDGET = int(os.getenv("DOC_BUDGET", "600"))  # токенов на документы в режиме selected

QUESTIONS = [
    "Сколько стоит отправить 7 кг хрупкого груза из Астаны в Шымкент?",
    "До какого времени нужно оформить забор курьером, чтобы забрали сегодня?",
    "Груз лежит на складе в Алматы уже 5 дней, я что-то должен платить?",
    "Қоймада сақтау ақылы ма?",
    "Можно ли отправить пауэрбанк?",
]


def ask(messages: list[dict]) -> dict:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(model=MODEL, messages=messages, temperature=0, max_tokens=400)
    u = resp.usage
    details = u.prompt_tokens_details
    return {
        "answer": resp.choices[0].message.content,
        "prompt_tokens": u.prompt_tokens,
        "cached_tokens": (getattr(details, "cached_tokens", 0) or 0) if details else 0,
        "cost_usd": getattr(u, "cost", None) or 0.0,
        "latency_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "experiment.jsonl"
    prompt = load_prompt("support_v1")
    sections = load_sections()
    full_tokens = sum(count_tokens(s.render()) for s in sections)
    print(f"промпт {prompt.version}, разделов {len(sections)}, весь справочник ≈ {full_tokens} токенов\n")

    rows = []
    for q in QUESTIONS:
        chosen = select_sections(q, sections, budget=BUDGET)
        for mode, docs in [("full", sections), ("selected", chosen)]:
            r = ask(build_messages(prompt, q, docs))
            r.update(question=q, mode=mode, prompt_version=prompt.version, docs=[s.title for s in docs])
            rows.append(r)
            print(f"[{mode:<8}] in={r['prompt_tokens']:>5} cached={r['cached_tokens']:>5} "
                  f"${r['cost_usd']:.6f} {r['latency_s']:>5}s  {q}")
            print(f"           {(r['answer'] or '').strip()[:150]}")
        print(f"           отобрано: {[s.title for s in chosen]}\n")

    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    for mode in ("full", "selected"):
        mine = [r for r in rows if r["mode"] == mode]
        print(f"{mode:<8}: вход {sum(r['prompt_tokens'] for r in mine):>6} ток., "
              f"из кэша {sum(r['cached_tokens'] for r in mine):>6}, стоимость ${sum(r['cost_usd'] for r in mine):.5f}")


if __name__ == "__main__":
    main()
