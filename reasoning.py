"""Бюджет рассуждения: один вопрос с расчётом при разном reasoning.effort."""
import json
import os
import re
import time

import openai
from dotenv import load_dotenv
from openai import OpenAI

from context import build_messages, load_prompt, load_sections

load_dotenv()
client = OpenAI(base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
                api_key=os.environ["OPENROUTER_API_KEY"], timeout=120.0)
MODEL = os.getenv("MODEL_REASONING", os.environ["MODEL"])
EFFORTS = os.getenv("EFFORTS", "none,low,high").split(",")
RUNS = int(os.getenv("RUNS", "3"))

QUESTION = ("Отправляю из Астаны в Шымкент 7,3 кг хрупкой посуды, объявленная ценность 80 000 тенге, "
            "со страховкой и курьерским забором. Сколько всего заплачу?")
# Верный ответ: 1 200 + 7,3 × 250 = 3 025; хрупкое +500 (1 место) = 3 525; страховка 800; курьер 1 000; итого 5 325 тенге

messages = build_messages(load_prompt("support_v1"), QUESTION, load_sections())
rows = []

for run in range(1, RUNS + 1):
    for effort in EFFORTS:
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=MODEL, messages=messages, max_tokens=4000,
                extra_body={"reasoning": {"effort": effort}},  # параметр OpenRouter
            )
        except openai.APIStatusError as err:
            print(f"effort={effort:<7} ОШИБКА {err.status_code}: {str(err)[:150]}\n")
            rows.append({"run": run, "effort": effort, "error": str(err)[:200]})
            continue
        u = resp.usage
        rt = getattr(u.completion_tokens_details, "reasoning_tokens", None) if u.completion_tokens_details else None
        answer = (resp.choices[0].message.content or "").strip().replace("\n", " ")
        ok = "5325" in re.sub(r"[\s\u00a0\u202f]", "", answer)  # «5 325» с любым пробелом
        latency = round(time.perf_counter() - t0, 1)
        cost = getattr(u, "cost", 0) or 0
        print(f"effort={effort:<7} ok={ok!s:<5} reasoning_tokens={rt} out={u.completion_tokens} "
              f"${cost:.5f} {latency}s finish={resp.choices[0].finish_reason}")
        print(f"    {answer[:200]}\n")
        rows.append({"run": run, "effort": effort, "ok": ok, "reasoning_tokens": rt,
                     "completion_tokens": u.completion_tokens, "cost_usd": cost, "latency_s": latency,
                     "answer": answer})

with open("reasoning.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print("effort | верно | reasoning-токены (среднее) | стоимость (среднее), $ | время (среднее), с")
for effort in EFFORTS:
    mine = [r for r in rows if r["effort"] == effort and "error" not in r]
    if not mine:
        print(f"{effort} | не поддерживается")
        continue
    n = len(mine)
    print(f"{effort} | {sum(r['ok'] for r in mine)}/{n} | {sum(r['reasoning_tokens'] or 0 for r in mine) / n:.0f} | "
          f"{sum(r['cost_usd'] for r in mine) / n:.5f} | {sum(r['latency_s'] for r in mine) / n:.1f}")
