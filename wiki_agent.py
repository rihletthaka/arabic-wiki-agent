"""Arabic Wikipedia research agent, traced with Sentry Agent Tracing.

Two versions of the same agent:
  v1  = first naive version (every tool call fails: Wikipedia answers 403 without a User-Agent)
  v1b = v1 + User-Agent fix (works, but returns whole articles: huge token usage)
  v2  = search + intro only (<=1200 chars) + cache + stop on repeated failure

Run:  python wiki_agent.py v1 | v1b | v2   [number_of_questions]
Needs env: GROQ_API_KEY (free); SENTRY_DSN is optional
"""
import json
import os
import sys
import time

import httpx
import sentry_sdk
import sentry_sdk.ai
from openai import OpenAI

VERSION = sys.argv[1] if len(sys.argv) > 1 else "v2"
MODEL = os.environ.get("AGENT_MODEL", "openai/gpt-oss-120b")
FALLBACKS = ["openai/gpt-oss-20b"]

sentry_sdk.init(
    dsn=os.getenv("SENTRY_DSN"),
    traces_sample_rate=1.0,
    release=f"arabic-wiki-agent@{VERSION}",
    environment="final-run",
    data_collection={"gen_ai": {"inputs": False, "outputs": False}},
)

client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=os.environ["GROQ_API_KEY"])
WIKI = "https://ar.wikipedia.org/w/api.php"
UA = {"User-Agent": "ArabicWikiAgent/1.0 (DEV Sentry Challenge educational demo)"}
HEADERS = {} if VERSION == "v1" else UA  # v1 forgot the User-Agent: this is the bug the traces showed

SYSTEM = (
    "أنت وكيل بحث عربي. أجب عن سؤال المستخدم بالعربية في جملتين أو ثلاث، "
    "اعتمادًا على نص الأداة فقط. استخدم الأداة قبل الإجابة. "
    "لا تضف أي معلومة غير موجودة في نص الأداة، ولا تكتب اسم المصدر في الإجابة. "
    "إذا لم تحصل على مصدر، لا تخمّن الإجابة."
)

TOOLS_V1 = [{
    "type": "function",
    "function": {
        "name": "get_article",
        "description": "اجلب نص مقالة من ويكيبيديا العربية بعنوانها الدقيق",
        "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string", "description": "العنوان الدقيق للمقالة"}},
            "required": ["title"],
        },
    },
}]

TOOLS_V2 = [{
    "type": "function",
    "function": {
        "name": "search_wiki",
        "description": "ابحث في ويكيبيديا العربية بكلمات السؤال واحصل على مقدمة أفضل مقالة",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "كلمات البحث"}},
            "required": ["query"],
        },
    },
}]


# ---------------- tools ----------------
def get_article_v1(title: str) -> str:
    """Naive: exact title, whole article text. Fails on wrong titles, returns huge text."""
    r = httpx.get(WIKI, params={
        "action": "query", "prop": "extracts", "explaintext": 1, "titles": title,
        "format": "json", "redirects": 1}, headers=HEADERS, timeout=30)
    page = next(iter(response_json(r)["query"]["pages"].values()))
    if "missing" in page:
        raise ValueError(f"المقالة غير موجودة: {title}")
    return page["extract"]


_cache: dict[str, str] = {}
FIXTURE = os.getenv("AGENT_SOURCE") == "fixture"
# Handwritten sample facts for a repeatable demo when the live API is unavailable.
SAMPLES = (
    (("القاهرة", "المصرية"), "جامعة القاهرة", "افتُتحت الجامعة المصرية، التي أصبحت جامعة القاهرة، سنة 1908."),
    (("الأردن", "عمان", "عمّان"), "عمّان", "عمّان هي عاصمة الأردن. لا تتضمن هذه العينة رقماً موثقاً للسكان."),
    (("سينا",), "ابن سينا", "ابن سينا طبيب وفيلسوف، ومن أشهر كتبه القانون في الطب."),
    (("نهر", "النيل"), "نهر النيل", "يُذكر النيل عادةً ضمن أطول أنهار العالم، وتعتمد المقارنة مع الأمازون على طريقة القياس."),
    (("سكري",), "السكري", "السكري مجموعة أمراض يرتفع فيها مستوى السكر في الدم."),
    (("بايثون", "بيثون", "python"), "بايثون", "بايثون لغة برمجة عالية المستوى وعامة الاستخدام."),
)


def response_json(response):
    response.raise_for_status()
    return response.json()


def search_wiki_v2(query: str) -> str:
    """Fixed: search first, then only the intro (<=1200 chars), cached."""
    if FIXTURE:
        for keys, title, text in SAMPLES:
            if any(key in query.lower() for key in keys):
                return f"[عينة محلية: {title}] {text}"
        raise LookupError("لا توجد عينة محلية لهذا السؤال")
    if query in _cache:
        return _cache[query]
    s = response_json(httpx.get(WIKI, params={"action": "query", "list": "search", "srsearch": query,
                                "srlimit": 1, "format": "json"}, headers=HEADERS, timeout=30))
    hits = s["query"]["search"]
    if not hits:
        raise LookupError("لا توجد نتائج")
    title = hits[0]["title"]
    r = httpx.get(WIKI, params={"action": "query", "prop": "extracts", "explaintext": 1,
                                "exintro": 1, "titles": title, "format": "json"}, headers=HEADERS, timeout=30)
    page = next(iter(response_json(r)["query"]["pages"].values()))
    out = f"[{title}] " + page.get("extract", "")[:1200]
    _cache[query] = out
    return out


def run_tool(name: str, args: dict) -> str:
    with sentry_sdk.start_span(
        name=f"execute_tool {name}",
        attributes={
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": name,
        },
    ) as span:
        try:
            if name == "get_article":
                out = get_article_v1(**args)
            elif name == "search_wiki":
                out = search_wiki_v2(**args)
            else:
                raise ValueError(f"أداة غير معروفة: {name}")
            span.set_attribute("tool.output_chars", len(out))
            span.set_attribute("tool.source", "fixture" if FIXTURE and name == "search_wiki" else "live")
            return out
        except Exception as e:  # report the broken tool call to Sentry
            span.set_attribute("tool.failed", True)
            sentry_sdk.capture_exception(e)
            return f"خطأ: {type(e).__name__}"


USAGE = [0, 0, 0]  # input tokens, output tokens, successful model responses


def chat(messages, tools):
    last = None
    for model in dict.fromkeys([MODEL] + FALLBACKS):
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, tools=tools, max_tokens=700)
            if response.usage:
                USAGE[0] += response.usage.prompt_tokens
                USAGE[1] += response.usage.completion_tokens
                USAGE[2] += 1
            return response
        except Exception as e:
            last = e
            time.sleep(2)
    raise last


def ask(question: str, session: str) -> str:
    tools = TOOLS_V2 if VERSION == "v2" else TOOLS_V1
    max_steps = 4 if VERSION == "v2" else 6
    sentry_sdk.ai.set_conversation_id(session)
    sentry_sdk.set_tag("agent.version", VERSION)
    with sentry_sdk.start_span(
        name=f"invoke_agent wiki-agent-{VERSION}",
        attributes={
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": f"wiki-agent-{VERSION}",
            "gen_ai.request.model": MODEL,
        },
    ):
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        failed_calls = set()
        retrieved = False
        for _ in range(max_steps):
            resp = chat(messages, tools)
            msg = resp.choices[0].message
            if not msg.tool_calls:
                if VERSION == "v2" and not retrieved:
                    return "لا يمكن تقديم إجابة موثقة لأن المصدر لم يتوفر."
                return msg.content or ""
            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [t.model_dump() for t in msg.tool_calls]})
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                key = (tc.function.name, json.dumps(args, sort_keys=True))
                if VERSION == "v2" and key in failed_calls:
                    result = "هذه الأداة فشلت بنفس المدخلات. المصدر غير متاح؛ لا تخمّن."
                else:
                    result = run_tool(tc.function.name, args)
                    if result.startswith("خطأ"):
                        failed_calls.add(key)
                    else:
                        retrieved = True
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
        return "(لم أصل لإجابة ضمن عدد الخطوات المسموح)" if retrieved else "لا يمكن تقديم إجابة موثقة لأن المصدر لم يتوفر."


QUESTIONS = [
    "متى تأسست جامعة القاهرة؟",
    "ما هي عاصمة الأردن؟",
    "من هو ابن سينا؟",
    "ما هو أطول نهر في العالم؟",
    "ما هو مرض السكري؟",
    "ما هي لغة البرمجة بايثون؟",
]

if __name__ == "__main__":
    print(f"Source: {'bundled fixture (not live Wikipedia)' if FIXTURE and VERSION == 'v2' else 'live Arabic Wikipedia'}")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else len(QUESTIONS)
    for i, q in enumerate(QUESTIONS[:n]):
        t0 = time.monotonic()
        USAGE[:] = [0, 0, 0]
        with sentry_sdk.start_span(name=f"question-{i+1}", attributes={"sentry.op": "function"}):
            try:
                ans = ask(q, f"{VERSION}-session-{i+1}")
            except Exception as e:
                sentry_sdk.capture_exception(e)
                ans = f"فشل الطلب: {type(e).__name__}"
        print(f"[{VERSION}] Q{i+1} ({time.monotonic()-t0:.1f}s): {q}\n  -> {ans}\n  tokens in/out: {USAGE[0]}/{USAGE[1]} ({USAGE[2]} model responses)\n")
    sentry_sdk.flush(timeout=15)
