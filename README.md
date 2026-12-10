# Arabic Wiki Agent

A small Python research agent that answers Arabic questions using Arabic Wikipedia. Built for the DEV Sentry Agent Tracing Challenge. The repo includes the earlier implementations so you can reproduce the comparison.

[Watch or download the 34-second demo](https://github.com/rihletthaka/arabic-wiki-agent/releases/tag/v0.1.0-demo) to see the sample mode and the live-source failure case.

## Run it

Requires Python 3.11 or newer and your own Groq API key. To send model and tool traces to Sentry, set `SENTRY_DSN` to a DSN from your own project. Do not commit either value.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Set GROQ_API_KEY in your environment. SENTRY_DSN is optional.
python wiki_agent.py v2 3
```

If the Wikipedia API refuses requests from your network, use the explicitly labeled local fixture to test the agent loop, tool calls, model token usage and tracing. The fixture contains small handwritten sample facts and does not fetch Wikipedia. It still uses Groq for model calls.

```sh
AGENT_SOURCE=fixture python wiki_agent.py v2 3
```

## Versions

- `v1`: exact-title requests without a dedicated User-Agent, and no deduplication of failed calls.
- `v1b`: identified requests but passed whole articles to the model.
- `v2`: searches first, caps the extracted intro at 1,200 characters, caches successful live lookups, skips duplicate failed tool calls and uses a bounded loop. It does not report a sourced answer if no tool call succeeded.

The CLI reports timing and token totals from successful model responses. When `SENTRY_DSN` is configured, Sentry traces record model calls, tool spans and per-run version tags. The public code disables GenAI prompt/response capture; the original challenge test used only sample questions. Don't use real personal data for experiments.

The code and write-up were made with AI assistance.
