#!/usr/bin/env python3
"""
generate_project.py

Uses Google Gemini to generate code for every file in a project scaffold.

Setup:
    pip install google-generativeai
    export GEMINI_API_KEY="your-key-here"

Usage:
    python generate_project.py                 # generate everything
    python generate_project.py --dry-run        # print prompts, call nothing
    python generate_project.py --only app/config.py app/core/settings.py
    python generate_project.py --model gemini-2.5-pro --sleep 2

How it works:
    1. Files are generated in dependency order (config/settings/core first,
       then models/schemas, then db/rag/tools, then agents/workflows/api).
    2. Already-generated files are fed back in as context for later files,
       so e.g. router_agent.py can see what's actually in config.py instead
       of guessing at names/signatures.
    3. Each response is cleaned of markdown code fences before being written.
"""

import os
import re
import sys
import time
import argparse
from pathlib import Path

try:
    # pyrefly: ignore [missing-import]
    import google.generativeai as genai
except ImportError:
    sys.exit(
        "Missing dependency. Install it with:\n    pip install google-generativeai"
    )

# --------------------------------------------------------------------------
# 1. Edit this to describe YOUR project. The more specific, the better the
#    generated code will be (naming conventions, frameworks, DB, etc).
# --------------------------------------------------------------------------
PROJECT_DESCRIPTION = """
A hospital multi-agent system built with Python and FastAPI.

Architecture:
- FastAPI app exposing REST endpoints (app/api/routes.py) under app/api.
- A set of LLM-backed agents (app/agents/) coordinated by a router agent:
  router_agent, doctor_agent, lab_agent, pharmacy_agent, patient_agent,
  executive_agent. Each agent is a class with a `handle(message, context)`
  method and is built on top of a shared BaseAgent abstraction.
- RAG layer (app/rag/) for ingesting hospital documents (policies, patient
  records, drug references), embedding them, storing vectors, and
  retrieving relevant chunks for agents to use as context.
- SQLAlchemy-based database layer (app/database/) with a session factory
  and engine setup, config driven by app/config.py.
- Multi-step workflows (app/workflows/) that orchestrate multiple agents:
  consultation, admission, discharge.
- Reusable tools (app/tools/) that agents can call: database queries,
  web/document search, PDF generation/parsing, auth helpers.
- Pydantic schemas (app/schemas/) for request/response validation.
- Core cross-cutting concerns (app/core/): settings (pydantic BaseSettings),
  security (JWT/password hashing), logging setup.
- app/config.py centralizes configuration (API keys, DB URL, model names),
  reading from environment variables (.env via python-dotenv / pydantic).
- app/services/ and app/utils/ hold shared business logic and helpers.
- app/prompts/system_prompt.txt is the base system prompt injected into
  every agent.

Conventions:
- Python 3.11+, full type hints, docstrings on every public function/class.
- FastAPI + Pydantic v2 + SQLAlchemy 2.0 style.
- No placeholder "TODO" stubs — write real, working, runnable code.
- Keep each file focused on its single responsibility.
""".strip()

# --------------------------------------------------------------------------
# 2. The file scaffold. Empty string bodies -> code will be generated.
#    Non-empty bodies (if you pre-fill any) are left untouched unless
#    --force is passed.
# --------------------------------------------------------------------------
FILES = {
    "app/config.py": "",
    "app/api/__init__.py": "",
    "app/api/routes.py": "",
    "app/agents/__init__.py": "",
    "app/agents/router_agent.py": "",
    "app/agents/doctor_agent.py": "",
    "app/agents/lab_agent.py": "",
    "app/agents/pharmacy_agent.py": "",
    "app/agents/patient_agent.py": "",
    "app/agents/executive_agent.py": "",
    "app/rag/__init__.py": "",
    "app/rag/ingest.py": "",
    "app/rag/retriever.py": "",
    "app/rag/vector_store.py": "",
    "app/rag/embeddings.py": "",
    "app/models/__init__.py": "",
    "app/database/__init__.py": "",
    "app/database/db.py": "",
    "app/database/session.py": "",
    "app/workflows/__init__.py": "",
    "app/workflows/consultation.py": "",
    "app/workflows/admission.py": "",
    "app/workflows/discharge.py": "",
    "app/tools/__init__.py": "",
    "app/tools/database.py": "",
    "app/tools/search.py": "",
    "app/tools/pdf.py": "",
    "app/tools/auth.py": "",
    "app/prompts/__init__.py": "",
    "app/prompts/system_prompt.txt": "",
    "app/schemas/__init__.py": "",
    "app/core/__init__.py": "",
    "app/core/security.py": "",
    "app/core/logging.py": "",
    "app/core/settings.py": "",
    "app/services/__init__.py": "",
    "app/utils/__init__.py": "",
    "tests/__init__.py": "",
    ".env": "",
}

# --------------------------------------------------------------------------
# 3. Generation order. Files not listed here are generated last, in the
#    order they appear in FILES.
# --------------------------------------------------------------------------
ORDER = [
    "app/core/settings.py",
    "app/core/logging.py",
    "app/core/security.py",
    "app/core/__init__.py",
    "app/config.py",
    "app/schemas/__init__.py",
    "app/models/__init__.py",
    "app/database/db.py",
    "app/database/session.py",
    "app/database/__init__.py",
    "app/prompts/system_prompt.txt",
    "app/prompts/__init__.py",
    "app/rag/embeddings.py",
    "app/rag/vector_store.py",
    "app/rag/retriever.py",
    "app/rag/ingest.py",
    "app/rag/__init__.py",
    "app/tools/database.py",
    "app/tools/search.py",
    "app/tools/pdf.py",
    "app/tools/auth.py",
    "app/tools/__init__.py",
    "app/utils/__init__.py",
    "app/services/__init__.py",
    "app/agents/router_agent.py",
    "app/agents/doctor_agent.py",
    "app/agents/lab_agent.py",
    "app/agents/pharmacy_agent.py",
    "app/agents/patient_agent.py",
    "app/agents/executive_agent.py",
    "app/agents/__init__.py",
    "app/workflows/consultation.py",
    "app/workflows/admission.py",
    "app/workflows/discharge.py",
    "app/workflows/__init__.py",
    "app/api/routes.py",
    "app/api/__init__.py",
    "tests/__init__.py",
    ".env",
]

# Trivial files that don't need an LLM call at all.
TRIVIAL = {
    "": ["__init__.py's that are truly empty are still generated below "
         "with a short docstring so they're not skipped for no reason"],
}
INIT_FILES = {p for p in FILES if p.endswith("__init__.py")}

CODE_FENCE_RE = re.compile(r"^```[a-zA-Z]*\n|\n```$", re.MULTILINE)


def clean_response(text: str) -> str:
    """Strip leading/trailing markdown code fences from a model response."""
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\n", "", text)
    text = re.sub(r"\n```$", "", text)
    return text.strip() + "\n"


def build_prompt(path: str, context_files: dict) -> str:
    is_text = path.endswith(".txt")
    is_env = path == ".env"

    context_block = ""
    if context_files:
        parts = []
        for p, content in context_files.items():
            if content.strip():
                parts.append(f"--- {p} ---\n{content.strip()}")
        if parts:
            context_block = (
                "\n\nHere is the code already generated for other files in "
                "this project, for consistency (import from these exactly "
                "as defined, don't invent different names):\n\n"
                + "\n\n".join(parts)
            )

    if is_env:
        instructions = (
            "Generate a realistic `.env` file listing every environment "
            "variable this project would need (API keys, DB URL, model "
            "names, secret keys), each with a placeholder value like "
            "CHANGE_ME. One VAR=value per line. No comments needed beyond "
            "a short # header per section."
        )
    elif is_text:
        instructions = (
            "Generate the plain-text content for this file only (a system "
            "prompt for the agents). No markdown, no code fences, no "
            "explanations — just the raw text content."
        )
    else:
        instructions = (
            "Generate complete, working Python code for this file only. "
            "Full type hints and docstrings. No markdown fences, no "
            "explanation before or after — output ONLY the raw file "
            "contents."
        )

    return f"""{PROJECT_DESCRIPTION}

You are generating the file: `{path}`

{instructions}
{context_block}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemini-2.5-pro",
                         help="Gemini model name (default: gemini-2.5-pro)")
    parser.add_argument("--sleep", type=float, default=1.5,
                         help="Seconds to wait between API calls")
    parser.add_argument("--out", default=".",
                         help="Root output directory (default: current dir)")
    parser.add_argument("--only", nargs="*", default=None,
                         help="Only generate these specific file paths")
    parser.add_argument("--force", action="store_true",
                         help="Regenerate even if the file already has content")
    parser.add_argument("--dry-run", action="store_true",
                         help="Print prompts instead of calling Gemini")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key and not args.dry_run:
        sys.exit("Set GEMINI_API_KEY in your environment first.")

    if not args.dry_run:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(args.model)

    root = Path(args.out)
    targets = args.only if args.only else ORDER
    # include any files present in FILES but missing from ORDER
    for p in FILES:
        if p not in targets and p not in ORDER:
            targets.append(p)

    generated_context = {}  # path -> generated content, used as context

    for path in targets:
        if path not in FILES:
            print(f"[skip] {path} not in scaffold")
            continue

        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)

        if dest.exists() and dest.stat().st_size > 0 and not args.force:
            print(f"[skip] {path} already has content (use --force to overwrite)")
            generated_context[path] = dest.read_text(encoding="utf-8")
            continue

        # __init__.py files: keep them minimal instead of burning an API call
        if path.endswith("__init__.py"):
            content = f'"""{Path(path).parent.name} package."""\n'
            dest.write_text(content, encoding="utf-8")
            generated_context[path] = content
            print(f"[init]  {path}")
            continue

        prompt = build_prompt(path, generated_context)

        if args.dry_run:
            print(f"\n===== PROMPT for {path} =====\n{prompt}\n")
            continue

        print(f"[gen]   {path} ...", end=" ", flush=True)
        try:
            response = model.generate_content(prompt)
            content = clean_response(response.text)
        except Exception as e:
            print(f"FAILED ({e})")
            continue

        dest.write_text(content, encoding="utf-8")
        generated_context[path] = content
        print("done")

        time.sleep(args.sleep)

    print("\nAll requested files processed.")


if __name__ == "__main__":
    main()
