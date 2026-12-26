"""The agent: an Agno Agent built from a harness folder, talking to the mock backend.

The LLM comes from harness/config.json ("provider": groq by default, anthropic, or local:
any OpenAI-compatible server), so switching models is a harness change. An eval can also
switch for one run with with_model(), without editing the file.

Agno runs the tool loop. We keep three things in our own hands:
  1. The harness: Agno gets our system prompt verbatim (`system_message`) and our
     tool definitions from tools.json (wrapped as Agno `Function`s), so the
     harness folder stays the single source of truth.
  2. The trace: after each turn we turn Agno's RunOutput into our simple trace
     format, so evals and the future outer loop don't depend on Agno internals.
  3. The action log: tools still execute in our backend, which logs actions.

Agno features that would add hidden text to the prompt (agentic memory,
learning, extra instructions, datetime injection) are left OFF on purpose.
"""

import os
import time
import uuid
from dataclasses import replace

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.models.base import Model
from agno.tools.function import Function

from .backend import StoreBackend
from .harness import Harness

FALLBACK_BETA = "server-side-fallback-2026-07-01"
LOCAL_URL = "http://127.0.0.1:8099/v1"
LOCAL_TEMPERATURE = 0.7   # fixed, so two harnesses are compared under the same sampling
LOCAL_TIMEOUT = 900       # seconds; a small CPU server can take minutes per reply


def provider_name(harness: Harness) -> str:
    return harness.config.get("provider", "groq")


def local_url() -> str:
    return os.environ.get("LOCAL_LLM_URL") or LOCAL_URL


def model_name(harness: Harness) -> str:
    """The model that will really be requested: what build_model uses and evals record.

    For the local provider: an explicit with_model() name, else LOCAL_LLM_MODEL, else config.
    """
    cfg = harness.config
    if provider_name(harness) == "local":
        return cfg.get("local_model") or os.environ.get("LOCAL_LLM_MODEL") or cfg["model"]
    return cfg["model"]


def with_model(harness: Harness, provider: str | None = None, model: str | None = None) -> Harness:
    """A copy of the harness on another provider/model, in memory only."""
    cfg = dict(harness.config)
    if provider:
        cfg["provider"] = provider
    if model:
        cfg["model"] = cfg["local_model"] = model
    return replace(harness, config=cfg)


def build_model(harness: Harness, **client_overrides) -> Model:
    """Build the LLM from harness/config.json. "provider" picks the backend:

    groq       (default) Groq's free tier, key from GROQ_API_KEY
    anthropic  Claude, key from ANTHROPIC_API_KEY (or `ant auth login`)
    local      OpenAI-compatible server at LOCAL_LLM_URL, no key
    """
    cfg = harness.config
    provider = cfg.get("provider", "groq")
    if provider == "groq":
        from agno.models.groq import Groq

        # max_retries: the Groq client waits and retries on 429 rate-limit errors,
        # honouring Groq's retry-after header. The free tier hits 429s often.
        kwargs = dict(id=cfg["model"], max_tokens=cfg.get("max_tokens", 8192), max_retries=8)
        if cfg.get("reasoning_effort"):
            # gpt-oss models think before answering; low | medium | high
            kwargs["request_params"] = {"reasoning_effort": cfg["reasoning_effort"]}
        if cfg.get("temperature") is not None:
            kwargs["temperature"] = cfg["temperature"]
        kwargs.update(client_overrides)
        return Groq(**kwargs)

    if provider == "anthropic":
        from agno.models.anthropic import Claude

        kwargs = dict(
            id=cfg["model"],
            max_tokens=cfg.get("max_tokens", 16000),
            output_config={"effort": cfg.get("effort", "medium")},
        )
        if cfg.get("fallbacks"):
            # On a safety-classifier refusal, the API retries on a fallback model in the same call.
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["request_params"] = {"fallbacks": cfg["fallbacks"]}
        kwargs.update(client_overrides)
        return Claude(**kwargs)

    if provider == "local":
        from agno.models.openai.like import OpenAILike

        temperature = cfg.get("temperature")
        kwargs = dict(
            id=model_name(harness),
            base_url=local_url(),
            api_key="not-needed",   # never send a real key to whatever listens there
            max_tokens=cfg.get("max_tokens", 8192),
            temperature=LOCAL_TEMPERATURE if temperature is None else temperature,
            timeout=LOCAL_TIMEOUT,
            max_retries=2,
        )
        if cfg.get("reasoning_effort"):
            # how llama.cpp passes the effort to the gpt-oss chat template
            kwargs["extra_body"] = {"chat_template_kwargs": {"reasoning_effort": cfg["reasoning_effort"]}}
        kwargs.update(client_overrides)   # e.g. seed=
        return OpenAILike(**kwargs)

    raise ValueError(f"Unknown provider '{provider}' in config.json (use 'groq', 'anthropic' or 'local').")


def build_tools(harness: Harness, backend: StoreBackend) -> list[Function]:
    """Wrap each tools.json entry as an Agno Function that calls our backend."""
    functions = []
    for t in harness.active_tools():
        def run(_name=t["name"], **kwargs):
            output, is_error = backend.call(_name, kwargs)
            return output  # errors come back as {"error": ...} JSON the model can read
        functions.append(Function(
            name=t["name"],
            description=t["description"],
            parameters=t["input_schema"],
            strict=t.get("strict", True),
            entrypoint=run,
            skip_entrypoint_processing=True,  # use our schema as-is, don't infer from the Python signature
        ))
    return functions


def build_agent(harness: Harness, backend: StoreBackend, model: Model | None = None) -> Agent:
    return Agent(
        name=f"kestrel-support ({harness.name})",
        model=model or build_model(harness),
        system_message=harness.render_system(),   # verbatim: no Agno-added instructions
        tools=build_tools(harness, backend),
        tool_call_limit=harness.config.get("max_tool_rounds", 12),
        db=InMemoryDb(),                           # holds this conversation's history
        add_history_to_context=True,
        num_history_runs=100,                      # keep the whole conversation
        telemetry=False,
    )


class ModelRunError(RuntimeError):
    """The model call failed (rate limit, API error). The turn has no real agent output."""


class SupportSession:
    """One customer conversation. Same interface the evals use: send(), trace, actions, usage."""

    def __init__(self, harness: Harness, backend: StoreBackend | None = None, model: Model | None = None):
        self.harness = harness
        self.backend = backend or StoreBackend()
        self.agent = build_agent(harness, self.backend, model)
        self.session_id = f"sess-{uuid.uuid4().hex[:8]}"
        self.trace: list[dict] = []
        self.runs = []  # raw Agno RunOutputs, for digging deeper
        self.usage = {"input_tokens": 0, "output_tokens": 0, "runs": 0}

    @property
    def actions(self):
        return self.backend.actions

    def send(self, user_text: str) -> str:
        self.trace.append({"type": "user", "text": user_text})
        t0 = time.time()
        run = self.agent.run(user_text, session_id=self.session_id)
        self.runs.append(run)

        for tool in run.tools or []:
            self.trace.append({
                "type": "tool_call", "name": tool.tool_name, "input": tool.tool_args or {},
                "output": tool.result, "is_error": bool(tool.tool_call_error) or '"error"' in (tool.result or "")[:20],
            })
        all_text = run.content if isinstance(run.content, str) else str(run.content or "")
        # Agno joins text from every step ("Let me check.It is..."); show the customer the final message.
        finals = [m for m in (run.messages or []) if m.role == "assistant" and isinstance(m.content, str) and m.content.strip()]
        reply = finals[-1].content if finals else all_text
        failed = getattr(run, "status", None) is not None and str(run.status).lower().endswith("error")
        if failed:
            self.trace.append({"type": "warning", "text": f"run status {run.status}"})
        self.trace.append({"type": "assistant", "text": all_text, "latency_s": round(time.time() - t0, 2)})

        if run.metrics:
            self.usage["input_tokens"] += run.metrics.input_tokens or 0
            self.usage["output_tokens"] += run.metrics.output_tokens or 0
        self.usage["runs"] += 1
        if failed:
            # Agno reports API failures (e.g. a Groq 429) as an errored run whose content is the error
            # text, not as an exception. Raise so evals record an error instead of scoring the empty turn.
            raise ModelRunError(all_text.strip() or f"run status {run.status}")
        return reply
