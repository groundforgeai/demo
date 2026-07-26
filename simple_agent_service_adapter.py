"""Minimal LangChain Agent with explicit GroundForge Channel adapters."""

import logging
import os
from typing import Any

from langchain.agents import create_agent
from langchain.tools import tool
from groundforge_langchain import init as init_groundforge


logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)


@tool
def get_weather(city: str) -> str:
    """Return a small demo weather response for a city."""
    return f"The demo weather for {city} is sunny and 22 C."


agent = create_agent(
    model=os.getenv("LANGCHAIN_MODEL", "openai:gpt-4.1-mini"),
    tools=[get_weather],
    system_prompt="You are a concise service assistant.",
)


def channel_input(job: dict[str, Any]) -> dict[str, Any]:
    """Translate a GroundForge Channel job to create_agent message state."""
    text = str(job.get("input") or "").strip()
    if not text:
        raise ValueError("GroundForge Channel job input is empty")
    return {"messages": [{"role": "user", "content": text}]}


def channel_output(result: Any) -> dict[str, Any]:
    """Translate create_agent output to the GroundForge Channel response."""
    messages = result.get("messages") if isinstance(result, dict) else None
    final_message = messages[-1] if isinstance(messages, (list, tuple)) and messages else None
    content = getattr(final_message, "content", None)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("LangChain Agent did not return a final assistant message")
    return {"text": content.strip()}


serve = os.getenv("GROUNDFORGE_SERVE", "true").strip().lower() in {"1", "true", "yes", "on"}
if serve:
    print("Starting GroundForge Agent service. Attach a Channel in GroundForge and press Ctrl-C to stop.")

init_groundforge(
    agent=agent,
    endpoint=os.environ["GROUNDFORGE_ENDPOINT"],
    api_key=os.environ["GROUNDFORGE_API_KEY"],
    agent_id=os.environ["GROUNDFORGE_AGENT_ID"],
    execution_mode=os.getenv("GROUNDFORGE_EXECUTION_MODE", "managed_intake"),
    tenant_id=os.environ["GROUNDFORGE_TENANT_ID"],
    workspace_id=os.environ["GROUNDFORGE_WORKSPACE_ID"],
    name="Simple LangChain weather agent with adapters",
    input_adapter=channel_input,
    output_adapter=channel_output,
    # Media is processed before channel_input(), so the adapter receives the
    # transcription/extracted text in job["input"] and metadata in job["media"].
    media={
        "audio": {
            "provider": "openai",
            "model": os.getenv("GROUNDFORGE_AUDIO_MODEL", "gpt-4o-mini-transcribe"),
            "api_key_env": "OPENAI_API_KEY",
        },
        "image": {
            "provider": "openai",
            "model": os.getenv("GROUNDFORGE_IMAGE_MODEL", "gpt-4.1-mini"),
            "api_key_env": "OPENAI_API_KEY",
        },
    },
    serve=serve,
)

if not serve:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "What is the weather in Ottawa?"}]},
    )
    print(result["messages"][-1].content)
