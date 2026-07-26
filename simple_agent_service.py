"""Minimal LangChain Agent running as a GroundForge Channel service."""

import logging
import os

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
    name="Simple LangChain weather agent",
    logo_path=os.getenv("GROUNDFORGE_AGENT_LOGO"),
    params={"channelInputMode": "auto"},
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

# Set GROUNDFORGE_SERVE=false to run one direct local query instead.
if not serve:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "What is the weather in Ottawa?"}]},
    )
    print(result["messages"][-1].content)
