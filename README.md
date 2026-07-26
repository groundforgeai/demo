python3 -m venv .venv
source .venv/bin/activate
python -m pip install groundforge_langchain-0.1.1-py3-none-any.whl
python -m pip install --upgrade pip
python -m pip install --upgrade langchain langchain-openai

export GROUNDFORGE_ENDPOINT="https://platform.groundforge.ai"
export GROUNDFORGE_API_KEY="service_account_credential"
export GROUNDFORGE_AGENT_ID="simple_agent"
export GROUNDFORGE_TENANT_ID="acme"
export GROUNDFORGE_WORKSPACE_ID="support"

python simple_agent_service.py
