import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
APP_NAME = os.getenv("APP_NAME", "agentic_trader")

# LLM_MODE:
#   auto    (default) use OpenAI when a key is set; fall back to offline mode
#           when no key is set or OpenAI rejects the key.
#   openai  always use OpenAI (errors if the key is missing or invalid).
#   offline never call an LLM; run the tools directly and build a rule-based report.
LLM_MODE = os.getenv("LLM_MODE", "auto").strip().lower()
