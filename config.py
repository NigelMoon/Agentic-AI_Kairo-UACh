import os

from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_URL = os.getenv("OPENROUTER_URL")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL")
OPENROUTER_D_MODEL = os.getenv("OPENROUTER_D_MODEL")

#-------------------------------------------

SCOPE_THRESHOLD= os.getenv("SCOPE_THRESHOLD")