import os

from dotenv import load_dotenv

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

DOCS_DIR = BASE_DIR / "docs"
DATA_DIR = BASE_DIR.parent / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_URL = os.getenv("OPENROUTER_URL")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL")
OPENROUTER_D_MODEL = os.getenv("OPENROUTER_D_MODEL")

#-------------------------------------------

SCOPE_THRESHOLD= os.getenv("SCOPE_THRESHOLD")