import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# --- PROJECT DATA ---
PROJECT_PATH = str(BASE_DIR / "data" / "monai")
DB_DIR = str(BASE_DIR / "data" / "vectorstore" / "project_docs")
OUTPUT_DIR = str(BASE_DIR / "reports")

# --- GITHUB DATA ---
GITHUB_BUGS_PATH = str(BASE_DIR / "data" / "github_bugs.json")

# --- TEMPLATES ---
BUG_FIXES_TEMPLATE = str(BASE_DIR / "templates" / "techdoc" / "62304" / "bug-fixes-documentation-list.md")
REQUIREMENTS_TEMPLATE = str(BASE_DIR / "templates" / "techdoc" / "62304" / "software-requirements-list.md")
SOFTWARE_LIST_TEMPLATE = str(BASE_DIR / "templates" / "qms" / "software_validation" / "software-list.md")

TEMPLATES = {
    "requirements": {
        "path": REQUIREMENTS_TEMPLATE,
        "query_suffix": "software requirements features capabilities dependencies configuration specifications"
    },
    "software-list": {
        "path": SOFTWARE_LIST_TEMPLATE,
        "query_suffix": "development tools testing frameworks build packaging CI continuous integration issue tracking quality management QMS software tools"
    }
}

# --- INGESTION ---
ALLOWED_EXTENSIONS = [".py", ".md", ".txt", ".yaml", ".yml", ".cfg", ".toml"]
EXCLUDE_DIRS = ["tests/", ".github/", "__pycache__/", ".git/", "docs/_build/"]

REPO_OWNER = "Project-MONAI"
REPO_NAME = "monai-deploy-app-sdk"

ABSTENTION_MSG = "I am sorry, but the retrieved documents do not contain sufficient information to answer your question."

def format_source(path: str) -> str:
    """Restituisce solo il nome del file dal path completo."""
    return os.path.basename(path) if path else "unknown"

# --- PARAMETRI CRAG ---
MAX_RETRIES = 1
K_CORRECTIVE = 10
K_BASE = 10

STRIP_SIMILARITY_THRESHOLD = 0.45

# introdotto le librerie necessarie per utilizzare Ollama e comunicare con le sue API

# Definisce i parametri necessari per configurare il modello e il server Ollama
class LLMConfigurationError(ValueError):
    """The selected LLM profile is incomplete or invalid."""


@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    model: str
    structured_mode: str

# Recupera e valida i parametri di Ollama dalle variabili d'ambiente
# Questa funzione recupera e verifica i parametri di configurazione di Ollama,
# permettendoci di cambiare il modello linguistico o l'indirizzo del server senza modificare il codice applicativo
def get_llm_settings(*, judge: bool = False) -> LLMSettings:
    def read(name: str, default: str = "") -> str:
        return os.getenv(name, "").strip() or default

    def selected(name: str, default: str = "") -> str:
        value = read(f"LLM_{name}", default)
        return read(f"LLM_JUDGE_{name}", value) if judge else value

    prefix = "LLM_JUDGE" if judge else "LLM"
    base_url = selected("BASE_URL").rstrip("/")
    try:
        url = urlsplit(base_url)
        valid_url = (
            url.scheme in {"https", "http"} and url.hostname and "@" not in url.netloc
            and (url.port is None or url.port > 0)
            and not url.path and "?" not in base_url and "#" not in base_url
            and not any(character.isspace() for character in base_url)
        )
    except ValueError:
        valid_url = False
    if not valid_url:
        raise LLMConfigurationError(f"{prefix}_BASE_URL must be the HTTP(S) origin of the Ollama server.")

    model = selected("MODEL")
    if not model:
        raise LLMConfigurationError(f"{prefix}_MODEL is required.")

    structured_mode = selected("STRUCTURED_MODE", "json_mode").lower()
    if structured_mode not in {"json_mode", "prompt_json"}:
        raise LLMConfigurationError(f"{prefix}_STRUCTURED_MODE must be json_mode or prompt_json.")

    return LLMSettings(base_url, model, structured_mode)


LLMRole = Literal["grader", "generator", "judge", "rewrite"]
DEFAULT_OUTPUT_BUDGETS = {"grader": 64, "generator": 2048, "judge": 512, "rewrite": 128}

# Definisce i limiti dei token per la generazione delle risposte
# Configura e valida i limiti dei token per le diverse
# operazioni del modello, rispettando i vincoli di generazione
# e della finestra di contesto
@dataclass(frozen=True)
class LLMOutputLimits:
    budget: int
    ceiling: int
    context_window: int | None
# Recupera e valida i limiti di generazione per grader, generator, judge e rewrite
def get_llm_output_limits(settings: LLMSettings, role: LLMRole) -> LLMOutputLimits:
    def read(name: str) -> str:
        return os.getenv(name, "").strip()

    def positive_int(name: str, default: int | None) -> int | None:
        value = read(name)
        if not value:
            return default
        try:
            number = int(value)
            if number > 0:
                return number
        except ValueError:
            pass
        raise LLMConfigurationError(f"{name} must be a positive integer.")

    prefix = "LLM_JUDGE" if role == "judge" else "LLM"
    judge_deployment_override = role == "judge" and (
        settings.base_url != read("LLM_BASE_URL").rstrip("/") or settings.model != read("LLM_MODEL")
    )

    shared_ceiling = 4096 if judge_deployment_override else positive_int("LLM_MAX_OUTPUT_TOKENS", 4096)
    ceiling = positive_int(f"{prefix}_MAX_OUTPUT_TOKENS", shared_ceiling)
    budget = positive_int(f"LLM_{role.upper()}_MAX_TOKENS", DEFAULT_OUTPUT_BUDGETS[role])
    if budget > ceiling:
        raise LLMConfigurationError(f"LLM_{role.upper()}_MAX_TOKENS exceeds {prefix}_MAX_OUTPUT_TOKENS.")

    shared_window = None if judge_deployment_override else positive_int("LLM_CONTEXT_WINDOW", None)
    context_window = positive_int(f"{prefix}_CONTEXT_WINDOW", shared_window)
    if context_window is not None:
        if budget >= context_window:
            raise LLMConfigurationError(f"LLM_{role.upper()}_MAX_TOKENS must be below {prefix}_CONTEXT_WINDOW.")
        ceiling = min(ceiling, context_window - 1)
    return LLMOutputLimits(budget, ceiling, context_window)
