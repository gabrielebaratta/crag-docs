from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
# Importa il client Ollama condiviso e la gestione delle risposte strutturate
from app.llm import llm as llm
from app.llm import structured_output

# --- GRADER ---
class Grade(BaseModel):
    """Score for relevance check."""
    model_config = ConfigDict(extra="forbid")

    score: Literal["correct", "ambiguous", "incorrect"] = Field(
        description = """Relevance classification: 'correct' (explicit answer), 'ambiguous' (needs refinement),
         or 'incorrect' (irrelevant)."""
    )
# Configura il grader per utilizzare Ollama con la validazione delle risposte JSON
llm_grader = structured_output(Grade, retry_invalid_json=True)
