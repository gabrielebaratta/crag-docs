import json
import logging
from functools import lru_cache
from time import sleep
from typing import Literal, TypeVar

import httpx
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, convert_to_messages
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_ollama import ChatOllama
from ollama import ResponseError
from pydantic import BaseModel

from app.config import LLMRole, LLMSettings, get_llm_output_limits, get_llm_settings

logger = logging.getLogger(__name__)


class LLMRequestError(RuntimeError):
    """An LLM API request failed."""

    def __init__(self, message: str):
        super().__init__(message)
        self.attempts: list[dict] = []


class LLMIncompleteOutputError(ValueError):
    """The model did not return a usable completion."""

    def __init__(self, message: str, attempts: list[dict]):
        super().__init__(message)
        self.attempts = attempts


class LLMStructuredOutputError(LLMIncompleteOutputError):
    """The model did not return a complete, valid structured response."""

# Crea il client per comunicare con le API di Ollama tramite LangChain
@lru_cache(maxsize=4)
def _create_client(settings: LLMSettings) -> ChatOllama:
    return ChatOllama(
        model=settings.model,
        base_url=settings.base_url,
        reasoning=False,
        client_kwargs={"timeout": httpx.Timeout(300.0, connect=5.0)},
    )

# Invia le richieste a Ollama e gestisce eventuali errori temporanei
# di comunicazione attraverso un numero limitato di tentativi
def _invoke_client(
    settings: LLMSettings, messages: LanguageModelInput, config: RunnableConfig,
    *, options: dict[str, int], output_format: Literal["json"] | None,
) -> AIMessage:
    client = _create_client(settings)
    for retry_delay in (0.0, 0.5, 1.0):
        if retry_delay:
            sleep(retry_delay)
        try:
            return client.invoke(messages, config=config, stream=False, options=options, format=output_format)
        except ResponseError as exc:
            status = exc.status_code
            if status in {408, 409, 429} or 500 <= status < 600:
                reason = f"HTTP {status}"
            elif status > 0:
                raise LLMRequestError(f"LLM API request failed (HTTP {status}).") from None
            else:
                raise LLMRequestError("LLM API request failed (Ollama response error).") from None
        except (ConnectionError, httpx.TransportError) as exc:
            reason = type(exc).__name__
        except (ValueError, httpx.RequestError):
            raise LLMRequestError("LLM API request failed (invalid Ollama response).") from None
    raise LLMRequestError(f"LLM API request failed ({reason}).")

# Ho introdotto una gestione dei token e dei controlli sulle risposte generate da Llama,
# per evitare che eventuali risposte incomplete vengano utilizzate nella generazione della documentazione
def _complete(
    settings: LLMSettings, messages: LanguageModelInput, config: RunnableConfig, role: LLMRole,
    *, retry_on_length: bool = True, output_format: Literal["json"] | None = None,
) -> AIMessage:
    limits = get_llm_output_limits(settings, role)
    budget = limits.budget
    attempts = []

    max_attempts = 2 if retry_on_length else 1
    for attempt in range(max_attempts):
        options = {"temperature": 0, "num_predict": budget}
        if limits.context_window is not None:
            options["num_ctx"] = limits.context_window
        try:
            response = _invoke_client(settings, messages, config, options=options, output_format=output_format)
        except LLMRequestError as exc:
            exc.attempts = attempts
            raise

        metadata = response.response_metadata
        finish_reason = metadata.get("done_reason")
        usage = response.usage_metadata or {}
        input_tokens = usage.get("input_tokens", metadata.get("prompt_eval_count"))
        output_tokens = usage.get("output_tokens", metadata.get("eval_count"))

        attempts.append({
            "role": role,
            "finish_reason": finish_reason,
            "output_budget": budget,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": usage.get("total_tokens"),
        })
        logger.debug("LLM %s completion: %s", role, attempts[-1])

        if metadata.get("done") is not True or response.tool_calls or finish_reason not in {None, "stop", "length"}:
            raise LLMIncompleteOutputError("Risposta del modello non utilizzabile.", attempts)
        if finish_reason != "length":
            metadata["finish_reason"] = finish_reason
            metadata["completion_attempts"] = attempts
            return response

        ceiling = limits.ceiling
        if limits.context_window is not None and input_tokens is not None:
            ceiling = min(ceiling, limits.context_window - input_tokens)
        increased_budget = min(2 * budget, ceiling)
        if attempt == max_attempts - 1 or increased_budget <= budget:
            break
        budget = increased_budget

    raise LLMIncompleteOutputError("Risposta del modello troncata per limite di token.", attempts)


def _text_completion(
    messages: LanguageModelInput, config: RunnableConfig, role: LLMRole, *, retry_on_length: bool = True
) -> AIMessage:
    response = _complete(get_llm_settings(), messages, config, role, retry_on_length=retry_on_length)
    if not response.text.strip():
        raise LLMIncompleteOutputError(
            "Risposta del modello vuota.", response.response_metadata["completion_attempts"],
        )
    return response


def _invoke_text(
    messages: LanguageModelInput, config: RunnableConfig, *, retry_on_length: bool = True
) -> AIMessage:
    return _text_completion(messages, config, "generator", retry_on_length=retry_on_length)


def _rewrite_text(messages: LanguageModelInput, config: RunnableConfig) -> AIMessage:
    return _text_completion(messages, config, "rewrite")


llm = RunnableLambda(_invoke_text)
rewrite_llm = RunnableLambda(_rewrite_text)

Schema = TypeVar("Schema", bound=BaseModel)


def _unique_json_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON fields.")
    return fields

# Valida le risposte JSON di Ollama verificando che rispettino
# la struttura richiesta dal sistema CRAG.
def structured_output(
    schema: type[Schema], *, judge: bool = False, retry_invalid_json: bool = False,
) -> Runnable[list[tuple[str, str]], Schema]:
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    instructions = f"Return only a JSON object matching this schema. Do not use Markdown.\n{schema_json}"
    correction = (
        "The previous output was invalid. Re-evaluate the same input and return exactly one JSON object "
        "matching the schema. Use the required keys and their allowed values, with no extra text."
    )

    def invoke(messages: list[tuple[str, str]], config: RunnableConfig) -> Schema:
        settings = get_llm_settings(judge=judge)
        # The grader has a system message and the judges use a single user message.
        # Extend the final user message so both keep the same role sequence.
        role, prompt = messages[-1]
        user_message = f"{prompt}\n\n{instructions}"
        output_format = "json" if settings.structured_mode == "json_mode" else None
        attempts = []
        while True:
            request = convert_to_messages([*messages[:-1], (role, user_message)])
            try:
                response = _complete(
                    settings, request, config, "judge" if judge else "grader",
                    retry_on_length=not attempts, output_format=output_format,
                )
            except LLMIncompleteOutputError as exc:
                raise LLMStructuredOutputError(
                    f"Incomplete or refused response for {schema.__name__}.", attempts + exc.attempts,
                ) from None
            except LLMRequestError as exc:
                exc.attempts = attempts + exc.attempts
                raise

            attempts.extend(response.response_metadata["completion_attempts"])
            try:
                if retry_invalid_json:
                    data = json.loads(response.text, object_pairs_hook=_unique_json_fields)
                    return schema.model_validate(data, strict=True, extra="forbid")
                return schema.model_validate_json(response.text, strict=True, extra="forbid")
            except ValueError:
                attempts[-1]["invalid_json_or_schema"] = True
                logger.debug("LLM %s response failed JSON or schema validation.", schema.__name__)
                # The JSON correction and the length retry share one extra completion.
                if not retry_invalid_json or len(attempts) >= 2:
                    raise LLMStructuredOutputError(
                        f"Invalid JSON response for {schema.__name__}.", attempts,
                    ) from None
                user_message = f"{user_message}\n\n{correction}"

    return RunnableLambda(invoke)
