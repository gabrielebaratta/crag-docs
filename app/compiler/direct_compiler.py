from app.crag.llm import llm
from app.crag.prompts import bug_generate_prompt
from app.config import ABSTENTION_MSG
from app.llm import LLMIncompleteOutputError, LLMRequestError
from app.markdown_table import MarkdownTableError, bug_field_label, validate_field_value_table
from app.template_parser import ParsedTemplate, TemplateSection
from app.recomposer import CompilationStatus, CompiledDocument, CompiledSection, sanitize_content
from app.retriever.github_fetcher import format_bug_as_context, RECORD_ID_KEYS, RECORD_TITLE_KEYS, RECORD_URL_KEYS


BUG_TABLE_REPAIR = (
    "The previous table failed validation. Regenerate the full Field | Value table from the same context. "
    "Copy every required label exactly once and use N/A for unsupported values."
)


def extract_record_meta(record: dict, index: int) -> tuple[str, str, str]:
    """
    Estrae ID, titolo e URL da un record generico.

    Cerca le chiavi in ordine di priorità (RECORD_*_KEYS).
    """
    record_id = next(
        (record[k] for k in RECORD_ID_KEYS if k in record),
        f"Record-{index}"
    )
    record_title = next(
        (record[k] for k in RECORD_TITLE_KEYS if k in record),
        "Untitled"
    )
    source_url = next(
        (record[k] for k in RECORD_URL_KEYS if k in record),
        "unknown"
    )
    return record_id, record_title, source_url


def process_structured_compliance(template: ParsedTemplate, template_fields: list[str], data_records: list[dict]) -> CompiledDocument:
    """
    Compila il template elaborando direttamente una lista di record strutturati.

    Per ogni record:
    - formatta il contesto con format_bug_as_context()
    - invoca l'LLM per generare una tabella | Field | Value |

    Il documento restituito viene poi passato a recompose_document(..., transposed=True)
    per produrre la tabella finale con bug sulle righe e campi sulle colonne.
    """
    print(f"Avvio Compilazione Automatica ({len(data_records)} record)")

    compiled_sections = []
    fields_list_str = "\n".join(f"- {bug_field_label(field)}" for field in template_fields)
    chain = bug_generate_prompt | llm
    repair_chain = bug_generate_prompt | llm.bind(retry_on_length=False)

    for i, record in enumerate(data_records):
        record_id, record_title, source_url = extract_record_meta(record, i)
        print(f"[{i + 1}/{len(data_records)}] Generazione scheda per {record_id}...")

        # Sezione fittizia: rappresenta un singolo record nel documento finale
        record_section = TemplateSection(
            title = f"{record_id} - {record_title}",
            level = 2,
            content = "",
            section_type = "table"
        )

        context_str = format_bug_as_context(record)

        generation = ""
        attempts = []
        detail = ""
        try:
            for repair in (False, True):
                response = (repair_chain if repair else chain).invoke({
                    "template_fields": fields_list_str,
                    "field_count": len(template_fields),
                    "context": context_str,
                    "repair_instruction": BUG_TABLE_REPAIR if repair else "",
                })
                attempts.extend(response.response_metadata["completion_attempts"])
                if response.text.strip() == ABSTENTION_MSG:
                    status = CompilationStatus.ABSTENTION
                    detail = ABSTENTION_MSG
                    break
                try:
                    generation = validate_field_value_table(sanitize_content(response.text), template_fields)
                except MarkdownTableError as error:
                    attempts[-1]["table_validation_error"] = str(error)
                    if len(attempts) >= 2:
                        raise
                    print(f"  {record_id}: {error} Nuovo tentativo per questo record.")
                    continue
                status = CompilationStatus.SUCCESS
                break
        except (LLMIncompleteOutputError, MarkdownTableError) as error:
            if isinstance(error, LLMIncompleteOutputError):
                attempts.extend(error.attempts)
            status = CompilationStatus.INCOMPLETE
            detail = str(error)
        except Exception as error:
            if isinstance(error, LLMRequestError):
                attempts.extend(error.attempts)
            status = CompilationStatus.ERROR
            detail = str(error)

        compiled_sections.append(CompiledSection(
            section = record_section,
            generated_content = generation if status == CompilationStatus.SUCCESS else "",
            status = status,
            sources = [source_url],
            detail = detail,
            generation_attempts = attempts,
        ))

    return CompiledDocument(template = template, sections = compiled_sections)
