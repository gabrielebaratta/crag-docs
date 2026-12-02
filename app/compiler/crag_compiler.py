from app.template_parser import ParsedTemplate, TemplateSection
from app.recomposer import CompilationStatus, CompiledDocument, CompiledSection, sanitize_content
from app.config import format_source, ABSTENTION_MSG
from app.crag.state import TemplateKind
from app.llm import LLMIncompleteOutputError, LLMRequestError
from app.markdown_table import MarkdownTableError, parse_table

# Sezione fittizia: non parsata dal template, è la tabella completa generata dall'LLM.
CRAG_SECTION_TYPE = "ready_markdown"

def build_query(repo_name: str, template_title: str, query_suffix: str) -> str:
    """
    Costruisce la macro-query per recuperare tutti i chunk rilevanti dal vector store per un dato template.
    """
    return f"{repo_name} {template_title} {query_suffix}"


def process_crag_compliance(
    template: ParsedTemplate, template_fields: list[str], repo_name: str, query_suffix: str,
    *, template_kind: TemplateKind = "requirements",
) -> CompiledDocument:
    """
    Compila il template con approccio single-pass:
    1. Una sola macro-query al CRAG per recuperare tutti i chunk rilevanti
    2. Il grader filtra i documenti rilevanti
    3. Il nodo generate produce l'intera tabella dei requisiti
    """
    print(f"Avvio Compilazione CRAG Single-Pass - {template.title}")

    query = build_query(repo_name, template.title, query_suffix)
    print(f"Query: {query}")

    generation = ""
    context = ""
    sources = []
    attempts = []
    detail = ""

    try:
        from app.crag.graph import build_crag_graph

        app = build_crag_graph()
        result = app.invoke({
            "question": query,
            "template_fields": template_fields,
            "template_kind": template_kind,
        })

        generation = result.get("generation", "")
        context = result.get("context", "")
        attempts = result.get("generation_attempts", [])
        action = result.get("crag_action", "unknown")
        print(f"CRAG Action: {action.upper()}")

        # ESTRAZIONE FONTI: Recupera i doc validati dal grafo
        k_in = result.get("k_in", [])
        k_ex = result.get("k_ex", [])

        seen = set()
        for d in k_in + k_ex:
            raw_source = d.metadata.get("source", "")
            if raw_source:
                normalized = format_source(raw_source)
                if normalized not in seen:
                    seen.add(normalized)
                    sources.append(normalized)

        if (generation or "").strip() == ABSTENTION_MSG:
            status = CompilationStatus.ABSTENTION
            detail = ABSTENTION_MSG
        else:
            generation = sanitize_content(generation or "")
            parse_table(generation, template_fields)
            status = CompilationStatus.SUCCESS
    except (LLMIncompleteOutputError, MarkdownTableError) as error:
        if isinstance(error, LLMIncompleteOutputError):
            attempts = error.attempts
        status = CompilationStatus.INCOMPLETE
        detail = str(error)
    except Exception as error:
        if isinstance(error, LLMRequestError):
            attempts = error.attempts
        status = CompilationStatus.ERROR
        detail = str(error)

    # Usa il titolo della sezione target, non il titolo del documento
    target = template.target_table_section
    section_title = target.title if target else template.title

    section = TemplateSection(
        title = section_title,
        level = 2,
        content = "",
        section_type = CRAG_SECTION_TYPE
    )

    return CompiledDocument(
        template = template,
        sections = [CompiledSection(
            section = section,
            generated_content = generation if status == CompilationStatus.SUCCESS else "",
            status = status,
            sources = sources,
            context = context,
            detail = detail,
            generation_attempts = attempts,
        )]
    )
