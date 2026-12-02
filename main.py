import sys
from app.config import BUG_FIXES_TEMPLATE, GITHUB_BUGS_PATH, OUTPUT_DIR, REPO_NAME, TEMPLATES
from app.template_parser import parse_template, extract_template_fields
from app.recomposer import CompilationStatus, CompiledDocument, recompose_document, save_document, get_output_path


def publish_report(document: CompiledDocument, *, transposed: bool = False) -> int:
    for section in document.sections:
        for attempt in section.generation_attempts:
            print(
                f"  {section.section.title} [{attempt['role']}]: "
                f"finish_reason={attempt['finish_reason'] or 'non disponibile'}, "
                f"budget={attempt['output_budget']}, input={attempt['input_tokens']}, "
                f"output={attempt['output_tokens']}"
            )
        if section.status != CompilationStatus.SUCCESS:
            print(f"  {section.section.title} [{section.status}]: {section.detail}")

    if document.status != CompilationStatus.SUCCESS:
        print(f"Compilazione senza report nuovo ({document.status}).")
        return 2 if document.status == CompilationStatus.ABSTENTION else 1

    print("\nGenerazione report Markdown finale in corso...")
    try:
        markdown = recompose_document(document, transposed=transposed)
        save_document(markdown, get_output_path(document.template, OUTPUT_DIR))
    except OSError as error:
        print(f"Errore tecnico durante il salvataggio: {error}")
        return 1
    print("\nCompilazione completata con successo!")
    return 0


def run_bug_fixes() -> int:
    from app.retriever.github_fetcher import load_bugs
    from app.compiler.direct_compiler import process_structured_compliance

    print("Bug Fixes (Dati Strutturati)")

    template = parse_template(BUG_FIXES_TEMPLATE)
    template_fields = extract_template_fields(template)

    if not template_fields:
        print("Errore: Nessun campo estratto dal template.")
        return 1

    raw_bugs = load_bugs(GITHUB_BUGS_PATH)[:7]
    if not raw_bugs:
        return 1

    compiled_document = process_structured_compliance(template, template_fields, raw_bugs)

    return publish_report(compiled_document, transposed=True)


def run_crag(command) -> int:
    from app.compiler.crag_compiler import process_crag_compliance

    config = TEMPLATES[command]
    template = parse_template(config["path"])
    template_fields = extract_template_fields(template)

    if not template_fields:
        print("Errore: Nessun campo estratto dal template.")
        return 1

    compiled_document = process_crag_compliance(
        template, template_fields,
        repo_name = REPO_NAME,
        query_suffix = config["query_suffix"],
        template_kind = command,
    )

    return publish_report(compiled_document)

def main() -> int:
    print("TEMPLATE COMPILER")

    if len(sys.argv) < 2:
        print("Seleziona il caso:")
        print("  1 - Bug Fixes")
        print("  2 - Software Requirements")
        print("  3 - Software List")
        command = input("Scelta: ").strip()
        command = {"1": "bugs", "2": "requirements", "3": "software-list"}.get(command, command)
    else:
        command = sys.argv[1]

    if command == "bugs":
        return run_bug_fixes()
    if command in TEMPLATES:
        return run_crag(command)
    print(f"Comando non riconosciuto: '{command}'")
    return 1


if __name__ == "__main__":
    sys.exit(main())
