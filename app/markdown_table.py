import re
from collections import Counter


class MarkdownTableError(ValueError):
    """La risposta non rispetta lo schema della tabella richiesta."""


def _split_row(line: str) -> list[str]:
    line = line.strip()
    # Consume each escape first. A pipe after two backslashes is a delimiter,
    # whereas a pipe after one backslash stays in its cell.
    delimiters = [match.start() for match in re.finditer(r"\\.|[|]", line) if match.group() == "|"]
    if not delimiters:
        raise MarkdownTableError("Attesa una riga di tabella Markdown.")
    boundaries = [-1, *delimiters, len(line)]
    cells = [line[start + 1:end].strip() for start, end in zip(boundaries, boundaries[1:])]
    first = 1 if delimiters[0] == 0 else 0
    last = -1 if delimiters[-1] == len(line) - 1 else len(cells)
    return cells[first:last]


def parse_table(markdown: str, headers: list[str]) -> list[list[str]]:
    lines = markdown.strip().splitlines()
    if len(lines) < 3:
        raise MarkdownTableError("Attesa una tabella con intestazione, separatore e almeno una riga dati.")
    if _split_row(lines[0]) != headers:
        raise MarkdownTableError("Intestazioni diverse da quelle del template o in ordine errato.")
    separator = _split_row(lines[1])
    if len(separator) != len(headers) or any(not re.fullmatch(r":?-+:?", cell) for cell in separator):
        raise MarkdownTableError("Separatore Markdown incoerente con le intestazioni.")

    rows = []
    for index, line in enumerate(lines[2:], start=1):
        cells = _split_row(line)
        if len(cells) != len(headers) or not all(cells):
            raise MarkdownTableError(f"Riga dati {index} incompleta. Attese {len(headers)} celle valorizzate.")
        rows.append(cells)
    return rows


def bug_field_label(field: str) -> str:
    # The two ticket/test fields in OpenRegulatory include italic examples after a line break.
    return re.sub(r"<br\s*/?>\s*\*\([^()]*\)\*\s*$", "", field, flags=re.IGNORECASE).strip()


def _label_key(label: str) -> str:
    label = label.strip()
    for marker in ("**", "__", "*", "_", "`"):
        if len(label) > 2 * len(marker) and label.startswith(marker) and label.endswith(marker):
            label = label[len(marker):-len(marker)].strip()
            break
    label = re.sub(r"<br\s*/?>", " ", label, flags=re.IGNORECASE)
    label = re.sub(r"\s+\*\(([^()]*)\)\*$", r" (\1)", label)
    return " ".join(label.split()).casefold()


def validate_field_value_table(markdown: str, fields: list[str]) -> str:
    """Validate Bug Fixes fields and render their canonical names in template order."""
    markdown = markdown.strip()
    fence = "```"
    fenced = re.fullmatch(fr"{fence}(?:markdown|md)?[ \t]*\n(.*)\n{fence}", markdown, re.IGNORECASE | re.DOTALL)
    if fenced:
        markdown = fenced.group(1).strip()

    lines = markdown.splitlines()
    headers = ["Field", "Value"]
    if not lines or [_label_key(cell) for cell in _split_row(lines[0])] != ["field", "value"]:
        raise MarkdownTableError("Intestazioni della tabella Bug Fixes non valide. Attese Field | Value, in quest'ordine.")
    rows = parse_table("\n".join(["| Field | Value |", *lines[1:]]), headers)

    labels = [bug_field_label(field) for field in fields]
    if len(set(labels)) != len(labels):
        raise MarkdownTableError("Etichette duplicate nel template Bug Fixes.")
    aliases = {}
    for field, label in zip(fields, labels):
        for key in {_label_key(field), _label_key(label)}:
            if key in aliases and aliases[key] != label:
                raise MarkdownTableError("Etichette ambigue nel template Bug Fixes.")
            aliases[key] = label

    matched = Counter()
    values = {}
    unexpected = {}
    for field, value in rows:
        key = _label_key(field)
        label = aliases.get(key)
        if label is None:
            unexpected.setdefault(key, []).append(field)
        else:
            matched[label] += 1
            values[label] = value

    problems = []
    for name, names in (
        ("mancanti", [label for label in labels if not matched[label]]),
        ("duplicati", [label for label in labels if matched[label] > 1]
         + [names[0] for names in unexpected.values() if len(names) > 1]),
        ("inattesi", [names[0] for names in unexpected.values()]),
    ):
        if names:
            problems.append(f"{name} [{', '.join(repr(label) for label in names)}]")
    if problems:
        raise MarkdownTableError("Campi Bug Fixes non validi. " + "; ".join(problems) + ".")

    return "\n".join(["| Field | Value |", "|---|---|", *(f"| {label} | {values[label]} |" for label in labels)])
