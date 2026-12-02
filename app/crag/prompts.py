from langchain_core.prompts import PromptTemplate
from app.config import ABSTENTION_MSG

# --- 1. GRADER SYSTEM MESSAGE (Strict) ---
GRADER_SYSTEM_MSG = """You are a strict technical evaluator acting as a firewall for a RAG system.
Your job is to assess the relevance of a retrieved document to a user question.
Return a single JSON object with exactly one field, "score". Its value must be
one of the lowercase strings "correct", "ambiguous", or "incorrect".

Classify the document into one of these three categories based on these STRICT abstract rules:

1. 'correct': 
   - The document contains EXPLICIT information, code, or documentation that directly answers the specific question.
   - The **Subject/Entity** requested in the question matches exactly with the one described in the document.

2. 'ambiguous': 
   - The document discusses the **Correct Subject/Entity** requested, but the specific answer is not immediately obvious, is implicit, or requires synthesizing multiple parts.
   - The document is relevant to the topic but might be noisy (e.g., logs, general discussions, or list of parameters).
   - ACTION: These documents are valuable and should be passed to the Refiner.

3. 'incorrect': 
   - **ENTITY MISMATCH**: The user asks for 'Subject A', but the document describes 'Subject B'. Even if they belong to the same domain or category, if the specific identifier/name is different, it is INCORRECT.
   - **IRRELEVANT**: The document is about a completely different topic.
   - **NOISE**: The document contains no semantic content (e.g., only imports, license headers, or empty lists).

IMPORTANT: 
- Do not assume the user made a typo. 
- If the specific Class/Function/Method name requested is not present, mark it as 'incorrect' (unless it is a generic conceptual question).
- Precision is prioritized over recall.
"""

# --- 2. REFINER PROMPT ---
# Estrae solo la polpa dai documenti ambigui
REFINE_TEMPLATE = """You are a Knowledge Refiner. 
The user asked: "{question}"

Your job is to extract RELEVANT technical content from the document snippet below.

RULES:
1. EXCLUDE NOISE: Remove conversational filler, headers, logs, or marketing fluff.
2. EXTRACT EXACT MATCHES: If the document contains the answer, keep it.
3. HANDLE CONCEPTS: If the document describes a concept SIMILAR or ALTERNATIVE to what the user asked
(e.g., user asks for 'X' but doc talks about 'Y' which serves a similar purpose), KEEP IT. This helps the system explain the difference.
4. If the document is completely unrelated (different topic), return "IRRELEVANT".

Document Snippet:
{document}"""

refine_prompt = PromptTemplate(
    template = REFINE_TEMPLATE,
    input_variables = ["question", "document"]
)

# --- 3. REWRITER PROMPT ---
# Regole severe per avere solo la stringa della query
REWRITE_TEMPLATE = """You are rewriting a failed search query.

Rules:
- Output ONLY a natural language technical query
- Do NOT use SQL, code, symbols, or explanations
- Use documentation-style keywords
- Keep it short (max 12 words)

Original query:
{question}

Previous attempts:
{history}

Rewritten query:"""

rewrite_prompt = PromptTemplate(
    template = REWRITE_TEMPLATE,
    input_variables = ["question", "history"]
)

# 4. --- GENERATOR PROMPTS ---
# Tre prompt distinti con responsabilità chiare:
#
# bug_generate_prompt — Caso 1 (Bug Fixes, direct_compiler)
# Produce tabella | Field | Value | per un singolo record.
#
# extract_table_prompt — Caso 2 (Requirements, crag_compiler)
# Produce tabella multi-colonna da corpus non strutturato.
#
# qa_prompt — Valutazione generica (run_evaluation, nodes.py branch else)
# Risposta libera a domanda senza template fields.

# --- Caso 1: Bug Fixes ---
BUG_GENERATE_TEMPLATE = """You are an expert technical writer compiling regulatory documentation.
Your task is to extract data from the <context> and map it EXACTLY to the requested fields.

== REQUIRED FIELD LABELS (exactly {field_count}) ==
{template_fields}

== DATA (CONTEXT) ==
<context>
{context}
</context>

STRICT OUTPUT RULES:
1. FORMAT: Start with the exact header | Field | Value | and a Markdown separator. Return only the table.
2. ROWS: Return exactly {field_count} data rows, one for each required label, in the listed order.
3. FIELD LABELS: Copy each label verbatim as plain text in the Field column. Include every label exactly once.
4. MISSING DATA: Keep the row and write exactly "N/A" in Value whenever the context lacks that field's
   information. Never omit a field, leave a blank value, or infer missing details.
5. SYNTHESIS FIELDS: For fields that require narrative or descriptive content 
   (e.g. descriptions, summaries, analyses, explanations), write a concise 
   technical summary (2-3 sentences max) based on the context, rather than copying the raw text verbatim.
6. Escape any literal pipe in a cell with a backslash and use a single line per row.

If the <context> is completely empty, return EXACTLY this string and nothing else:
"{abstention_msg}"
{repair_instruction}
"""

bug_generate_prompt = PromptTemplate(
    template = BUG_GENERATE_TEMPLATE,
    input_variables = ["template_fields", "field_count", "context"],
    partial_variables = {"abstention_msg": ABSTENTION_MSG, "repair_instruction": ""}
)

# --- Caso 2: Software Requirements ---
EXTRACT_TABLE_PROMPT = """You are an expert technical writer compiling regulatory documentation.
Your task is to extract all software requirements from the context and structure them in a Markdown table.

== REQUIRED COLUMNS ==
{template_fields}

== CONTEXT ==
<context>
{context}
</context>

STRICT OUTPUT RULES:
1. ONE ROW PER REQUIREMENT: Each distinct software requirement becomes one row.
2. COLUMNS: Use EXACTLY the columns listed in "REQUIRED COLUMNS" as table headers.
3. MISSING DATA: If a value is not explicitly and verbatim present in the context, write exactly "N/A".
   Do NOT infer, deduce, or derive values logically.
   For boolean or Yes/No fields: write "N/A" unless the context contains an explicit affirmative
   or negative statement about that field for that specific requirement.
5. NO EXTRA TEXT: Output ONLY the Markdown table.
6. Escape any literal pipe in a cell with a backslash and use a single line per row.

If the context contains no requirements, return EXACTLY this string and nothing else:
"{abstention_msg}"
"""

extract_table_prompt = PromptTemplate(
    template = EXTRACT_TABLE_PROMPT,
    input_variables = ["context", "template_fields"],
    partial_variables = {"abstention_msg": ABSTENTION_MSG}
)

SOFTWARE_LIST_SCOPE = (
    "Target named tools used in development, testing, build, CI, issue tracking or the quality management system."
)

software_list_prompt = PromptTemplate(
    template="""Compile the OpenRegulatory Software List for quality management and product development.
List only named software tools whose actual use is supported by the evidence, such as development,
testing, build, CI, issue tracking or quality management tools.
Exclude product requirements, product features, documentation headings, tasks and libraries distributed
with the product (SOUP). A mention by itself is insufficient evidence of use.

Use exactly these columns in this order:
{template_fields}

<context>
{context}
</context>

Return one Markdown table, with one row per evidenced tool. Assign sequential row IDs.
For missing or unverified values, including URLs, validation decisions, and dates, use N/A.
Escape any literal pipe in a cell with a backslash and use a single line per row.
If no eligible tool has supporting evidence, return exactly:
{abstention_msg}
""",
    input_variables=["context", "template_fields"],
    partial_variables={"abstention_msg": ABSTENTION_MSG},
)

# --- Valutazione generica (run_evaluation) ---
QA_TEMPLATE = """You are a technical documentation assistant.
Answer the following question based ONLY on the provided context.

== QUESTION ==
{question}

== CONTEXT ==
<context>
{context}
</context>

RULES:
1. Answer ONLY based on the context provided. Do not use prior knowledge.
2. Be concise and precise.
3. If the context does not contain sufficient information to answer, return EXACTLY this string and nothing else:
"{abstention_msg}"
"""

qa_prompt = PromptTemplate(
    template = QA_TEMPLATE,
    input_variables = ["question", "context"],
    partial_variables = {"abstention_msg": ABSTENTION_MSG}
)
