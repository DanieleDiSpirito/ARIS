# Analysis of the Knowledge Base Format and Extraction Pipeline

---

## 1. What `document_loader.py` (Extractor) Does

This script is the **core PDF extraction module** and consists of three parts:

### Module 1 — `estrai_elementi_pagina()` (Unified Extractor)
- Uses **pdfplumber** to extract both text and tables from each page
- **Table Detection:** Detects all tables and converts them to **Markdown format** (with `|` and `---`)
- **Deduplication Shield:** Skips words falling inside a table's bounding box to prevent duplication
- **Spatial Cropping:** Discards page headers (`y < 75`) and footers (`y > 780`)
- Groups words into lines (by Y coordinate) and sorts left-to-right
- Computes per-line metadata: `size_max`, `size_moda`, `font_moda`
- Sorts all elements (text + tables) top-to-bottom to preserve reading order

### Module 2 — `classifica_riga()` (Line Classifier)
Assigns a **semantic tag** to each line based on font and size:

| Tag | Recognition Rule |
|---|---|
| `TRIGGER_CAPITOLO` | Bold + size ≥ 19.5 |
| `TRIGGER_PARAGRAFO` | Bold + size 14.5–22.5 |
| `TRIGGER_ERRORE` | Bold + size 11.5–12.5 + regex match `SRVO-xxx`, `SYST-xxx`, etc. |
| `TESTO_TABELLA` | Synthetic font `"TabellaMarkdown"` |
| `TESTO_PUNTATO` | Mincho font |
| `TESTO_Caption` | Bold + size ≤ 9.5 |
| `TESTO_WARNING` | Bold + UPPERCASE + starts with `WARNING`/`CAUTION`/`NOTE` |
| `TESTO_NORMALE` | Everything else |

### Module 3 — `crea_json_definitivo()` (Orchestrator)
- Reads the metadata CSV to obtain `document_id` and starting page
- Implements a **state machine**: buffers text and flushes a JSON record whenever:
  - the page changes, or
  - a TRIGGER is encountered (new chapter, section, or error code)
- Output: **one JSON record per logical block** with `document_id`, `file_name`, `page`, `section`, `title`, and `text`

---

## 2. What `data_cleaner.py` (Preprocessor) Does

Takes the **individual JSON files** produced by the loader, cleans them, and merges them into a unified knowledge base:

### Operations Performed (in order):

| Step | Operation | Detail |
|---|---|---|
| A | Index filter | Discards records with `title = "INDEX"` or `"REVISION RECORD"` |
| B | Short caption filter | Discards records containing only `[Caption]:` and < 40 characters |
| C | `clean_text_content()` | Strips stray Japanese characters, reconstructs lists, compacts spaced single letters, removes empty Markdown table rows, normalizes whitespace |
| D | `is_garbage_line()` | Removes lines with excessive non-alphanumeric symbol ratios (OCR diagram noise) |
| E | Deduplication | Strips duplicated title prefixes at the start of `text` |
| F | Hierarchy fix | Fixes section codes such as `"A.1.2"` in appendix titles |
| G | Alarm merging | Merges multi-page `SRVO-xxx` alarm entries |
| Post | Cross-referencing | When an alarm states `"same actions as SRVO-xxx"`, injects the referenced alarm text |

### Final Output:
- A single `knowledge_base.json` file with **420 total records**

---

## 3. Evaluation of the Current Format

### ✅ What Works Well

1. **Correct base schema:** The 6 fields (`document_id`, `file_name`, `page`, `section`, `title`, `text`) match the project specification.
2. **Markdown tables:** Pipe-delimited tables preserve structure and are readable by LLMs.
3. **Clean `SRVO` error codes:** Explanation + Action sections are extracted clearly and completely.
4. **Alarm cross-referencing:** Useful context enrichment for diagnostic queries.
5. **Preserved `WARNING`/`CAUTION`/`NOTE` blocks:** Essential for industrial safety.

### ⚠️ Issues Identified

#### Issue 1 — Diagram Caption Noise
Many records contain blocks that are **pure noise**:
```
[Caption]: X ) X )
[Caption]: KN ) TT KN )
[Caption]: KN ) M ) X / X /
[Caption]: OLIRRLI
[Caption]: AR LIC 2 ( 1 ( A 1 ( 2 (
```
These are **OCR schematic labels** where `pdfplumber` reads component labels inside diagrams. They carry no semantic value for RAG and degrade retrieval quality.

> [!WARNING]
> `is_garbage_line()` catches some of these lines, but many slip through because they contain enough alphabetic characters (e.g., `"AR LIC 2 ( 1 ( A 1 ( 2 ("`).

#### Issue 2 — Caption-Only Records
Some records contain **only captions** with no useful body text:
```json
{
    "title": "A20B-2103-0170)",
    "text": "[Caption]: (R-30 iB Mate A20B-2005-0150) \n[Caption]: (R-30 iB Mate Plus A20B-2103-0170) \n[Caption]: Fig.4.2 Emergency stop board"
}
```
These records waste vector DB capacity and can confuse retrieval.

#### Issue 3 — Flattened Connector / Pinout Tables
Wiring and pinout data are sometimes flattened into unstructured linear text:
```
JRS27 1 RD (RXDA) 11 SD (TXDA) Honda Tsushin Kogyo 2 SG (0V) 12 SG (0V) CONNECTOR: PCR-E20FS
```
Originally a PDF table, flattened text is harder for an LLM to interpret reliably.

#### Issue 4 — Mirrored / Reversed Text from the Terminal Converter Board
Section 4.3.3 contains **mirrored OCR text**:
```
1MOCIDS 1VCBT 101ID 201ID 301ID...
```
This is an OCR artifact from a rotated/mirrored schematic diagram and is pure noise.

#### Issue 5 — Truncated or Noisy Titles
Some extracted titles are incomplete:
- `"title": "A20B-2103-0170)"` — component code with trailing parenthesis
- `"title": "AND EE INTERFACES"` — missing `"PERIPHERAL DEVICE"` prefix
- `"title": "Connection between RS232C interface and I/O device"` — truncated compared to the original heading

#### Issue 6 — Very Long Records
Some records (e.g., `connections.pdf`, page 168, section 4.3.3) exceed **~3000 characters** with dense tables and require downstream chunking for effective RAG retrieval.

---

## 4. Recommendation: Dedicated Post-Processing Script

> [!IMPORTANT]
> **Keep `document_loader.py` unchanged** — baseline extraction already works well.  
> **Keep `data_cleaner.py` unchanged** — base cleaning and merging logic is sound.
>
> **Introduce a separate script** `prepare_for_rag.py` to transform `knowledge_base.json` into an optimal RAG-ready format for chunking and embedding.

### Why a Separate Script?

1. **Separation of concerns:** Extraction → cleaning → RAG preparation remain three independent stages.
2. **No regressions** in working upstream scripts.
3. **Fast iteration:** Tune RAG filtering without re-parsing all 8 PDFs.
4. Aggressive filtering (e.g., removing caption-heavy blocks) is RAG-specific rather than general extraction.

### Planned Steps for `prepare_for_rag.py`:

| Step | Operation |
|---|---|
| 1 | Load `knowledge_base.json` |
| 2 | **Filter noisy records:** drop records where >60% of the text consists of captions |
| 3 | **Filter mirrored/reversed text:** drop blocks matching patterns like `1MOCIDS`, `DLOHX`, `TESER` |
| 4 | **Clean OCR caption noise:** remove `[Caption]:` lines containing only fragmented symbols/parentheses |
| 5 | **Retain informative captions:** keep entries such as `[Caption]: Fig.4.2 Emergency stop board` |
| 6 | **Add `document_type`:** `"alarm"`, `"procedure"`, `"specification"`, `"connection"`, etc. (for vector DB metadata filtering) |
| 7 | **Add `content_type`:** `"error_code"`, `"table"`, `"procedure"`, `"description"`, `"wiring"` |
| 8 | Save `knowledge_base_rag.json` — a clean unified file ready for chunking |

### Proposed Output Schema:

```json
{
    "chunk_id": "04_SRVO-023_p43",
    "document_id": "04",
    "file_name": "troubleshooting_alarms.pdf",
    "page": "43",
    "section": "3.5",
    "title": "SRVO-023 Stop error excess (G:i A:j)",
    "text": "(Explanation) ...",
    "document_type": "alarm_codes",
    "content_type": "error_code"
}
```

---

## 5. Should We Produce a Single Noise-Free File?

> [!TIP]
> **Yes.** RAG works best with a single clean dataset where:
> - Every record carries **semantically meaningful** content
> - Caption-only schematic blocks are removed
> - Mirrored OCR artifacts are eliminated
> - Metadata is enriched for filtering

After aggressive cleaning, the current 420-record `knowledge_base.json` should shrink to roughly **350–380 high-signal records**.

---

## 6. Summary

| Question | Answer |
|---|---|
| Is the current format usable? | The 6-field base schema is sound, but residual OCR noise should be filtered. |
| Modify the extraction script? | **No**, `document_loader.py` works well. |
| Modify `data_cleaner.py`? | **No**, base cleaning works as intended. |
| Add a new script? | **Yes**, a dedicated `prepare_for_rag.py` for noise filtering and metadata enrichment. |
| Produce a single clean file? | **Yes**, `knowledge_base_rag.json` — ready for chunking. |
