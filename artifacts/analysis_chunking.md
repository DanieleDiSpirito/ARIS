# Analysis of the Chunking Script and Generated Datasets

---

## 1. How `chunking.py` Works

### Architecture

The script generates chunk datasets for chunking experiments and supports two environments:

```
knowledge_base.json → [Cleaning & Chunking] → 6 chunk files (3 cloud + 3 local)
```

### Execution Flow

```mermaid
graph TD
    A["knowledge_base.json<br/>(420 records)"] --> B["genera_dataset_chunks()"]
    B --> P["Pre-cleaning (clean_text_for_chunking)"]
    P --> C{"tipo_modello?"}
    C -->|cloud| D["tiktoken<br/>text-embedding-3-small"]
    C -->|locale| E["AutoTokenizer<br/>BAAI/bge-m3"]
    D --> F["RecursiveCharacterTextSplitter"]
    E --> F
    F --> G["Iterate records and inject [Title]"]
    G --> H["split_text(record.text)"]
    H --> S["Discard chunks < 50 chars"]
    S --> I["Build chunk_record for each fragment"]
    I --> J["Save JSON in data/chunks/"]
```

### Details of `genera_dataset_chunks()`

| Parameter | Purpose |
|---|---|
| `input_file` | Relative path to the source JSON (`data/processed/knowledge_base.json`) |
| `chunk_size` | Target token size per chunk (300, 700, 1000) |
| `chunk_overlap` | Overlap tokens (40, 100, 150) |
| `tipo_modello` | `"cloud"` or `"locale"` |
| `nome_modello` | Model name used for tokenization |

**Pre-cleaning:** Automatically discards mirrored OCR text (e.g., `1MOCIDS`, `DLOHX`) and blocks dominated by `[Caption]` tags.  
**Context Injection:** Every fragment starts with the document title to improve retrieval context.  
**Separators:** `["\n\n", "\n", ".", " ", ""]` — hierarchical splitting: double newline, newline, period, then space.  
**`chunk_id` Generation:** `{document_id}_{section}_{page}_{i}_{tipo_modello}` (guarantees unique IDs by combining document, section, page, and fragment index).

---

## 2. Generated Files

Chunk datasets are written to `data/chunks/`. Including `section` in `chunk_id` eliminates duplicates and makes the datasets ready for ingestion into a vector database (such as ChromaDB or FAISS) without overwrite risks or data loss during indexing.

Chunks that are too short (under 50 characters) or consist solely of OCR/caption noise are filtered upstream, keeping the vector space clean and avoiding semantically irrelevant embeddings.

---

## 3. Remaining Issues

No blocking or structural issues remain. The main defects from earlier iterations (duplicate IDs, OCR noise, and loss of table headers across split chunks) have been resolved.

---

## 4. Overall Evaluation

### ✅ Strengths of the Current Implementation

1. **Robust ID Management:** All `chunk_id` values are unique.
2. **Data Quality:** OCR noise and meaningless captions are filtered out; document titles are injected into the text for immediate LLM context.
3. **Sound Experimental Design:** Testing 3 chunk sizes (300, 700, 1000) × 2 tokenizers enables clean comparative experiments.
4. **Model-Specific Tokenizers:** Using `tiktoken` for OpenAI and `bge-m3` locally prevents token-count mismatches.
5. **Dynamic Paths:** The script is portable across the project workspace using consistent relative paths (`data/chunks`).
6. **Context-Aware Table Chunking:** Markdown tables are preserved intelligently — when a fragment continues a split table, the original column header (`| Column | Value |`) is automatically re-injected at the top.
7. **Enriched Metadata:** Each chunk includes character count (`char_count`), structural flags (`has_table`), and alarm-code detection (`has_alarm_code`).

### ❌ Current Limitations

There are no blocking limitations for proceeding to vector database indexing.

---

## 5. Future Work (Optional)

- **LLM-as-a-Judge Evaluation:** Build an automated evaluation suite (RAGAS / TruLens) to quantitatively compare cloud vs. local retrieval.
- **Multilingual Support:** If non-English manuals are added in the future, extract document language as a metadata field (e.g., `language="it"`).

---

## 6. Summary

| Question | Answer |
|---|---|
| Is the script ready for use? | **Yes** — generated files are clean, unique, and ready for Vector DB indexing. |
| Which chunk size works best? | For alarms or short paragraphs, 300 tokens works well; for structured tables, 700–1000 tokens helps prevent mid-table splits. |
