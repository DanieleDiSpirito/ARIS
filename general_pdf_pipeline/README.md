# Generalized PDF4LLM Pipeline & RAG Evaluation

This sub-project provides a generic, standalone pipeline to extract, chunk, index, and **evaluate** RAG retrieval performance (Vector, BM25, and Hybrid) on any PDF technical manual.

It includes a **hybrid** extraction strategy that automatically detects visual troubleshooting diagrams and delegates their interpretation to a **local VLM** (via LM Studio).

---

## 📂 Sub-Project Structure

All operations and outputs are contained within this directory:
```
general_pdf_pipeline/
├── input_manuals/           # Place PDF manuals and optional document_index.csv here
├── output_data/
│   ├── processed_json/      # Raw extracted text per page
│   ├── chunks/              # Generated chunks ready for ChromaDB
│   └── benchmark_*.md       # Generated evaluation reports
├── vector_db/               # Generated ChromaDB vector stores
├── tests/
│   └── test_questions.csv   # Questions for quantitative evaluation
└── src/
    ├── loader.py            # Hybrid extractor (pdf4llm + local VLM via LM Studio)
    ├── chunker.py           # Context-aware and table-preserving chunker
    ├── vector_store.py      # Embedding generator and ChromaDB builder
    ├── evaluate_rag.py      # Automated evaluation (Vector, BM25, Hybrid)
    ├── retrieval_metrics.py # Metric computation module (Hit Rate, Precision, MRR)
    └── query_rag.py         # Interactive CLI to query the database
```

---

## ⚙️ How to Use the Pipeline

First activate the project's Conda environment (`aris_311` / `aris`). All commands should be executed from the **main repository root** (`ARIS/`).

### Step 1: Add PDF Manuals
Place one or more PDF manuals inside `general_pdf_pipeline/input_manuals/`.
* *(Optional)*: Create a `document_index.csv` file in `general_pdf_pipeline/input_manuals/` to map page offsets and document IDs. Expected columns:
  ```csv
  id_documento,nome_file,tipo_documento,pagina_manuale
  DOC01,manual_name.pdf,maintenance_manual,10
  ```

### Step 2: Text Extraction (Hybrid)
Run the extraction script. To process visual diagrams with a VLM, make sure **LM Studio** is running with a Vision model (e.g., `llama3.2-vision` or `qwen2-vl`) and pass the `--vlm` flag:

```bash
# Standard zero-cost extraction (fast)
python general_pdf_pipeline/src/loader.py

# Hybrid extraction (diagram detection + VLM description via LM Studio)
python general_pdf_pipeline/src/loader.py --vlm
```
*Extracted files are saved in `general_pdf_pipeline/output_data/processed_json/`.*

### Step 3: Text Chunking
Split the extracted text into logical chunks by specifying the target token size (e.g., 500) and environment:

```bash
python general_pdf_pipeline/src/chunker.py --size 500 --env locale
```
*Generated chunks are saved in `general_pdf_pipeline/output_data/chunks/`.*

### Step 4: Build the Vector DB
Generate embeddings (using local `BAAI/bge-m3`) and populate the Chroma vector database:

```bash
python general_pdf_pipeline/src/vector_store.py --size 500 --env locale
```
*The Chroma database is written to `general_pdf_pipeline/vector_db/chroma_general_locale_500`.*

---

## 🔬 Evaluation and Interactive Search

### A. Run Quantitative Evaluation (Vector vs. BM25 vs. Hybrid)
1. Create a questions file in `general_pdf_pipeline/tests/test_questions.csv` with the following schema:
   ```csv
   id,question,expected_file,expected_page,category,difficulty
   Q001,How do I resolve issue X?,manual_name.pdf,12,diagnostics,low
   ```
2. Launch automated evaluation:
   ```bash
   python general_pdf_pipeline/src/evaluate_rag.py --size 500 --env locale --k 3
   ```
   The script computes accuracy metrics for **Pure Vector**, **Pure BM25**, and **Hybrid Search**, and saves a comparative report to `general_pdf_pipeline/output_data/benchmark_retrieval_locale_500.md`.

### B. Interactive Terminal Search (CLI)
Query the database directly and inspect retrieved chunks in real time for manual testing:

```bash
python general_pdf_pipeline/src/query_rag.py --size 500 --env locale
```

**Special commands in the search CLI:**
* Type your query normally to use the **Hybrid** retriever (default).
* Type `:v <query>` to use **Vector Search** (semantic) only.
* Type `:b <query>` to use **BM25 Search** (keyword) only.
* Type `exit` to quit.
