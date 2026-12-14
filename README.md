<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyMuPDF-1.27-009688?style=for-the-badge" alt="PyMuPDF"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License"/>
  <img src="https://img.shields.io/badge/RAG-Pipeline-FF6F00?style=for-the-badge" alt="RAG"/>
</p>

<h1 align="center">🤖 ARIS</h1>
<h3 align="center"><i>Smart Industrial Robot Assistant</i></h3>

<p align="center">
  An intelligent technical assistant based on <b>Retrieval-Augmented Generation (RAG)</b><br>
  for maintenance of the <b>FANUC R-30iB Mate / R-30iB Mate Plus</b> controller
</p>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Technical Documentation](#-technical-documentation)
- [Installation](#-installation)
- [Usage](#-usage)
- [Extraction Pipeline](#-extraction-pipeline)
- [Experimental Evaluation and Results](#-experimental-evaluation-and-results)
- [Roadmap](#-roadmap)
- [License](#-license)

---

## 🔍 Overview

**ARIS** is a RAG system developed as a Bachelor's thesis project to provide intelligent technical assistance for the maintenance of FANUC industrial robots. The system:

1. 📄 **Extracts** information from technical PDF manuals (text + tables)
2. 🔎 **Retrieves** the most relevant passages via semantic search
3. 🧠 **Generates** accurate, verifiable technical answers using an LLM
4. 📌 **Cites** documentary sources (document, page, section)
5. ⚠️ **Refuses** to answer when the retrieved context is insufficient

### Example Interaction

```
👤 Question: The controller does not start up. What checks should I perform?

🤖 Answer: According to the documentation, the checks to perform are:
   1. Check the controller circuit breaker
   2. Check the power supply unit and AC/DC conversion
   3. Inspect the teach pendant cable for excessive twisting
   4. Check the controller and peripheral devices for anomalies

   📄 Source: checks_maintenance.pdf, p. 11, sec. 2.3
   📄 Source: overview_configuration.pdf, p. 10, sec. 2.1
```

---

## 🏗 Architecture

The system follows a standard **Retrieval-Augmented Generation** pipeline:

```
 ┌────────────────────────────────────────────────────────┐
 │                 📁 TECHNICAL DOCUMENTS                 │
 │   manuals · error codes · procedures · datasheets      │
 └───────────────────────────┬────────────────────────────┘
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │             ⚙️  PREPROCESSING & EXTRACTION             │
 │   PyMuPDF (text) + pdfplumber (tables)                 │
 │   Cleaning · Noise filtering · Section recognition     │
 └───────────────────────────┬────────────────────────────┘
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │                     ✂️  CHUNKING                       │
 │   Semantic splitting · Overlap · Metadata              │
 └───────────────────────────┬────────────────────────────┘
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │                🧬 EMBEDDINGS + VECTOR DB               │
 │   Chunk vectorization · Indexing                       │
 └───────────────────────────┬────────────────────────────┘
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │           💬 QUERY → RETRIEVAL → LLM → ANSWER          │
 │   Top-k semantic search · Prompt engineering           │
 │   Answer generation with source citations              │
 └────────────────────────────────────────────────────────┘
```

---

## 📂 Project Structure

```
ARIS/
├── 📁 artifacts/                        # Project analysis artifacts
│   ├── 📄 analysis_chunking.md
│   └── 📄 analysis_knowledge_base.md
│
├── 📁 data/
│   ├── 📁 raw/                          # Original documentation (manuals, procedures, wiring, etc.)
│   ├── 📁 processed/                    # Structured text extracted per parser (JSON)
│   │   ├── 📁 docling/
│   │   ├── 📁 euristico/
│   │   ├── 📁 llamaparse/
│   │   ├── 📁 mineru/
│   │   ├── 📁 pdf4llm/
│   │   └── 📁 qwen/
│   ├── 📁 chunks/                       # Chunk datasets ready for indexing
│   └── 📁 metrics/                      # Benchmark results and qualitative/quantitative experiments
│       ├── 📄 raw_new_benchmarks.json   # Raw benchmark data
│       ├── 📄 report_sperimentale_completo.md # Unified metrics report
│       ├── 📄 questions_quality_it.csv  # 100-question Italian test set
│       └── 📄 questions_quality_en.csv  # 100-question English test set
├── 📁 general_pdf_pipeline/             # Standalone generalized PDF + VLM RAG pipeline
├── 📁 src/
│   ├── 📁 app/                          # User Interface (Streamlit)
│   │   └── 📄 app.py                    # Main Streamlit chatbot script
│   ├── 📁 chunking/                     # Semantic chunking logic
│   │   └── 📄 chunking.py               # Context-aware text segmentation
│   ├── 📁 embeddings/                   # Vector database
│   │   └── 📄 create_vector_db.py       # ChromaDB creation and population
│   ├── 📁 estrazione/                   # PDF manual ingestion (parser loaders)
│   │   ├── 📄 loader_docling.py
│   │   ├── 📄 loader_euristico.py
│   │   ├── 📄 loader_llamaparse.py
│   │   ├── 📄 loader_mineru.py
│   │   ├── 📄 loader_pdf4llm.py
│   │   └── 📄 loader_qwen.py
│   ├── 📁 preprocessing/                # Text cleaning and domain enrichment
│   │   ├── 📄 cleaner_docling.py
│   │   ├── 📄 cleaner_euristico.py
│   │   ├── 📄 cleaner_llamaparse.py
│   │   ├── 📄 cleaner_mineru.py
│   │   ├── 📄 cleaner_pdf4llm.py
│   │   ├── 📄 cleaner_qwen.py
│   │   └── 📄 domain_ernichment.py
│   ├── 📁 rag_pipeline/                 # RAG retrieval and generation engines
│   │   ├── 📄 inspect_kb.py             # Database inspection utility
│   │   ├── 📄 rag_pipeline.py           # Pure RAG pipeline (Vector Search)
│   │   ├── 📄 rag_pipeline_hybrid.py    # Hybrid pipeline (BM25 + Vector Search)
│   │   ├── 📄 rag_pipeline_rerank.py    # Rerank RAG pipeline (Cross-Encoder)
│   │   ├── 📄 rag_pipeline_graph.py     # GraphRAG pipeline (Relational Graph)
│   │   └── 📄 visualize_graph.py        # Graph visualization utility
│   └── 📁 utils/                        # Shared utilities
│       └── 📄 telemetry.py              # Latency and hardware resource tracking (Peak Working Set)
│
├── 📁 vector_db/                       # ChromaDB vector stores grouped by parser, env, and chunk size
│   ├── 📁 chroma_locale_300/           # bge-m3 · collection "langchain" · 300 tokens
│   ├── 📁 chroma_locale_700/           # bge-m3 · collection "langchain" · 700 tokens
│   ├── 📁 chroma_locale_1000/          # bge-m3 · collection "langchain" · 1000 tokens
│   ├── 📁 chroma_cloud_300/            # text-embedding-3-small · collection "langchain" · 300 tokens
│   ├── 📁 chroma_cloud_700/            # text-embedding-3-small · collection "langchain" · 700 tokens
│   └── 📁 chroma_cloud_1000/           # text-embedding-3-small · collection "langchain" · 1000 tokens
│
├── 📁 notebooks/                        # Analysis and experimentation
├── 📁 tests/                            # Test datasets and evaluation scripts
├── 📁 thesis_report/                    # Thesis report and figures
│
├── 📄 .env.example                      # Environment variable template
├── 📄 requirements.txt                  # Python dependencies
├── 📄 LICENSE                           # MIT License
└── 📄 README.md                         # <- You are here!
```

---

## 📚 Technical Documentation

The system processes official FANUC documentation for the **R-30iB Mate / R-30iB Mate Plus** controller:

| ID | Document | Type | Content |
|:---:|---|---|---|
| 01 | `safety_precautions.pdf` | 🛡️ Safety | Safety warnings and precautions |
| 02 | `overview_configuration.pdf` | 📖 Overview | Main components and configuration |
| 03 | `checks_maintenance.pdf` | 🔧 Maintenance | Routine maintenance procedures |
| 04 | `troubleshooting_alarms.pdf` | 🚨 Errors | Error codes and alarms |
| 05 | `troubleshooting_visual.pdf` | 🔍 Diagnostics | Visual troubleshooting |
| 06 | `circuit_boards_amplifiers.pdf` | ⚡ Boards | Circuit boards and amplifiers |
| 07 | `replacing_units.pdf` | 🔄 Procedures | Component replacement |
| 08 | `connections.pdf` | 🔌 Wiring | Wiring diagrams and descriptions |

---

## ⚡ Installation

### Prerequisites

- Python 3.11+
- [Conda](https://docs.conda.io/) (recommended)
- [LM Studio](https://lmstudio.ai/) for local LLM execution

### Setup with Conda

```bash
# Clone the repository
git clone https://github.com/DanieleDiSpirito/ARIS.git
cd ARIS

# Create and activate the environment (Python 3.11)
conda create -n aris_311 python=3.11 -y
conda activate aris_311

# Install dependencies
pip install -r requirements.txt
```

### `.env` Configuration

The project uses environment variables to configure local endpoints and cloud API keys. A template file [.env.example](.env.example) is provided in the repository root.

To configure the environment:

1. Copy the template file to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Update the values in `.env` according to your setup (for example, adding your OpenRouter API key in `OPENAI_API_KEY` or configuring the local LLM endpoint).

---

## 🚀 Usage

### 1. Text Extraction

Run the parser loader scripts in `src/estrazione/` from the repository root:

```bash
# Extract text and tables using PyMuPDF4LLM
python src/estrazione/loader_pdf4llm.py

# Extract text and tables using the heuristic parser (PyMuPDF + pdfplumber)
python src/estrazione/loader_euristico.py
```

Extracted JSON files are saved in `data/processed/<parser>/`.

### 2. Output Format

Each extracted block follows this JSON schema:

```json
{
    "document_id": "02",
    "file_name": "manuali_manutenzione/overview_configuration.pdf",
    "page": "10",
    "section": "2.1",
    "title": "EXTERNAL VIEW OF THE CONTROLLER",
    "text": "- Main board The main board contains a microprocessor..."
}
```

| Field | Description |
|---|---|
| `document_id` | Unique ID from the document catalog |
| `file_name` | Relative path to the source PDF |
| `page` | Page number in the original manual |
| `section` | Section code (e.g., 2.1, 2.3) |
| `title` | Current section title |
| `text` | Extracted and cleaned text |

### 3. RAG Pipeline — Command-Line Testing

Run the scripts from the **project root** (`ARIS/`). They support the following CLI arguments:

| Argument | Values | Default | Description |
|---|---|---|---|
| `--env` | `locale`, `cloud` | `locale` | Model and embedding backend (Local: LM Studio/BGE-M3, Cloud: OpenRouter/text-embedding-3-small) |
| `--chunk_size` | `300`, `700`, `1000` | `700` | Chunk size of the vector database to query |
| `--metodo` | `pdf4llm`, `euristico`, `docling`, `llamaparse`, `mineru`, `qwen` | `pdf4llm` | Ingestion parser of the selected database |
| `--query` | string | `"Cosa significa l'allarme SRVO-004?"` | Technical question to send to the RAG pipeline |
| `--debug` | (flag) | (off) | Display debug logs and metadata of retrieved chunks |

```bash
# 1. Pure RAG (Vector Search)
python src/rag_pipeline/rag_pipeline.py --env cloud --chunk_size 700 --metodo pdf4llm --query "Main board A05B-2650-H001 specifications"

# 2. Hybrid RAG (BM25 + Vector Search)
python src/rag_pipeline/rag_pipeline_hybrid.py --env locale --chunk_size 700 --metodo pdf4llm --query "What does alarm SRVO-004 mean?"

# 3. Rerank RAG (Vector + BM25 + Cross-Encoder Reranker)
python src/rag_pipeline/rag_pipeline_rerank.py --env cloud --chunk_size 700 --metodo pdf4llm --query "Controller battery replacement procedure"

# 4. GraphRAG (Relational Graph + Cross-Encoder Reranker)
python src/rag_pipeline/rag_pipeline_graph.py --env cloud --chunk_size 700 --metodo pdf4llm --query "Which modules are connected to the controller cabinet?"
```

> **Associated Embedding Models:**
> - `--env locale` → `BAAI/bge-m3` (1024 dim, local HuggingFace)
> - `--env cloud` → `text-embedding-3-small` (1536 dim, OpenAI via OpenRouter)

### 4. Streamlit Interface

```bash
# Activate the conda environment and launch the Streamlit app
conda activate aris_311
streamlit run src/app/app.py
```

The Streamlit UI provides a graphical chat interface to interact with the assistant. It supports **real-time token streaming** for progressive display of LLM responses.

From the sidebar, you can configure on the fly:
- **LLM/Embedding Engine** (Local or Cloud)
- **Chunk Size** (300, 700, 1000)
- **Ingestion Parser** (`pdf4llm`, `euristico`, `docling`, `llamaparse`, `mineru`, `qwen`)
- **RAG Algorithm** (Pure, Hybrid, Rerank, Graph)
- **Debug View** (inspect retrieved chunks with sources, scores, and metadata)

---

## ⚙️ Extraction Pipeline

Extraction uses a **dual-engine** approach to maximize quality:

### Engine 1 — pdfplumber (Tables)
- Detects structured tables in PDF documents
- Stores bounding boxes to prevent duplicates
- Converts tables into readable text:
  ```
  CE controller specifications -> EMC Standard: EN 55011 | Robot Standard: EN/ISO 10218-1
  ```

### Engine 2 — PyMuPDF (Text)
- Extracts block-level text by cropping to the content area
- Filters out headers, footers, and page numbers
- Automatically recognizes sections and titles via regex
- Handles context inheritance (section/title propagation)
- Filters out noise from image labels

### Preprocessing
- ✅ Removes internal newlines and normalizes whitespace
- ✅ Preserves technical codes, acronyms, and units of measurement
- ✅ Retains safety warnings (`WARNING`, `NOTE`)
- ✅ Noise filter discarding text snippets shorter than 5 words

---

## 📊 Experimental Evaluation and Results

ARIS was empirically tested and evaluated across every stage of its processing pipeline. Below are the main results summarized from the [Full Experimental Report](data/metrics/report_sperimentale_completo.md).

Qualitative and quantitative evaluations are based on two test sets of **100 questions each** (in Italian and English), covering real FANUC maintenance scenarios categorized by difficulty (Low, Medium, Hard) and type (Error Codes, Procedures, Troubleshooting, Reference Lookup).

### 1. PDF Ingestion (Resource & Scalability Benchmark)
Evaluation of runtime and peak RAM/VRAM usage when extracting original technical manuals with each parser:

| Parser | File | Time (s) | RAM (MB) | VRAM (MB) | Execution |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Docling** | `safety_precautions.pdf` (13 pages) | 6.79 | 2765.77 | 1189.70 | Local (CUDA PyTorch GPU) |
| **LlamaParse** | `safety_precautions.pdf` (13 pages) | 41.03 | 925.14 | 0.00 | Cloud API |
| **MinerU** | `safety_precautions.pdf` (13 pages) | 36.11 | 503.10 | 0.00 | Local CLI (`magic-pdf`) |
| **Pdf4llm** | `safety_precautions.pdf` (13 pages) | 3.67 | 876.36 | 0.00 | Local (CPU PyMuPDF) |
| **Qwen** | `safety_precautions.pdf` (13 pages) | 251.72 | 908.54 | 5456.37 | Local GPU (Transformers Qwen2-VL) |

> 📌 **Verdict:** **PDF4LLM** is the fastest CPU loader overall, ideal for lightweight pipelines. **Docling** achieves strong performance on local GPUs. **Qwen2-VL** and **LlamaParse** require significantly longer wait times and heavier hardware resources.

### 2. Qualitative Chunk Cleanliness Analysis by Layout
Analysis of segmented text cleanliness (target size: 700 tokens) based on the original manual layout:

#### Category: Technical Layout (`troubleshooting_alarms.pdf`)
*Manuals dense with alarms and cause-effect diagnostics. Measures preservation of critical codes (e.g., `SRVO-004`).*

| Method | # Chunks | Garbage Ratio (%) | Orphan Lines (%) | Chunks with Tables (%) | Detected Alarm Codes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **euristico** | 274 | 0.02% | 0.62% | 0.00% | **553** |
| **pdf4llm** | 170 | 0.01% | 1.07% | 0.00% | 309 |
| **docling** | 173 | 0.01% | 10.00% | 0.00% | 295 |
| **llamaparse** | 139 | 0.03% | 11.07% | 0.00% | 249 |
| **mineru** | 52 | 0.20% | 6.91% | 0.00% | 208 |
| **qwen** | 238 | 0.03% | 29.16% | 0.00% | 134 |

---

### 3. Retrieval Evaluation (Hit Rate@3 and MRR)
Evaluation of relevant passage retrieval on the Italian test set (100 questions).

#### Ingestion Engine Comparison (PHASE A — 700-token baseline, Local BGE-M3)
| DB Name / Parser | Hit Rate@3 (%) (Vector) | MRR (Vector) | Hit Rate@3 (%) (Hybrid) | MRR (Hybrid) |
| :--- | :---: | :---: | :---: | :---: |
| **pdf4llm** | **71.0%** | **0.6417** | **71.0%** | 0.6167 |
| **euristico** | 68.0% | 0.6067 | 69.0% | **0.6217** |
| **llamaparse** | 67.0% | 0.5950 | 67.0% | 0.5700 |
| **mineru** | 65.0% | 0.5683 | 65.0% | 0.5617 |
| **qwen** | 60.0% | 0.5350 | 59.0% | 0.5067 |
| **docling** | 53.0% | 0.4783 | 55.0% | 0.4833 |

#### Sensitivity to Chunk Size and Embedding Model (PHASE B & C — `pdf4llm`)
- **Chunk Size (Local BGE-M3):** 700 tokens proved optimal (HR@3 = **71.0%**, MRR = **0.6417**) compared to 300 tokens (HR@3 = 69.0%) and 1000 tokens (HR@3 = 71.0%, MRR = 0.6267).
- **Embedding Model (`pdf4llm` 700):** Local **BGE-M3** outperformed cloud **text-embedding-3-small** in both Hit Rate@3 (**71%** vs **68%**) and average semantic search latency (**0.022 s** vs **0.347 s**).

---

### 4. Advanced Strategies (Cross-Encoder Reranking & GraphRAG)
Adding cross-encoder reranking models and relational context expansion via GraphRAG:

| Database Config (700 chunk) | Retrieval Algorithm | Hit Rate@3 (%) | MRR | Avg Retrieval Time |
| :--- | :--- | :---: | :---: | :---: |
| **pdf4llm Cloud 700** | Pure Vector | 68.0% | 0.5733 | 0.3472 s |
| **pdf4llm Cloud 700** | Rerank (Cross-Encoder) | 76.0% | 0.6373 | 3.0101 s |
| **pdf4llm Cloud 700** | **GraphRAG (Relational Graph)** | **83.0%** | **0.7492** | 3.0390 s |
| **pdf4llm Locale 700** | Pure Vector | 71.0% | 0.6417 | 0.0220 s |
| **pdf4llm Locale 700** | **Rerank (Cross-Encoder)** | **73.0%** | **0.6383** | **0.0962 s** |
| **pdf4llm Locale 700** | GraphRAG (Relational Graph) | 70.0% | 0.6217 | 0.1125 s |

> 💡 **Insights:** Relational context expansion with **GraphRAG** achieves the highest overall accuracy in the cloud setting (**83% Hit Rate@3**), resolving complex queries that link concepts across multiple pages. Local **Reranking** offers the best low-latency trade-off, raising local Hit Rate@3 to **73%** in under **100 ms**.

---

### 5. End-to-End LLM Generation (RAGAS & LLM-as-a-Judge)
End-to-end performance combining retrieval pipelines with generation models:
- **Cloud LLM:** `openai/gpt-4o-mini` (via OpenRouter)
- **Local LLM:** `phi3.5` (via LM Studio)

| Env | Language | Algorithm | LLM Model | Accuracy (LLM Judge) | Response Time | Faithfulness | Answer Relevancy | Context Precision |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **cloud** | **it** | **Graph** | GPT-4o-mini | **70.0%** | 10.83 s | 0.4508 | 0.8897 | 0.7222 |
| **cloud** | **it** | **Hybrid** | GPT-4o-mini | **70.0%** | **8.29 s** | 0.7011 | **0.9160** | 0.5026 |
| **cloud** | **it** | **Pure** | GPT-4o-mini | 63.3% | 8.27 s | **0.7376** | 0.8400 | **0.7556** |
| **cloud** | **it** | **Rerank** | GPT-4o-mini | **70.0%** | 9.11 s | 0.7063 | 0.8961 | 0.7333 |
| **locale** | **it** | **Pure** | Phi-3.5 | **50.0%** | 111.43 s | 0.5592 | 0.5872 | 0.7222 |
| **locale** | **it** | **Hybrid** | Phi-3.5 | 33.3% | **90.05 s** | **0.6158** | 0.5624 | 0.5381 |
| **locale** | **it** | **Rerank** | Phi-3.5 | 33.3% | 97.11 s | 0.6151 | 0.5589 | **0.8667** |
| **locale** | **it** | **Graph** | Phi-3.5 | 26.7% | 124.41 s | 0.4102 | **0.7037** | **0.8667** |

---

### 📈 Plots and Telemetry
All analytical charts and metric plots are stored in [thesis_report/images](thesis_report/images/):
- **RAGAS Metrics:** ![ragas_strategie.png](thesis_report/images/png/ragas_strategie.png)
- **LLM Accuracy (YES/NO):** ![accuracy_strategie.png](thesis_report/images/png/accuracy_strategie.png)
- **Retrieval Latencies:** ![tempo_medio_retrieval_metodi_it.png](thesis_report/images/png/tempo_medio_retrieval_metodi_it.png)
![tempo_medio_retrieval_en.png](thesis_report/images/png/tempo_medio_retrieval_en.png)
- **Cloud LLM Response Times:** ![tempo_medio_risposta_llm_cloud.png](thesis_report/images/png/tempo_medio_risposta_llm_cloud.png)
- **Hit Rate by Method (Italian):** ![hit_rate_metodo_it.png](thesis_report/images/png/hit_rate_metodo_it.png)
- **Radar Benchmarks (Cloud):** ![radar_plot_en.png](thesis_report/images/png/radar_plot_en.png)
![radar_subplot_en.png](thesis_report/images/png/radar_subplot_en.png)

---

## 🗺 Roadmap

- [x] FANUC technical documentation collection and organization
- [x] Document index (`document_index.csv`)
- [x] Dual-engine extraction script (PyMuPDF + pdfplumber)
- [x] Full extraction of all 8 PDF manuals
- [x] Advanced preprocessing and text cleaning (OCR noise filter, `[Caption]` labels)
- [x] Context-aware semantic chunking (title injection, Markdown table handling, metadata)
- [x] Embedding generation — local (`BAAI/bge-m3`) and cloud (`text-embedding-3-small`)
- [x] Vector database population (ChromaDB · `langchain` collection · 700-token chunks · local + cloud)
- [x] Pure RAG pipeline (`rag_pipeline.py`) — vector search with dynamic embeddings
- [x] Hybrid RAG pipeline (`rag_pipeline_hybrid.py`) — BM25 + Vector Search (`EnsembleRetriever`)
- [x] Flexible CLI arguments (`--env`, `--chunk_size`, `--query`) with dynamic DB paths
- [x] Local LLM (LM Studio) and Cloud LLM (OpenRouter) integration
- [x] Advanced prompt engineering (separated System/Human prompts, table reading, adaptive formatting)
- [x] Streamlit UI (`src/app/app.py`) — sidebar with `env` and `chunk_size` selection
- [x] On-screen chunk debug view (preview retrieved text and metadata for each query)
- [x] LangSmith pipeline tracing configuration (`.env` variables set up)
- [x] Cloud engine (OpenRouter) set as default for the chatbot
- [x] Real-time chat response streaming
- [x] Cross-Encoder reranking integration (`rag_pipeline_rerank.py`)
- [x] GraphRAG integration for relational context expansion (`rag_pipeline_graph.py`)
- [x] Complete test dataset construction (100 Italian questions and 100 English questions)
- [x] Quantitative retrieval evaluation (Hit Rate, Precision, Recall, MRR, latency)
- [x] End-to-end evaluation with RAGAS metrics (Faithfulness, Relevancy, Precision, Recall) and LLM accuracy

---

## 📄 License

This project is distributed under the **MIT** license. See the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <i>Bachelor's Thesis Project — LLM Assistant for Industrial Maintenance</i><br>
  <b>Daniele Di Spirito, Vincenzo Zeppa</b> · 2026
</p>
