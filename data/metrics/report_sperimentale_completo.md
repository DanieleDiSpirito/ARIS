# Full Experimental Catalog of Tests and Metrics (Chapter 4)

This catalog collects and unifies all telemetry, quantitative benchmarks, and qualitative analyses produced during the **Chapter 4** experiments for the ARIS Bachelor's thesis (focused on document ingestion, indexing, and retrieval).

---

## 🛠️ SECTION 1: Hardware Benchmark and Resource Consumption (Scaling)

The following measurements record runtime and absolute peak RAM and VRAM usage during PDF loading and extraction for each parser, evaluated across documents of varying lengths to measure scalability (captured using Peak Working Set tracking).

| Parser     | File                                   | Time (s) | RAM (MB) | VRAM (MB) | Execution Type                     |
|:-----------|:---------------------------------------|---------:|---------:|----------:|:-----------------------------------|
| Docling    | `checks_maintenance.pdf` (1 page)      |     3.6  |  2064.26 |    442.82 | Local (CUDA PyTorch GPU)           |
| Docling    | `overview_configuration.pdf` (33 pages)|     5.42 |  2433.29 |    774.32 | Local (CUDA PyTorch GPU)           |
| Docling    | `safety_precautions.pdf` (13 pages)    |     6.79 |  2765.77 |   1189.7  | Local (CUDA PyTorch GPU)           |
| Docling    | `test_telemetry.pdf` (1 page)          |     1.66 |  2765.77 |   1006.36 | Local (CUDA PyTorch GPU)           |
| Llamaparse | `checks_maintenance.pdf` (1 page)      |     3.64 |   925.14 |      0    | Cloud API                          |
| Llamaparse | `overview_configuration.pdf` (33 pages)|    31.3  |   925.14 |      0    | Cloud API                          |
| Llamaparse | `safety_precautions.pdf` (13 pages)    |    41.03 |   925.14 |      0    | Cloud API                          |
| Llamaparse | `test_telemetry.pdf` (1 page)          |     5.25 |   925.14 |      0    | Cloud API                          |
| Mineru     | `checks_maintenance.pdf` (1 page)      |    44.37 |   503.1  |      0    | Local CLI (magic-pdf)              |
| Mineru     | `overview_configuration.pdf` (33 pages)|   121.5  |   503.1  |      0    | Local CLI (magic-pdf)              |
| Mineru     | `safety_precautions.pdf` (13 pages)    |    36.11 |   503.1  |      0    | Local CLI (magic-pdf)              |
| Mineru     | `test_telemetry.pdf` (1 page)          |    17.98 |   503.1  |      0    | Local CLI (magic-pdf)              |
| Pdf4llm    | `checks_maintenance.pdf` (1 page)      |     0.2  |   770.42 |      0    | Local (CPU PyMuPDF)                |
| Pdf4llm    | `overview_configuration.pdf` (33 pages)|     3.9  |   855.2  |      0    | Local (CPU PyMuPDF)                |
| Pdf4llm    | `safety_precautions.pdf` (13 pages)    |     3.67 |   876.36 |      0    | Local (CPU PyMuPDF)                |
| Pdf4llm    | `test_telemetry.pdf` (1 page)          |     0.17 |   876.36 |      0    | Local (CPU PyMuPDF)                |
| Qwen       | `checks_maintenance.pdf` (1 page)      |    13.19 |   904.04 |   5456.37 | Local GPU (Transformers Qwen2-VL)  |
| Qwen       | `overview_configuration.pdf` (33 pages)|   100    |   925.14 |   5456.37 | Local GPU (Transformers Qwen2-VL)  |
| Qwen       | `safety_precautions.pdf` (13 pages)    |   251.72 |   908.54 |   5456.37 | Local GPU (Transformers Qwen2-VL)  |
| Qwen       | `test_telemetry.pdf` (1 page)          |    18.52 |   901.6  |   5456.37 | Local GPU (Transformers Qwen2-VL)  |

---

## 📊 SECTION 2: Qualitative Analysis by Layout Type

### Category: Linear Text (Narrative / Safety Instructions)
**Reference file:** `safety_precautions.pdf`

| Method     | # Chunks | Garbage Ratio (%) | Anomalous Spacing (%) | Orphan Lines (%) | Chunks with Tables (%) | Detected Alarm Codes |
|:-----------|---------:|------------------:|----------------------:|-----------------:|-----------------------:|---------------------:|
| docling    |       42 |              0    |                  0.05 |             9.71 |                   2.38 |                    7 |
| qwen       |       36 |              0.02 |                  0    |            10.55 |                   2.78 |                    6 |
| llamaparse |       38 |              0.03 |                  0    |            17.3  |                   2.63 |                    7 |
| pdf4llm    |       40 |              0.03 |                  0    |            14.82 |                   2.5  |                    7 |
| mineru     |       26 |              0.08 |                  0    |             2.48 |                   3.85 |                    8 |
| euristico  |       60 |              0.11 |                  0    |             6.09 |                   3.33 |                   20 |

### Category: Structured Layout (Pinout Tables / Wiring Diagrams)
**Reference file:** `connections.pdf`

| Method     | # Chunks | Garbage Ratio (%) | Anomalous Spacing (%) | Orphan Lines (%) | Chunks with Tables (%) | Detected Alarm Codes |
|:-----------|---------:|------------------:|----------------------:|-----------------:|-----------------------:|---------------------:|
| qwen       |      394 |              0.04 |                  0    |            12.94 |                   1.52 |                    5 |
| docling    |      106 |              0.05 |                  0.01 |            15.01 |                   3.77 |                    3 |
| pdf4llm    |      281 |              0.06 |                  0    |             8.16 |                   1.78 |                    6 |
| euristico  |      396 |              0.08 |                  0    |             7.13 |                   2.02 |                   14 |
| llamaparse |      295 |              0.09 |                  0    |            10.1  |                   1.36 |                    6 |
| mineru     |      179 |              0.12 |                  0    |             7.61 |                   1.12 |                    6 |

### Category: Technical Layout (Troubleshooting / Alarm Codes)
**Reference file:** `troubleshooting_alarms.pdf`

| Method     | # Chunks | Garbage Ratio (%) | Anomalous Spacing (%) | Orphan Lines (%) | Chunks with Tables (%) | Detected Alarm Codes |
|:-----------|---------:|------------------:|----------------------:|-----------------:|-----------------------:|---------------------:|
| docling    |      173 |              0.01 |                  0    |            10    |                      0 |                  295 |
| pdf4llm    |      170 |              0.01 |                  0    |             1.07 |                      0 |                  309 |
| euristico  |      274 |              0.02 |                  0    |             0.62 |                      0 |                  553 |
| llamaparse |      139 |              0.03 |                  0.34 |            11.07 |                      0 |                  249 |
| qwen       |      238 |              0.03 |                  0    |            29.16 |                      0 |                  134 |
| mineru     |       52 |              0.2  |                  0    |             6.91 |                      0 |                  208 |

---

## 🔬 SECTION 3: Retrieval Stage Evaluation (Phases A, B, C, D)

The following tables summarize semantic retrieval performance on the 100-question Italian test set for the baseline experimental phases.

### PHASE A: Parsing Engine Comparison (Baseline: 700 tokens, Local BGE-M3)

#### 1. Pure Vector Retrieval
| DB Name                      | Hit Rate@3 (%) | Precision@3 (%) | Recall@3 (%) |    MRR | Avg Time (s) |
|:-----------------------------|---------------:|----------------:|-------------:|-------:|-------------:|
| chroma_docling_locale_700    |             53 |           29.33 |           53 | 0.4783 |       0.025  |
| chroma_euristico_locale_700  |             68 |           47.33 |           68 | 0.6067 |       0.0224 |
| chroma_llamaparse_locale_700 |             67 |           32.33 |           67 | 0.595  |       0.0242 |
| chroma_locale_700            |             68 |           47.33 |           68 | 0.6067 |       0.2587 |
| chroma_mineru_locale_700     |             65 |           28.67 |           65 | 0.5683 |       0.2276 |
| chroma_pdf4llm_locale_700    |             71 |           36.67 |           71 | 0.6417 |       0.2434 |
| chroma_qwen_locale_700       |             60 |           27.67 |           60 | 0.535  |       0.2041 |

#### 2. Hybrid Retrieval (Hybrid Search)
| DB Name                      | Hit Rate@3 (%) | Precision@3 (%) | Recall@3 (%) |    MRR | Avg Time (s) |
|:-----------------------------|---------------:|----------------:|-------------:|-------:|-------------:|
| chroma_docling_locale_700    |             55 |           30.67 |           55 | 0.4833 |       0.0338 |
| chroma_euristico_locale_700  |             69 |           31    |           69 | 0.6217 |       0.0274 |
| chroma_llamaparse_locale_700 |             67 |           32.67 |           67 | 0.57   |       0.0266 |
| chroma_locale_700            |             68 |           47.33 |           68 | 0.6067 |       0.2451 |
| chroma_mineru_locale_700     |             65 |           30    |           65 | 0.5617 |       0.2694 |
| chroma_pdf4llm_locale_700    |             71 |           36.67 |           71 | 0.6167 |       0.2645 |
| chroma_qwen_locale_700       |             59 |           26.67 |           59 | 0.5067 |       0.0294 |

---

### PHASE B: Chunk Size Sensitivity Analysis (Parser: `pdf4llm`, Local BGE-M3)

#### 1. Pure Vector Retrieval
| DB Name                    | Hit Rate@3 (%) | Precision@3 (%) | Recall@3 (%) |    MRR | Avg Time (s) |
|:---------------------------|---------------:|----------------:|-------------:|-------:|-------------:|
| chroma_pdf4llm_locale_300  |             69 |           36.67 |           69 | 0.6067 |       0.0298 |
| chroma_pdf4llm_locale_700  |             71 |           36.67 |           71 | 0.6417 |       0.022  |
| chroma_pdf4llm_locale_1000 |             71 |           35.67 |           71 | 0.6267 |       0.0241 |

#### 2. Hybrid Retrieval
| DB Name                    | Hit Rate@3 (%) | Precision@3 (%) | Recall@3 (%) |    MRR | Avg Time (s) |
|:---------------------------|---------------:|----------------:|-------------:|-------:|-------------:|
| chroma_pdf4llm_locale_300  |             68 |           37    |           68 | 0.6017 |       0.0266 |
| chroma_pdf4llm_locale_700  |             71 |           36.67 |           71 | 0.6167 |       0.0232 |
| chroma_pdf4llm_locale_1000 |             70 |           36    |           70 | 0.61   |       0.0263 |

---

### PHASE C: Embedding Model Impact (Local vs. Cloud, `pdf4llm`, 700 tokens)

#### 1. Pure Vector Retrieval
| DB Name                   | Hit Rate@3 (%) | Precision@3 (%) | Recall@3 (%) |    MRR | Avg Time (s) |
|:--------------------------|---------------:|----------------:|-------------:|-------:|-------------:|
| chroma_pdf4llm_locale_700 |             71 |           36.67 |           71 | 0.6417 |       0.022  |
| chroma_pdf4llm_cloud_700  |             68 |           34.67 |           68 | 0.5733 |       0.3472 |

#### 2. Hybrid Retrieval
| DB Name                   | Hit Rate@3 (%) | Precision@3 (%) | Recall@3 (%) |    MRR | Avg Time (s) |
|:--------------------------|---------------:|----------------:|-------------:|-------:|-------------:|
| chroma_pdf4llm_locale_700 |             71 |           36.67 |           71 | 0.6167 |       0.0232 |
| chroma_pdf4llm_cloud_700  |             68 |              35 |           68 | 0.5867 |       0.2077 |

---

### PHASE D: Search Strategy Comparison (`pdf4llm`, 700 tokens, Local BGE-M3)

| Strategy | Hit Rate@3 (%) | Precision@3 (%) | Recall@3 (%) | MRR | Avg Time (s) |
|:---|---:|---:|---:|---:|---:|
| **PURE_BM25 (Lexical)** | 30.0 | 13.0 | 30.0 | 0.2200 | 0.0015 |
| **PURE_VECTOR (Dense BGE-M3)** | 71.0 | 36.67 | 71.0 | 0.6417 | 0.0220 |
| **HYBRID_SEARCH (Hybrid)** | 71.0 | 36.67 | 71.0 | 0.6167 | 0.0232 |

---

## 🔬 SECTION 4: Advanced Retrieval Strategies (Reranking and GraphRAG)

The following results compare advanced retrieval strategies — **Re-ranking (Cross-Encoder)** and **GraphRAG (Relational Graph)** — applied to 700-token databases.

### PHASE E: Advanced Strategy Evaluation (`k=3`)

#### 1. Reranking on Cloud DBs (`text-embedding-3-small` + BM25 + Cross-Encoder)
| DB Name                    | Hit Rate@3 (%) | Precision@3 (%) | Recall@3 (%) |    MRR | Avg Time (s) |
|:---------------------------|---------------:|----------------:|-------------:|-------:|-------------:|
| chroma_euristico_cloud_700 |             75 |            25.8 |           75 | 0.6427 |       1.6356 |
| chroma_pdf4llm_cloud_700   |             76 |            27.2 |           76 | 0.6373 |       3.0101 |

#### 2. Reranking on Local DBs (`BGE-M3` + BM25 + Cross-Encoder)
| DB Name                      | Hit Rate@3 (%) | Precision@3 (%) | Recall@3 (%) |    MRR | Avg Time (s) |
|:-----------------------------|---------------:|----------------:|-------------:|-------:|-------------:|
| chroma_euristico_locale_700  |             69 |           34    |           69 | 0.635  |       0.0673 |
| chroma_pdf4llm_locale_700    |             73 |           37.67 |           73 | 0.6383 |       0.0962 |
| chroma_docling_locale_700    |             53 |           27.67 |           53 | 0.4633 |       0.0862 |
| chroma_llamaparse_locale_700 |             68 |           33    |           68 | 0.5833 |       0.089  |
| chroma_mineru_locale_700     |             69 |           30.33 |           69 | 0.605  |       0.0888 |
| chroma_qwen_locale_700       |             57 |           26.67 |           57 | 0.5183 |       0.078  |

#### 3. GraphRAG on Cloud DBs (`text-embedding-3-small` + BM25 + Graph)
| DB Name                    | Hit Rate@3 (%) | Precision@3 (%) | Recall@3 (%) |    MRR | Avg Time (s) |
|:---------------------------|---------------:|----------------:|-------------:|-------:|-------------:|
| chroma_euristico_cloud_700 |             79 |            29.2 |           79 | 0.719  |       2.9036 |
| chroma_pdf4llm_cloud_700   |             83 |            33.6 |           83 | 0.7492 |       3.039  |

#### 4. GraphRAG on Local DBs (`BGE-M3` + BM25 + Graph Expansion + Cross-Encoder)
| DB Name                      | Hit Rate@3 (%) | Precision@3 (%) | Recall@3 (%) |    MRR | Avg Time (s) |
|:-----------------------------|---------------:|----------------:|-------------:|-------:|-------------:|
| chroma_euristico_locale_700  |             70 |           36.33 |           70 | 0.62   |       0.1089 |
| chroma_pdf4llm_locale_700    |             70 |           38    |           70 | 0.6217 |       0.1125 |
| chroma_docling_locale_700    |             52 |           29.67 |           52 | 0.4667 |       0.1052 |
| chroma_llamaparse_locale_700 |             66 |           33    |           66 | 0.5817 |       0.1138 |
| chroma_mineru_locale_700     |             66 |           30.33 |           66 | 0.5883 |       0.1188 |
| chroma_qwen_locale_700       |             55 |           27    |           55 | 0.5033 |       0.0989 |

---

## 🌎 SECTION 5: Multilingual Evaluation (English Test Set — EN)

To assess performance in a native monolingual setting, retrieval strategies were also evaluated on the 100-question English test set (fixed 700-token chunk size).

### PHASE F: English Retrieval Benchmark (100 questions, `k=3`)

| DB Name                     | Strategy | Hit Rate@3 (%) | Precision@3 (%) | Recall@3 (%) |    MRR | Avg Time (s) |
|:----------------------------|:---------|---------------:|----------------:|-------------:|-------:|-------------:|
| chroma_pdf4llm_locale_700   | Vector   |             75 |           38    |           75 | 0.6667 |       0.0259 |
| chroma_pdf4llm_locale_700   | Hybrid   |             75 |           37.67 |           75 | 0.6833 |       0.0281 |
| chroma_pdf4llm_locale_700   | Rerank   |             79 |           41.33 |           79 | 0.7183 |       0.0944 |
| chroma_pdf4llm_locale_700   | Graph    |             78 |           41.33 |           78 | 0.7133 |       0.111  |
| chroma_pdf4llm_cloud_700    | Vector   |             73 |           38.67 |           73 | 0.6417 |       0.4253 |
| chroma_pdf4llm_cloud_700    | Hybrid   |             72 |           39    |           72 | 0.6483 |       0.4237 |
| chroma_pdf4llm_cloud_700    | Rerank   |             83 |           43.33 |           83 | 0.75   |       0.7959 |
| chroma_pdf4llm_cloud_700    | Graph    |             81 |           43.67 |           81 | 0.7517 |       0.484  |
| chroma_euristico_locale_700 | Vector   |             68 |           48    |           68 | 0.6067 |       0.0262 |
| chroma_euristico_locale_700 | Hybrid   |             73 |           34    |           73 | 0.6917 |       0.0304 |
| chroma_euristico_locale_700 | Rerank   |             78 |           37.33 |           78 | 0.715  |       0.0644 |
| chroma_euristico_locale_700 | Graph    |             75 |           38.67 |           75 | 0.71   |       0.1056 |
| chroma_euristico_cloud_700  | Vector   |             68 |           36.67 |           68 | 0.62   |       0.468  |
| chroma_euristico_cloud_700  | Hybrid   |             68 |           36.67 |           68 | 0.62   |       0.3293 |
| chroma_euristico_cloud_700  | Rerank   |             72 |           36.67 |           72 | 0.6867 |       0.3829 |
| chroma_euristico_cloud_700  | Graph    |             75 |           39    |           75 | 0.71   |       0.6579 |

---
*Unified catalog automatically generated on July 2, 2026 in `data/metrics/report_sperimentale_completo.md`.*
