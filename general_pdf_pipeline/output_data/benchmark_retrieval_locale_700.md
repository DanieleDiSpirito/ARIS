# Generic Retrieval Benchmark (RAG)

This report summarizes **RAG Retrieval** accuracy metrics (Vector, BM25, Hybrid) evaluated on the test manual.

## Execution Parameters
- **Environment**: LOCAL
- **Chunk Size**: 700 tokens
- **Number of Questions**: 9
- **Top-k Selected**: 3
- **Page Tolerance**: ±1

## Comparative Table

| Strategy      | Hit Rate@k (%) | Precision@k (%) | Recall@k (%) |    MRR | Avg Time (s) | Total Time (s) |
|:--------------|---------------:|----------------:|-------------:|-------:|-------------:|---------------:|
| PURE_VECTOR   |            100 |           66.67 |          100 | 0.9444 |       0.0572 |           0.52 |
| PURE_BM25     |            100 |           62.96 |          100 | 1      |       0.0005 |           0.01 |
| HYBRID_SEARCH |            100 |           74.07 |          100 | 1      |       0.0166 |           0.15 |

---
*Report automatically generated on 2026-06-22 15:33:56.*
