# Generic Retrieval Benchmark (RAG)

This report summarizes **RAG Retrieval** accuracy metrics (Vector, BM25, Hybrid) evaluated on the test manual.

## Execution Parameters
- **Environment**: LOCAL
- **Chunk Size**: 300 tokens
- **Number of Questions**: 3
- **Top-k Selected**: 2
- **Page Tolerance**: ±0

## Comparative Table

| Strategy      | Hit Rate@k (%) | Precision@k (%) | Recall@k (%) | MRR | Avg Time (s) | Total Time (s) |
|:--------------|---------------:|----------------:|-------------:|----:|-------------:|---------------:|
| PURE_VECTOR   |            100 |             100 |          100 |   1 |       0.1401 |           0.43 |
| PURE_BM25     |            100 |             100 |          100 |   1 |       0.0002 |           0    |
| HYBRID_SEARCH |            100 |             100 |          100 |   1 |       0.0173 |           0.05 |

---
*Report automatically generated on 2026-06-22 13:47:03.*
