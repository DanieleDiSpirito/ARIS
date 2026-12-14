# Detailed Qualitative Benchmark by Document Layout (ARIS)

This report breaks down chunk cleanliness and quality by **original document layout type** to highlight the strengths and weaknesses of each parser.

## 📊 Category: Linear Text (Narrative / Safety Instructions)
**Reference file:** `safety_precautions.pdf`

*Documents composed of running text paragraphs, bullet lists, and very few diagrams or tables. Measures a parser's ability to avoid introducing spurious characters.*

| Method     | # Chunks | Garbage Ratio (%) | Anomalous Spacing (%) | Orphan Lines (%) | Chunks with Tables (%) | Detected Alarm Codes |
|:-----------|---------:|------------------:|----------------------:|-----------------:|-----------------------:|---------------------:|
| docling    |       42 |              0    |                  0.05 |             9.71 |                   2.38 |                    7 |
| qwen       |       36 |              0.02 |                  0    |            10.55 |                   2.78 |                    6 |
| llamaparse |       38 |              0.03 |                  0    |            17.3  |                   2.63 |                    7 |
| pdf4llm    |       40 |              0.03 |                  0    |            14.82 |                   2.5  |                    7 |
| mineru     |       26 |              0.08 |                  0    |             2.48 |                   3.85 |                    8 |
| euristico  |       60 |              0.11 |                  0    |             6.09 |                   3.33 |                   20 |

## 📊 Category: Structured Layout (Pinout Tables / Wiring Diagrams)
**Reference file:** `connections.pdf`

*Documentation dense with wiring diagrams and pin/signal tables. Measures the ability to reconstruct valid Markdown tables.*

| Method     | # Chunks | Garbage Ratio (%) | Anomalous Spacing (%) | Orphan Lines (%) | Chunks with Tables (%) | Detected Alarm Codes |
|:-----------|---------:|------------------:|----------------------:|-----------------:|-----------------------:|---------------------:|
| qwen       |      394 |              0.04 |                  0    |            12.94 |                   1.52 |                    5 |
| docling    |      106 |              0.05 |                  0.01 |            15.01 |                   3.77 |                    3 |
| pdf4llm    |      281 |              0.06 |                  0    |             8.16 |                   1.78 |                    6 |
| euristico  |      396 |              0.08 |                  0    |             7.13 |                   2.02 |                   14 |
| llamaparse |      295 |              0.09 |                  0    |            10.1  |                   1.36 |                    6 |
| mineru     |      179 |              0.12 |                  0    |             7.61 |                   1.12 |                    6 |

## 📊 Category: Technical Layout (Troubleshooting / Alarm Codes)
**Reference file:** `troubleshooting_alarms.pdf`

*Manuals dense with diagnostic codes and cause-effect tables. Measures preservation of key tokens (e.g., `SRVO-062`) and removal of orphan headings.*

| Method     | # Chunks | Garbage Ratio (%) | Anomalous Spacing (%) | Orphan Lines (%) | Chunks with Tables (%) | Detected Alarm Codes |
|:-----------|---------:|------------------:|----------------------:|-----------------:|-----------------------:|---------------------:|
| docling    |      173 |              0.01 |                  0    |            10    |                      0 |                  295 |
| pdf4llm    |      170 |              0.01 |                  0    |             1.07 |                      0 |                  309 |
| euristico  |      274 |              0.02 |                  0    |             0.62 |                      0 |                  553 |
| llamaparse |      139 |              0.03 |                  0.34 |            11.07 |                      0 |                  249 |
| qwen       |      238 |              0.03 |                  0    |            29.16 |                      0 |                  134 |
| mineru     |       52 |              0.2  |                  0    |             6.91 |                      0 |                  208 |
