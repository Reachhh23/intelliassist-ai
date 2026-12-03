# IntelliAssist AI - Evaluation Results

- Embeddings: TF-IDF + LSA (offline)
- Answer engine: Free (offline)
- Documents: 4 (17 chunks), indexed in 0.15s
- Questions: 16 answerable + 2 out-of-scope, top-k = 4

| Search mode | Hit@1 | Hit@4 | MRR | Answer accuracy | Abstention (out-of-scope) | Avg latency (s) |
|---|---|---|---|---|---|---|
| hybrid | 100% | 100% | 1.00 | 88% | 2/2 | 0.002 |
| semantic | 100% | 100% | 1.00 | 88% | 2/2 | 0.002 |
| keyword | 100% | 100% | 1.00 | 88% | 2/2 | 0.001 |

Hit@1 / Hit@k: correct passage ranked first / in top k. MRR: mean reciprocal rank.
Answer accuracy: expected fact appears in the final answer.
Per-question results: details.csv