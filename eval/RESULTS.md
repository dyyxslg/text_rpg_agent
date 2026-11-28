# 检索评测结果

数据集：`eval/dataset.json`（48 条记忆 / 26 条查询：词法 8、语义 12、混合 6）
Embedding：`BAAI/bge-small-zh-v1.5`（512 维，fastembed ONNX）
Reranker：`BAAI/bge-reranker-v2-m3-int8`（对 Hybrid Top-20 重排）

| 模式 | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| TF-IDF（基线） | 0.686 | 0.833 | 0.910 | 0.842 | 0.833 |
| BM25 | 0.686 | 0.833 | 0.910 | 0.842 | 0.831 |
| Dense | 0.821 | 0.878 | 0.878 | 0.902 | 0.869 |
| **Hybrid** | **0.782** | **0.833** | **0.949** | **0.892** | **0.885** |
| Hybrid-RRF | 0.705 | 0.833 | 0.910 | 0.842 | 0.839 |
| **Hybrid + Cross-Encoder** | **0.878** | **0.949** | **0.949** | **0.981** | **0.947** |

## 关键提升

Hybrid 相对 TF-IDF：

- Recall@1：0.686 → 0.782（+14.0%）
- Recall@5：0.910 → 0.949（+4.2%）
- MRR@10：0.842 → 0.892（+5.9%）
- nDCG@5：0.833 → 0.885（+6.3%）

Cross-Encoder 重排相对 Hybrid：

- **Recall@1：0.782 → 0.878（+12.3%；相对 TF-IDF 基线 +28.0%）**
- Recall@3：0.833 → 0.949（+13.8%）
- Recall@5：0.949 → 0.949（持平）
- **MRR@10：0.892 → 0.981（+9.9%）**
- nDCG@5：0.885 → 0.947（+7.0%）

Top-1 错误率从 21.8% 降到 12.2%，约减少 44%。

## 复现

```bash
# 首次运行会下载 embedding（约 100MB）与 reranker（约 570MB）
python -m eval.retrieval_eval --embedding fastembed --json eval/results/retrieval_eval.json

# 只看召回、不加载 reranker
python -m eval.retrieval_eval --embedding fastembed --no-rerank
```

## 说明

- 26 条查询是小规模人工标注集，绝对值不代表线上效果；结论主要用于**同一评测集上的方法对比**。
- 纯 Dense 的 Recall@1 高于 Hybrid，但 Recall@5 更低；Hybrid 在「排得准」与「召得全」之间更均衡。
- Reranker 只对 Top-20 候选重排，不改变召回集合，所以 Recall@5 不会下降。
