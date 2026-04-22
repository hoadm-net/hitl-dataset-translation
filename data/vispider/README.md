---
language:
- vi
- en
license: cc-by-sa-4.0
task_categories:
- table-question-answering
- text-generation
tags:
- text-to-sql
- vietnamese
- spider
- nl2sql
pretty_name: ViSpider
size_categories:
- 10K<n<100K
---

# ViSpider — Vietnamese Spider Benchmark

ViSpider is a Vietnamese translation of the [Spider](https://yale-lily.github.io/spider) Text-to-SQL benchmark (Yu et al., EMNLP 2018), produced using a Human-in-the-Loop (HITL) translation pipeline.

## Dataset Description

| Split | Items |
|-------|-------|
| Train | 8,659 |
| Dev | 1,034 |
| Test | 2,147 |
| **Total** | **11,840** |

Each item contains the original English question alongside a Vietnamese translation (`question_vi`), the gold SQL query, and provenance metadata.

## Schema

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Unique item identifier (`spider-{split}-XXXXX`) |
| `db_id` | string | Database identifier |
| `question` | string | Original English natural language question |
| `query` | string | Gold SQL query |
| `sql_class` | string | SQL complexity class (e.g. `JOIN`, `AGG_ONLY`, `NESTED`) |
| `question_vi` | string | Vietnamese translation of the question |
| `translation_method` | string | Translation provenance: `human`, `gpt`, or `oss` |

## Translation Methods

| Method | Items (train) | Description |
|--------|--------------|-------------|
| `human` | 1,299 | Phase 2 human annotation — highest quality L3 gold |
| `gpt` | 2,165 | Phase 3/4 GPT few-shot with human exemplars |
| `oss` | 5,195 | Phase 4 fine-tuned Qwen2.5-7B-Instruct translator |

## Translation Pipeline

ViSpider was produced by the HITL (Human-in-the-Loop) pipeline:

1. **Phase 2 — Human annotation (seed):** 1,299 items annotated via Label Studio with quality filtering (L3 gold, bt_sim ≥ threshold).
2. **Phase 3 — GPT few-shot translation:** Remaining train items translated using GPT with human seed as few-shot exemplars; 5 iterative rounds to find optimal seed ratio (k\*=15%).
3. **Phase 4 — Fine-tuned OSS translation:** `Qwen2.5-7B-Instruct` fine-tuned with QLoRA on the hybrid corpus; translates remaining 5,195 train items + all dev/test.
4. **Phase 5 — Downstream validation:** Zero-shot `Qwen2.5-Coder-7B-Instruct` NL2SQL evaluation confirms hybrid translations are statistically equivalent to full-GPT translations (TOST ε=3pp, p≈0).

## Quality

Phase 5 downstream NL2SQL evaluation (zero-shot `Qwen2.5-Coder-7B-Instruct`):

| System | Execution Accuracy |
|--------|-------------------|
| Full-GPT translations (GPT R5, 15% human seed) | 0.7427 |
| Hybrid OSS translations (ViSpider dev) | 0.7050 |
| Gap | −0.0377 — **EQUIVALENT** (TOST ε=0.03, p≈0) |

## Related Resources

- **ViSpider translator model:** [hoadm/qwen25-spider-translator-vi](https://huggingface.co/hoadm/qwen25-spider-translator-vi)
- **ViSpider sister dataset:** [hoadm/vibird](https://huggingface.co/datasets/hoadm/vibird)
- **Original Spider:** [taoyds/spider](https://github.com/taoyds/spider)
- **Source code:** [hoadm-net/hitl-dataset-translation](https://github.com/hoadm-net/hitl-dataset-translation)

## Citation

If you use ViSpider in your work, please cite both this dataset and the original Spider benchmark:

```bibtex
@dataset{dinh2026vispider,
  author    = {Hòa Đinh},
  title     = {{ViSpider}: Vietnamese Translation of the Spider Text-to-SQL Benchmark},
  year      = {2026},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/datasets/hoadm/vispider}
}

@inproceedings{yu2018spider,
  title     = {Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task},
  author    = {Yu, Tao and Zhang, Rui and Yang, Kai and Yasunaga, Michihiro and Wang, Dongxu and Li, Zifan and Ma, James and Li, Irene and Yao, Qingning and Roman, Shanelle and Zhang, Zilin and Radev, Dragomir},
  booktitle = {Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing},
  year      = {2018},
  url       = {https://aclanthology.org/D18-1425}
}
```

## License

This dataset is released under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), following the license of the original Spider benchmark.
