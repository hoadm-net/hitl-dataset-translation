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
- bird
- nl2sql
pretty_name: ViBIRD
size_categories:
- 10K<n<100K
---

# ViBIRD — Vietnamese BIRD Benchmark

ViBIRD is a Vietnamese translation of the [BIRD](https://bird-bench.github.io/) Text-to-SQL benchmark (Li et al., NeurIPS 2023). Both the `question` and `evidence` fields are translated into Vietnamese.

## Splits

| Split | Items |
|-------|------:|
| Train | 9,428 |
| Dev   | 1,534 |
| **Total** | **10,962** |

## Schema

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Unique identifier (`bird-{split}-XXXXX`) |
| `db_id` | string | Database identifier |
| `question` | string | Original English question |
| `evidence` | string | Original English evidence (domain knowledge) |
| `SQL` | string | Gold SQL query |
| `sql_class` | string | SQL complexity class |
| `difficulty` | string | `simple` / `moderate` / `challenging` (dev only) |
| `question_vi` | string | Vietnamese translation of the question |
| `evidence_vi` | string | Vietnamese translation of the evidence |
| `translation_method` | string | `human` · `gpt` · `oss` |

## Translation breakdown (train)

| Method | Items | Source |
|--------|------:|--------|
| `human` | 1,415 | Human annotators |
| `gpt`   | 2,357 | GPT few-shot translation |
| `oss`   | 5,656 | Fine-tuned Qwen2.5-7B dual-field translator |

## Related

- Translator model: [hoadm/qwen25-bird-translator-vi](https://huggingface.co/hoadm/qwen25-bird-translator-vi)
- Sister dataset: [hoadm/vispider](https://huggingface.co/datasets/hoadm/vispider)
- Source code: [hoadm-net/hitl-dataset-translation](https://github.com/hoadm-net/hitl-dataset-translation)

## Citation

```bibtex
@article{li2024bird,
  title     = {Can LLM Already Serve as a Database Interface? A Big Bench for Large-Scale Database Grounded Text-to-SQLs},
  author    = {Li, Jinyang and Hui, Binyuan and Qu, Ge and Yang, Jiaxi and Li, Binhua and Li, Bowen and Wang, Bailin and Qin, Bowen and Geng, Ruiying and Huo, Nan and others},
  journal   = {Advances in Neural Information Processing Systems},
  volume    = {36},
  year      = {2024},
  url       = {https://arxiv.org/abs/2305.03111}
}
```

## License

[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
