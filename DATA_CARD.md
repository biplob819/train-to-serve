# Data card

Licences checked against each source page on 2026-12-05, before any download. Weights are never committed.

## Datasets
| Name | Source URL | Licence | Date pulled | Filtering |
| --- | --- | --- | --- | --- |
| gretelai/synthetic_text_to_sql | https://huggingface.co/datasets/gretelai/synthetic_text_to_sql | Apache-2.0 | not pulled yet (licence checked 2026-12-05) | Eval set filtered to rows whose `sql_context` and gold SQL execute in SQLite; the count kept is recorded at N1.1 |

## Models
| Model | Source | Licence | Weights redistributed? |
| --- | --- | --- | --- |
| Qwen/Qwen2.5-1.5B-Instruct | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct | Apache-2.0 | No. LoRA adapters may be published (Apache-2.0 allows derivatives) |
| Qwen/Qwen2.5-0.5B-Instruct | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct | Apache-2.0 | No. Used for scaling runs and the full fine-tune |

## Excluded
- Qwen2.5-3B(-Instruct): Qwen Research Licence, non-commercial (https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE).
- GSM8K: likely in Qwen pretraining, so a measured gain would not be trustworthy.
