# Data card

Licences checked against each source page on 2026-12-05, before any download. Weights are never committed.

## Datasets
| Name | Source URL | Licence | Date pulled | Filtering |
| --- | --- | --- | --- | --- |
| gretelai/synthetic_text_to_sql | https://huggingface.co/datasets/gretelai/synthetic_text_to_sql | Apache-2.0 | 2026-12-05, revision 740ab236e64503fba51be1101df7a1be83bf455d (licence checked 2026-12-05) | Eval set = the test split, keeping rows whose `sql_context` and gold SQL execute in SQLite 3.50.4 (D-2) dropping query rows whose gold result is empty or all NULL (D-7) and changes that leave the database unchanged (D-8): 3,579 of 5,851 kept (dropped: 193 context fails, 1,110 gold fails, 836 empty/NULL result, 133 no-op changes). Trivial baselines on the kept set: `SELECT 1 WHERE 0` 0.0, `SELECT 1` 4.67 (real answers of 1). Train split: 99,500 train / 500 val (seed 0). Revision pinned in configs/task.yaml. Data hash b2015433…; counts, reasons and dropped ids in results/data/gretel_manifest.json (N1.1) |

## Models
| Model | Source | Licence | Weights redistributed? |
| --- | --- | --- | --- |
| Qwen/Qwen2.5-1.5B-Instruct | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct | Apache-2.0 | No. LoRA adapters may be published (Apache-2.0 allows derivatives) |
| Qwen/Qwen2.5-0.5B-Instruct | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct | Apache-2.0 | No. Used for scaling runs and the full fine-tune |

## Test fixture
- tests/fixtures/gretel_sample/: 22 rows in the dataset's column layout, written by hand for the test suite (not copied from the dataset), so tests never need the network.

## Excluded
- Qwen2.5-3B(-Instruct): Qwen Research Licence, non-commercial (https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE).
- GSM8K: likely in Qwen pretraining, so a measured gain would not be trustworthy.
