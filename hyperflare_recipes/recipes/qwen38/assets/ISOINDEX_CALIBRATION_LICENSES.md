# IsoIndex Permissive Multi-Domain Calibration Corpus — Data Card & Licenses

- **Artifact:** `hyperflare_recipes/recipes/qwen38/assets/isoindex_calibration_mix.jsonl.gz` (`419.0 KiB` gzipped JSONL, `32` independent documents, `341,120` tokens via `tokenizer:Qwen/Qwen4-35B-A3B`, `1,300,659` UTF-8 chars)
- **Generated:** `2026-12-25T01:17:59Z`
- **License Guarantee:** **100% Apache-2.0 and MIT** (zero copyleft/CC-BY-SA, zero NC, zero gated repositories).
- **Leakage Guarantee:** Uses only `train` and `validation` splits; zero overlap with `MultiHopRAG`, `GovReport`, or benchmark `test` splits.

## Domain Breakdown & Default NoPE Mixture Weights

| Domain | Docs | Tokens | Default NoPE Blend Weight | License(s) | Source Dataset(s) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `prose` | 10 | 107,829 | 0.35 | Apache-2.0 | `abisee/cnn_dailymail, emozilla/pg19` |
| `code` | 10 | 121,465 | 0.30 | MIT | `SWE-bench/SWE-smith, bigcode/commitpackft+ronantakizawa/github-top-code, ronantakizawa/github-top-code` |
| `chat_tools` | 5 | 47,737 | 0.15 | Apache-2.0 | `NousResearch/hermes-function-calling-v1` |
| `math` | 3 | 26,843 | 0.10 | Apache-2.0 | `AI-MO/NuminaMath-CoT` |
| `multilingual` | 4 | 37,246 | 0.10 | Apache-2.0 | `CohereLabs/aya_dataset, OpenAssistant/oasst1` |

## Upstream Source Shards & SPDX Licenses

| Key | Hugging Face Repo | Split | Pinned File(s) | SPDX License |
| :--- | :--- | :--- | :--- | :--- |
| `pg19` | `emozilla/pg19` | `validation` | `data/validation-00000-of-00001-0f92e2337f79aeac.parquet` | `Apache-2.0` |
| `cnn_dailymail` | `abisee/cnn_dailymail` | `validation` | `3.0.0/validation-00000-of-00001.parquet` | `Apache-2.0` |
| `github_top_code` | `ronantakizawa/github-top-code` | `train` | `data/train/train-00000-of-00020.parquet`, `data/train/train-00001-of-00020.parquet` | `MIT` |
| `swe_smith` | `SWE-bench/SWE-smith` | `train` | `data/train/train-00000-of-00011.parquet` | `MIT` |
| `commitpackft_sql` | `bigcode/commitpackft` | `train` | `data/sql/data.jsonl` | `MIT` |
| `hermes_fc` | `NousResearch/hermes-function-calling-v1` | `train` | `func-calling.json`, `json-mode-agentic.json` | `Apache-2.0` |
| `numina_math` | `AI-MO/NuminaMath-CoT` | `train` | `data/train/train-00000-of-00005.parquet` | `Apache-2.0` |
| `oasst1` | `OpenAssistant/oasst1` | `train` | `data/train/train-00000-of-00001-b42a775f407cee45.parquet` | `Apache-2.0` |
| `aya_dataset` | `CohereLabs/aya_dataset` | `train` | `data/train/train-00000-of-00001.parquet` | `Apache-2.0` |
