# ClinFusion on DeepTumorVQA

[Chinese](README.zh-CN.md)

This benchmark evaluates ClinFusion-8B on the 10,000-question DeepTumorVQA v2 multiple-choice test. The model reads native 3D CT volumes. We compare the released checkpoint with LoRA fine-tuning at two training scales.

## Results

| Setting | Overall | Recognition | Measurement | Visual reasoning | Medical reasoning |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero-shot | 39.26% | 60.26% | 26.40% | 36.87% | 35.69% |
| LoRA SFT, 30K questions | 67.71% | 72.02% | 68.37% | 66.61% | 64.77% |
| LoRA SFT, 422,904 questions | **70.16%** | **76.12%** | **72.66%** | 66.53% | **68.87%** |
| Questions | 10,000 | 2,023 | 2,023 | 4,049 | 1,905 |

Expanding the training set from 30K to 422,904 questions raised overall accuracy by 2.45 percentage points. Visual reasoning was nearly unchanged across the two fine-tuning runs. [Machine-readable results](results.json)

## Evaluation protocol

1. Use the official DeepTumorVQA v2 multiple-choice test with its original option order. Use the released CTs as volumetric input to the ClinFusion processor.
2. Compare the published ClinFusion-8B checkpoint with LoRA adapters trained on 30K questions from 1,669 cases or 422,904 questions from 8,266 cases. The archived run reports excluding the 991 benchmark cases from training.
3. Decode greedily and score the final choice on the complete 10,000-question denominator. The archived runs report zero invalid choice tokens. The experiments use one recorded seed per setting.

This release contains aggregate results. Obtain the dataset and base model from their official releases. Use a direct connection or a suitable mirror for large downloads.

## Reproduce a smoke run

Check out [ClinFusion at `2db9d00`](https://github.com/alibaba-damo-academy/ClinFusion/tree/2db9d000f52479b42be75c952c1bac17d4868d07) as `ClinFusion/`. Set up `env/` with its dependencies and install [DeepTumorVQA v2 at `1df7460`](https://github.com/Schuture/DeepTumorVQA/tree/1df7460db6b95a4fc550bf34d75571057e1d4c4b). Place the model and its processor dependencies under `cache/models/` and set `DTVQA_DATA` to the dataset directory. The included [SDPA patch](scripts/clinfusion-sdpa.patch) reproduces the attention backend used in the archived runs.

```bash
git -C ClinFusion apply ../scripts/clinfusion-sdpa.patch
ln -s ../cache ClinFusion/cache
env/bin/python scripts/run_zeroshot.py --seed 0 --limit 20 --data-dir "$DTVQA_DATA"
```

Omit `--limit` for the full benchmark. The release includes a [LoRA trainer](scripts/sft_lora.py), [training-data builder](scripts/build_sft_data.py), and [prediction scorer](scripts/score_predictions.py). The exact 422,904-question sampling command was not recorded, so rebuilding the training input can yield a different sample manifest. Checkpoints, case-level predictions, and training data must be obtained or regenerated separately.

## Sources

- [ClinFusion code](https://github.com/alibaba-damo-academy/ClinFusion) and [ClinFusion-8B model card](https://huggingface.co/Alibaba-DAMO-Academy/ClinFusion-8B)
- [DeepTumorVQA paper](https://arxiv.org/abs/2605.09679) and [DeepTumorVQA v2 dataset and license](https://huggingface.co/datasets/tumor-vqa/DeepTumorVQA_2.0#license)
