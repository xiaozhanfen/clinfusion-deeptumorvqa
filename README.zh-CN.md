# ClinFusion 在 DeepTumorVQA 上的评测

[English](README.md)

在 DeepTumorVQA v2 官方 10,000 道选择题上评测 ClinFusion-8B。模型读取原生三维 CT，比较公开起点与两种规模的 LoRA 微调。

## 结果

| 设置 | 总体 | 识别 | 测量 | 视觉推理 | 医学推理 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 零样本 | 39.26% | 60.26% | 26.40% | 36.87% | 35.69% |
| LoRA SFT，30K 道训练题 | 67.71% | 72.02% | 68.37% | 66.61% | 64.77% |
| LoRA SFT，422,904 道训练题 | **70.16%** | **76.12%** | **72.66%** | 66.53% | **68.87%** |
| 题数 | 10,000 | 2,023 | 2,023 | 4,049 | 1,905 |

训练规模从 30K 题增至 422,904 题，总体准确率提高 2.45 个百分点，视觉推理分数基本持平。[机器可读汇总](results.json)

## 评测协议

1. 使用 DeepTumorVQA v2 官方选择题并保留原选项顺序。原生三维 CT 经过 ClinFusion 的体积预处理。
2. 比较公开的 ClinFusion-8B 起点与两版 LoRA。30K 版使用 1,669 个训练病例，422,904 题版使用 8,266 个训练病例。原运行报告记载，训练排除了官方评测的 991 个病例。
3. 用贪心解码生成终答，在完整的 10,000 题分母上计分。原运行记录的非法选项输出为零，每种设置使用一个记录的随机种子。

本发布版提供汇总结果。模型和数据请从官方源获取，大文件走直连或合适的镜像。

## 运行冒烟评测

将 [ClinFusion 的 `2db9d00` 版本](https://github.com/alibaba-damo-academy/ClinFusion/tree/2db9d000f52479b42be75c952c1bac17d4868d07)检出到 `ClinFusion/`。在 `env/` 安装其依赖和 [DeepTumorVQA v2 的 `1df7460` 版本](https://github.com/Schuture/DeepTumorVQA/tree/1df7460db6b95a4fc550bf34d75571057e1d4c4b)。将模型和预处理依赖放入 `cache/models/`，将 `DTVQA_DATA` 指向数据目录。[SDPA 补丁](scripts/clinfusion-sdpa.patch)对齐历史评测使用的注意力后端。

```bash
git -C ClinFusion apply ../scripts/clinfusion-sdpa.patch
ln -s ../cache ClinFusion/cache
env/bin/python scripts/run_zeroshot.py --seed 0 --limit 20 --data-dir "$DTVQA_DATA"
```

去掉 `--limit` 即可评测全量基准。公开版包含 [LoRA 训练器](scripts/sft_lora.py)、[训练数据构建脚本](scripts/build_sft_data.py)和[预测评分器](scripts/score_predictions.py)。422,904 题的原始抽样命令未留存，重新构建时得到的题单可能有差异。检查点、逐例预测和训练数据需要另行获取或生成。

## 来源

- [ClinFusion 代码](https://github.com/alibaba-damo-academy/ClinFusion)和 [ClinFusion-8B 模型卡](https://huggingface.co/Alibaba-DAMO-Academy/ClinFusion-8B)
- [DeepTumorVQA 论文](https://arxiv.org/abs/2605.09679)和 [DeepTumorVQA v2 数据及许可](https://huggingface.co/datasets/tumor-vqa/DeepTumorVQA_2.0#license)
