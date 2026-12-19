# 1.6.0 评估记录

以下评估在 ReSieve 1.5.0 基础上，纳入 2026-12-19 多端汇集并清洗去重的新一批域内样本（原始 25,967 条筛选清洗为 5,609 条唯一高纯度样本，含 64 条去重后人工核对误杀纠偏与漏检金标），结合 `Chinese-Spam-Dataset` 公开防遗忘回放与简繁/黑产插字对抗增强，在 NVIDIA L4 GPU 上完成保守 1-epoch 增量微调后取得，内部模型版本为 `2026-12-19.1`。采用第 `r5-s1` 阶段、第 1 个 epoch 的权重（`lr=5e-6`），推广阈值为 `0.96`。输入、分窗和类别顺序见[推理说明](inference.md)。

## 文字分类（1.5.0 基线 vs 1.6.0，阈值 `0.96`）

| 检查 | 1.5.0 基线 | 1.6.0 实测 | 怎样理解 |
| --- | --- | --- | --- |
| 域内留出验证集（500 条，有效 498 条，模板分组零重叠） | TP 224、FP 16、FN 26、TN 232；precision 93.33%，recall 89.60%，FPR 6.45% | TP 222、FP 4、FN 28、TN 244；precision **98.23%**，recall **88.80%**，FPR **1.61%** | 误杀从 16 条大幅压降至 4 条（FPR 降幅 75%）；`0.90` 档召回达 94.80% |
| 公开回放防遗忘集（`Chinese-Spam-Dataset` 留出 1,000 条） | TP 375、FP 2、FN 125、TN 498；precision 99.47%，recall 75.00%，FPR 0.40% | TP 348、FP 0、FN 152、TN 500；precision **100.00%**，recall **69.60%**，FPR **0.00%** | 公开正常类实现 **0 误杀**（0/500），防止增量微调导致误判漂移 |
| 人工核对专项集（严格留出 26 条 / 全量 64 条金标） | 留出 26 条：TP 10/18、FP 3/8（precision 76.92%）；全量 64 条：precision 75.86%、recall 50.00%、FPR 35.00% | 留出 26 条（未见选型）：误杀纠偏 **7/7**、混合正文 **1/1**（0 FP）；最终导出：留出 TP **12/18**、FP **0/8**（precision **100.00%**）；全量 precision **92.59%**、recall **56.82%**、FPR **10.00%** | 彻底消除入群验证、欢迎消息、开源项目分享、新闻来源标注、上传致谢、去广告规则等高频误杀，并补齐多项新漏检推广 |

相比 1.5.0，本版在保持严格零泄漏验证前提下，重点收敛近期多端暴露的高频误杀（域内验证集 FPR 由 `6.45%` 降至 `1.61%`，公开防遗忘集 FPR 降至 `0.00%`），同时将人工核对专项集精确率由 `75.86%` 提升至 `92.59%`。选型继续优先第 1 个 epoch 权重，避免多轮训练对少量人工金标产生过拟合。

## 导出一致性与离线验收

同一检查点导出了 FP32 PyTorch（[pytorch/model.safetensors](../pytorch/model.safetensors)）和 FP16 Core ML（[coreml/ReSieve.mlmodel](../coreml/ReSieve.mlmodel)，`specVersion=5`、`neuralNetwork`），并在 macOS 原生 Core ML（`CPU_ONLY`）上完成端到端编译与推理一致性复核：

- **前 100 条转换向量（原生 macOS `CPU_ONLY`）**：FP32 ↔ FP16 最大概率差为 `0.00108815`（远小于 `0.01` 验收门槛），在 `0.96` 阈值下 PyTorch 与 Core ML **判定零分歧（`0/100`）**。
- **12 个滑窗长度边界用例（4～896 token，原生 macOS `CPU_ONLY`）**：12/12 全部通过，最大窗口最小概率差 `0.00016090`，判定零分歧（`0/12`）。
- **离线 PyTorch 重新加载（`local_files_only=True`）**：通过，参数量 `10,345,730`。
- **模型契约一致性**：`specVersion=5`、`neuralNetwork`、输入 `input_ids` / `attention_mask`（`[1, 128]`）、输出 `probabilities`（含 softmax）与 1.5.0 完全一致，即插即用。

版本、文件摘要和来源在 [model.json](../model.json)、[provenance.json](../metadata/provenance.json)、[verification.json](../metadata/verification.json) 和 [SHA256SUMS](../SHA256SUMS) 中。

## 边界

这仍是中文文字分类器。它不读取图片像素、视频或音频，也不覆盖超过 1,024 个 token（8 个窗口）或不足 4 个有效汉字边界的内容。客户端会额外保护正常正文、独立引用和代码；新权重的端到端真机表现仍需在 Regram 设备上结合客户端规则复测。
