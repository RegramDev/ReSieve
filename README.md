# ReSieve

ReSieve 是 Regram 使用的端侧中文广告与推广意图识别模型。推理完全在本机完成，无需将聊天内容上传到服务器。

模型基于 [MiniRBT-H256](references/minirbt.md) 微调，对中文文本片段输出 `content`（正常内容）与 `promotion`（推广）两类概率。在 Regram 中，遇到正文夹带广告的混合消息时，客户端会结合分段、引用与链接结构分别评估，优先保留正常正文；混合消息裁剪、实体保护、媒体处理与本地纠错由客户端完成，模型本身只负责文本分类打分。

## 模型概览

| 项目 | 说明 |
| --- | --- |
| 当前版本 | **1.4.0**（内部模型版本 `2026-11-30.1`，第 `40e` 阶段第 2 个 epoch） |
| 基础架构 | `MiniRBT-H256-6L`（6 层 BERT，隐藏维度 256，`10,345,730` 参数） |
| 支持语言 | 简体中文（`zh-Hans`）、繁体中文（`zh-Hant`） |
| 分类标签 | `["content", "promotion"]` |
| 推荐阈值 | `0.96`（偏保守策略，优先避免误删正常内容） |
| 窗口规格 | 单窗 `128` token（正文 126 + 特殊符 2），步长 110 / 重叠 16，最多 8 窗（1,024 token），多窗取最小值 |
| 分发许可 | [Apache-2.0](LICENSE)（上游声明见 [NOTICE](NOTICE)） |

## 模型文件与仓库结构

同一份训练权重同时提供 FP16 Core ML 与 FP32 PyTorch 两种格式，配置文件与 WordPiece 词表均随仓库分发，加载时无需联网下载基础模型。

| 路径 | 用途 | 大小 |
| --- | --- | --- |
| [coreml/ReSieve.mlmodel](coreml/ReSieve.mlmodel) | Core ML 模型（FP16 权重，推荐 `CPU_ONLY`） | 20,570,999 字节 |
| [coreml/RGAdModel.json](coreml/RGAdModel.json) | Core ML 清单（阈值、摘要与转换误差） | — |
| [pytorch/model.safetensors](pytorch/model.safetensors) | PyTorch / Transformers 模型（FP32 权重） | 41,394,928 字节 |
| [pytorch/vocab.txt](pytorch/vocab.txt) | 21,128 词 WordPiece 词表（与原生分词器共享） | — |
| [model.json](model.json) | 规范化规则、分窗参数、输入输出契约与文件校验信息 | — |
| [docs/inference.md](docs/inference.md) | 文本预处理、滑窗算法与双后端推理说明 | — |
| [docs/evaluation.md](docs/evaluation.md) | 1.4.0 分类基准、显示回归与一致性验收记录 | — |
| [metadata/provenance.json](metadata/provenance.json) | 基础模型、公开参考来源与增量微调元信息 | — |
| [metadata/verification.json](metadata/verification.json) | 转换误差、离线重载校验与窗口边界验收结果 | — |
| [SHA256SUMS](SHA256SUMS) | 仓库内全部发布文件的 SHA-256 校验清单 | — |

验证文件完整性：

```bash
shasum -a 256 -c SHA256SUMS
```

## 快速开始

### PyTorch（完全离线加载）

安装依赖见 [requirements-pytorch.txt](requirements-pytorch.txt)。在仓库根目录运行：

```python
import torch
from transformers import BertForSequenceClassification, BertTokenizer

tokenizer = BertTokenizer.from_pretrained("pytorch", local_files_only=True)
model = BertForSequenceClassification.from_pretrained(
    "pytorch", local_files_only=True, attn_implementation="eager"
).eval()

# 正式推理前需严格按 model.json 中的 normalization 规则做规范化与分窗，详见 docs/inference.md
inputs = tokenizer(
    "这里填入已按 model.json 规范化后的文本",
    padding="max_length",
    truncation=True,
    max_length=128,
    return_tensors="pt",
)
with torch.no_grad():
    probs = torch.softmax(model(**inputs).logits, dim=-1)[0]

print({"content": float(probs[0]), "promotion": float(probs[1])})
```

### Core ML

在 iOS / macOS 上加载 [coreml/ReSieve.mlmodel](coreml/ReSieve.mlmodel) 时请使用 `CPU_ONLY` 计算单元（其他计算单元尚未通过概率一致性验收）：

- 输入：`input_ids`（`Int32 [1, 128]`）、`attention_mask`（`Int32 [1, 128]`）
- 输出：`probabilities`（`Float32 [1, 2]`，已包含 softmax，顺序为 `["content", "promotion"]`）

完整的文本规范化顺序、长文本滑窗与边界处理说明见 [docs/inference.md](docs/inference.md)。

## 1.4.0 评估摘要

以下为 **1.4.0** 实测结果摘要，完整指标、端侧显示回归及各版本权衡见 [docs/evaluation.md](docs/evaluation.md)：

| 检查项 | 1.4.0 实测结果 | 备注 |
| --- | --- | --- |
| 公开验证文字（7,003 条） | Precision **99.13%**，Recall **19.68%**，正常类 FPR **0.17%**（FP=6） | 用于选择阈值 |
| 公开历史基准（6,663 条） | Precision **98.51%**，Recall **21.40%**，正常类 FPR **0.34%**（FP=11） | 历次迭代对照基准 |
| 人工域内验证（55 条） | 正常 **30/30** 保留，推广 **21/25** 识别 | 参与检查点与阈值选择 |
| 外部机器人开发用例（87 条） | 正常 **48/48** 保留，推广 **7/39** 识别 | 仅测文字打分，未用原文训练 |
| FP32 ↔ FP16 导出一致性 | 100 条转换向量最大概率差 `0.00315`（< `0.01`）；12/12 窗口边界通过 | 原生 Core ML 与参考误差为 `0` |

相比 1.3.0，本版纳入 2026-11-30 新一批人工核对导出样本做增量微调，进一步降低了公开基准与日常分享场景的正常误判率（新整理 1,215 条去重样本上的正常正文误伤从 222 条降至 4 条），同时域内验证推广识别由 19/25 提升至 21/25。

## 边界与使用建议

- **纯中文文本模型**：不读取图片像素、视频帧或音频内容，也无法判断跳转链接背后的落地页。
- **长度与语言边界**：正文超过 `1,024` token（8 个窗口）或有效汉字不足 4 个边界条件时应视为“未判定”，避免截断误判。
- **保留原文与纠错通道**：任何端侧分类器仍会存在漏判和误判，业务接入时不应直接丢弃原文，建议保留展开查看与用户本地纠错机制。

## 来源与许可

感谢哈尔滨工业大学、科大讯飞（MiniRBT-H256）及相关开源数据与工具作者。基础模型卡片、原始许可证和各公开参考项目的固定版本记录均保留在 [references/](references/README.md) 与 [metadata/provenance.json](metadata/provenance.json) 中。

本仓库发布的模型权重与文档采用 [Apache-2.0](LICENSE) 许可，上游声明见 [NOTICE](NOTICE)。仓库不包含手机聊天消息、账号数据、私有标注、训练划分或优化器状态，因此不能仅凭仓库内文件完整复现训练过程。
