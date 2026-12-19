# ReSieve

ReSieve 是 Regram 使用的端侧中文广告与推广意图识别模型。推理完全在本机完成，无需将聊天内容上传到服务器。

模型基于 [MiniRBT-H256](references/minirbt.md) 微调，对中文文本片段输出 `content`（正常内容）与 `promotion`（推广）两类概率。在 Regram 中，遇到正文夹带广告的混合消息时，客户端会结合分段、引用与链接结构分别评估，优先保留正常正文；混合消息裁剪、实体保护、媒体处理与本地纠错由客户端完成，模型本身只负责文本分类打分。

## 模型概览

| 项目 | 说明 |
| --- | --- |
| 当前版本 | **1.6.0**（内部模型版本 `2026-12-19.1`，第 `r5-s1` 阶段第 1 个 epoch） |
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
| [coreml/ReSieve.mlmodel](coreml/ReSieve.mlmodel) | Core ML 模型（FP16 权重，推荐 `CPU_ONLY`） | 20,571,012 字节 |
| [coreml/RGAdModel.json](coreml/RGAdModel.json) | Core ML 清单（阈值、摘要与转换误差） | — |
| [pytorch/model.safetensors](pytorch/model.safetensors) | PyTorch / Transformers 模型（FP32 权重） | 41,394,928 字节 |
| [pytorch/vocab.txt](pytorch/vocab.txt) | 21,128 词 WordPiece 词表（与原生分词器共享） | — |
| [model.json](model.json) | 规范化规则、分窗参数、输入输出契约与文件校验信息 | — |
| [docs/inference.md](docs/inference.md) | 文本预处理、滑窗算法与双后端推理说明 | — |
| [docs/evaluation.md](docs/evaluation.md) | 1.6.0 分类基准、专项诊断与一致性验收记录 | — |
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

## 1.6.0 评估摘要

以下为 **1.6.0** 实测结果摘要，完整指标、基线对照及边界说明见 [docs/evaluation.md](docs/evaluation.md)：

| 检查项 | 1.6.0 实测结果 | 备注 |
| --- | --- | --- |
| 域内留出验证集（500 条，有效 498 条，模板分组零重叠） | Precision **98.23%**，Recall **88.80%**，正常类 FPR **1.61%**（FP=4） | 较 1.5.0（FP=16，FPR 6.45%）误杀大幅降低 75% |
| 公开回放防遗忘集（1,000 条） | Precision **100.00%**，Recall **69.60%**，正常类 FPR **0.00%**（FP=0/500） | 公开正常类实现零误杀（1.5.0 为 2/500） |
| 人工核对专项集（留出 26 条 / 全量 64 条金标） | 留出未见误杀纠偏 **7/7**、混合正文 **1/1**；最终版留出 **12/18**（0 FP），全量 Precision **92.59%** | 消除入群验证、欢迎消息、新闻来源标注、上传致谢、开源分享与去广告规则误杀 |
| FP32 ↔ FP16 导出一致性（原生 macOS `CPU_ONLY`） | 100 条转换向量最大概率差 `0.00109`（< `0.01`），判定零分歧（`0/100`）；12/12 边界通过 | 兼容现网 `specVersion=5` 契约，即插即用 |

相比 1.5.0，本版纳入 2026-12-19 多端导出的 25,967 条样本经去重清洗后的 5,609 条高纯度唯一语料，结合公开正常文本回放与简繁/黑产插字对抗增强完成 1-epoch 增量微调，显著收敛入群验证、系统通知、开源分享与新闻来源标注等高频误杀，同时保持公开防遗忘集零误伤与 `specVersion=5` Core ML 无损兼容。

## 边界与使用建议

- **纯中文文本模型**：不读取图片像素、视频帧或音频内容，也无法判断跳转链接背后的落地页。
- **长度与语言边界**：正文超过 `1,024` token（8 个窗口）或有效汉字不足 4 个边界条件时应视为“未判定”，避免截断误判。
- **保留原文与纠错通道**：任何端侧分类器仍会存在漏判和误判，业务接入时不应直接丢弃原文，建议保留展开查看与用户本地纠错机制。

## 来源与许可

感谢哈尔滨工业大学、科大讯飞（MiniRBT-H256）及相关开源数据与工具作者。基础模型卡片、原始许可证和各公开参考项目的固定版本记录均保留在 [references/](references/README.md) 与 [metadata/provenance.json](metadata/provenance.json) 中。

本仓库发布的模型权重与文档采用 [Apache-2.0](LICENSE) 许可，上游声明见 [NOTICE](NOTICE)。仓库不包含手机聊天消息、账号数据、私有标注、训练划分或优化器状态，因此不能仅凭仓库内文件完整复现训练过程。
