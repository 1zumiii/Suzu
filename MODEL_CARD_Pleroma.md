---
language:
  - zh
license: cc-by-sa-4.0
tags:
  - gguf
  - pinyin
  - input-method
  - ranking
  - diff-attention
---

# Suzu-Pleroma（Pleroma · Aeon 系列）

Pleroma · Aeon 系列是基于 **Suzu 自研差分注意力架构（DiffLM V2）** 的输入法语言模型家族，专为端侧 **联合推理（Syzygy）** 设计。首发包含 1 款日常口语通用模型与 4 款领域专家模型，可与 Suzu-UER 系列通用模型（PG200 / PG100）跨架构、跨词表并行协同打分。

所有公开发布的权重仅使用公开语料训练，不含任何个人数据。

## 模型清单与校验

本系列 5 个模型均为 6 层 DiffLM V2 架构，约 47M 参数，Q8_0 量化文件各约 55.1 MB（55,080,800 字节），共用字符级词表 `suzu-pleroma.vocab.txt`（6,000 字，24,005 字节）。

| 模型 | 角色 | 定位 | 文件名 | SHA-256 |
|---|---|---|---|---|
| Suzu-Pleroma-Sophia | 通用模型 | 日常口语通用模型 | `suzu-pleroma-sophia.q8_0.gguf` | `bc0ab1ea75b538f613b7ec23e8a83b40d0995fe4f8a173ebd6793afe84b38cfa` |
| Suzu-Pleroma-Aletheia | 领域专家 | 正式表达专家 | `suzu-pleroma-aletheia.q8_0.gguf` | `ab553178320d3b9822099f30942ef4d8b2c2567398ae70fc6c501fb1fcd343bf` |
| Suzu-Pleroma-Anthropos | 领域专家 | 游戏领域专家 | `suzu-pleroma-anthropos.q8_0.gguf` | `2b64c547b7f61830e316d5aa0cd16a710ae0d5c092eaaad04b35ee8ce6a17c13` |
| Suzu-Pleroma-Nous | 领域专家 | 技术领域专家 | `suzu-pleroma-nous.q8_0.gguf` | `00028af1d57648bb9d4d2c96c850b62d94672b91af30a45451c25c450df0a12b` |
| Suzu-Pleroma-Nous-Mix | 领域专家 | 均衡技术专家 | `suzu-pleroma-nous-mix.q8_0.gguf` | `bdb9e0a65411204155ffdfbfd061ea094c2d3582692af84de9aa0a492afefb05` |

共用词表校验：

- `suzu-pleroma.vocab.txt`（LF 换行）：SHA-256 为 `19b521a82aad7def94b7dce364ee6407b0849bfaf37e36f05d12c055cc959a21`。

Hugging Face 仓库：[IzumiThe3rd/Suzu-Pleroma](https://huggingface.co/IzumiThe3rd/Suzu-Pleroma)。

## 推荐组合与独立冻结集评测

通过联合推理（Syzygy）与 UER 通用模型按线性权重合并字级对数概率。组合权重在调参集上确定并锁定，随后在独立冻结集上一次性验收（48 候选两字母简拼，纯模型评分，相对组合内通用模型单独运行的首选准确率变化，括号为配对自助法 95% 区间）：

| 预设 | 模型与权重 | 基准 | 本领域变化 | 通用集变化 |
|---|---|---|---|---:|
| 综合增强（默认） | PG200 40% + Sophia 60% | PG200 | 聊天 **+2.58 pp** | **+2.32 pp** |
| 正式表达 | PG200 70% + Aletheia 30% | PG200 | 正式 **+6.46 pp**（+4.94，+8.05） | +0.48 pp |
| 游戏交流 | PG200 55% + Anthropos 45% | PG200 | 游戏 **+3.65 pp**（+2.16，+5.23） | +0.08 pp |
| 技术增强 | PG200 50% + Nous-Mix 50% | PG200 | 技术 **+4.50 pp**（+2.97，+6.02） | **+1.36 pp** |
| 高精度技术增强 | PG100 45% + Nous 55% | PG100 | 技术 **+4.24 pp**（+2.60，+5.93） | −0.48 pp |

所有通用兼顾型组合均满足验收门槛（通用集点估计 ≥ −1.0 pp，95% 区间下限 ≥ −2.5 pp）。领域专家单独使用时日常口语表现明显弱于通用模型，因此统一建议与通用模型通过 Syzygy 联合推理配合使用。

## 端侧并行性能

2026-12-15 实测（Android 1.8.0 / macOS 0.5.0 / Windows 0.4.0，1,293 题连续打分，默认开启 R8 权重重排，双 6 层组合 PG200 40% + Sophia 60% 并行推理）：

| 平台与设备 | 配置 | P50 | P95 | P99 |
|---|---|---:|---:|---:|
| macOS（Apple M1 Pro，6T / 3+3T） | PG200（6 层单模型） | 2.32 ms | 3.26 ms | 5.07 ms |
| macOS（Apple M1 Pro，6T / 3+3T） | PG200 + Sophia（双 6 层并行） | **3.23 ms** | **4.09 ms** | **4.55 ms** |
| macOS（Apple M1 Pro，6T / 3+3T） | PG100（12 层单模型） | 4.12 ms | 5.85 ms | 7.53 ms |
| Windows CPU（Ryzen 7 9700X，6T / 3+3T） | PG200 + Sophia（双 6 层并行） | **3.84 ms** | **4.77 ms** | **5.42 ms** |
| Windows GPU（RTX 5070，Vulkan） | PG200 + Sophia（双 6 层并行） | **2.29 ms** | **3.47 ms** | **4.59 ms** |
| Android（骁龙 8 Gen 2，i8mm，2+2T） | PG200 + Sophia（双 6 层并行） | **7.39 ms** | **11.75 ms** | **14.79 ms** |

在三端实测中，双 6 层组合并行打分的延迟均低于 12 层单模型 PG100。内存占用（各平台统计口径不同，不作横比）：Windows `SuzuServer` 私有工作集 83.1 MiB（GPU 模式独占显存 336.0 MiB），macOS 推理探针 `phys_footprint` 21 MB（不含映射权重与 R8 缓存），Android 推理探针私有匿名内存 `RssAnon` 17.2 MB（映射页 `RssFile` 200.8 MB）。

## 输入输出与推理兼容性

- **输入输出**：词表为单独的 `suzu-pleroma.vocab.txt`，一行一个字符，行号即编号（0 填充、1 未知、2 句首）。输入为句首符、上文最后至多 30 个字和候选字符，输出为各字符对数概率之和。不使用 `llama.cpp` 内置分词器，推理端须自行映射字符编号。
- **架构兼容性**：本系列采用 Suzu 自研差分注意力架构（DiffLM V2）。GGUF 文件头为复用加载路径保留了 `gpt2` 架构标识，**不等同于标准 GPT-2，无法直接用未修改的原生 `llama.cpp` 正确推理**。
- **补丁入口**：推理须使用 [suzu-ime](https://github.com/1zumiii/suzu-ime) 中的差分注意力构建补丁：[`core/third_party/llama.cpp/gpt2.cpp`](https://github.com/1zumiii/suzu-ime/blob/main/core/third_party/llama.cpp/gpt2.cpp) 与 [`core/cmake/deps.cmake`](https://github.com/1zumiii/suzu-ime/blob/main/core/cmake/deps.cmake)。在模型名录中通过 `requires: ["diff_attn"]` 声明能力需求。

## 局限

- 领域专家（Aletheia、Anthropos、Nous、Nous-Mix）面向特定领域增强，单独运行时代价较大，仅推荐在 Syzygy 联合推理中与通用模型组合使用。
- 仅覆盖简体中文，基础权重不含个人输入习惯。
- 接入输入法时仍须配合首位门控（`top_gate`），避免微小分差导致首位误改。

## 许可

Pleroma · Aeon 系列模型权重与配套词表采用 **CC BY-SA 4.0** 许可。
