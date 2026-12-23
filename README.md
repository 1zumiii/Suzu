# Suzu：输入法候选排序与联合推理小模型

Suzu 是面向端侧拼音输入法的轻量级语言模型研究项目，用于根据光标前上文与句内语境为候选词打分、生成简拼候选，并在长句场景下参与词图整句搜索。所有推理均在设备本地完成。

当前在役模型体系由两条模型线与一套协同推理机制构成：

- **Suzu-UER 系列（PG200 / PG100）**：基于预训练中文 GPT-2 裁剪词表并完成口语适配的主力通用模型。
- **Pleroma · Aeon 系列**：基于 Suzu 自研差分注意力架构（DiffLM V2）的通用模型与领域专家，包含 Sophia、Aletheia、Anthropos、Nous 和 Nous-Mix。
- **联合推理（Syzygy）**：支持不同架构、不同词表的双模型在端侧并行协同打分，按场景提升领域准确率并保持通用能力。

所有公开发布的模型仅使用公开语料与公开词库训练，不含任何个人数据。输入法客户端与推理核心见 [suzu-ime](https://github.com/1zumiii/suzu-ime)（Android、macOS、Windows），鼠须管与小狼毫配置见 [rime-suzu](https://github.com/1zumiii/rime-suzu)。

## 当前模型体系与规格

模型权重发布在 Hugging Face，不纳入本仓库。每个模型均由 GGUF 权重与配套字符词表（`*.vocab.txt`）成对组成，更换模型时须一并替换。

### Suzu-UER 系列（主力通用模型）

| 模型 | 架构与规格 | 定位与适用场景 | 模型卡 |
|---|---|---|---|
| [Suzu-UER6-PG200](https://huggingface.co/IzumiThe3rd/Suzu-UER6-PG200) | GPT-2 架构，6 层、768 维，词表 5,142 字，约 47M 参数，Q8_0 52.8 MB | 轻量通用模型，长句实时搜索表现更强，适合移动端及看重长句流畅度的场景 | [`MODEL_CARD_UER6-PG200.md`](MODEL_CARD_UER6-PG200.md) |
| [Suzu-UER12-PG100](https://huggingface.co/IzumiThe3rd/Suzu-UER12-PG100) | GPT-2 架构，12 层、768 维，词表 5,142 字，约 90M 参数，Q8_0 98.2 MB | 高精度通用模型，简拼与短词单次打分更强，适合桌面端及支持 i8mm 的主流移动设备 | [`MODEL_CARD_UER12-PG100.md`](MODEL_CARD_UER12-PG100.md) |

### Pleroma · Aeon 系列（自研 DiffLM V2 架构）

全部发布于 [Suzu-Pleroma](https://huggingface.co/IzumiThe3rd/Suzu-Pleroma)（本地模型卡见 [`MODEL_CARD_Pleroma.md`](MODEL_CARD_Pleroma.md)），采用 **Suzu 自研差分注意力架构（DiffLM V2）**，6 层，词表 6,000 字，约 47M 参数，每个权重 Q8_0 约 55.1 MB，共用词表 `suzu-pleroma.vocab.txt`。

| 模型 | 角色 | 定位 |
|---|---|---|
| Suzu-Pleroma-Sophia | 通用模型 | 日常口语通用模型 |
| Suzu-Pleroma-Aletheia | 领域专家 | 正式表达专家 |
| Suzu-Pleroma-Anthropos | 领域专家 | 游戏领域专家 |
| Suzu-Pleroma-Nous | 领域专家 | 技术领域专家 |
| Suzu-Pleroma-Nous-Mix | 领域专家 | 均衡技术专家（兼顾技术与日常表达） |

## Syzygy 联合推理

联合推理（Syzygy）是 Suzu 引入的端侧双模型并行推理模式，不属于某个特定模型系列，可将不同网络架构、不同字符词表的两个模型组合协同工作（例如 UER 的 GPT-2 架构与 Pleroma 的 DiffLM V2 架构）。

### 机制与特点

- **跨词表并行打分**：两个模型各自维护字符编号映射并取并集对齐。打分时分别计算候选的字级对数概率之和，再按设定权重线性融合。任一模型不认识候选中的字时，记为无效分。
- **全管线参与**：融合分统一用于候选重排、简拼生成（双模型同步束搜索）、整句词图与混合束搜索，而非仅做最终重排。
- **端侧资源效率**：两个模型共享任务队列与缓存，各自独立维护权重与 KV 状态，默认按线程对半并行执行。在 Apple M1 Pro 上，双 6 层组合（PG200 + Sophia）的连续打分中位延迟为 **3.23 ms**（P99 **4.55 ms**），快于 12 层单模型 PG100（4.12 ms / 7.53 ms）。

### 首发推荐组合

组合权重均在调参集上选定并锁定，再于独立冻结集上一次性验收。领域专家单独使用时通用口语能力弱于通用模型，因此统一以联合推理组合形式提供。

| 预设 | 组合与权重 | 适用场景 |
|---|---|---|
| 综合增强（默认） | PG200 40% + Sophia 60% | 日常聊天与书面表达兼顾 |
| 正式表达 | PG200 70% + Aletheia 30% | 公文、新闻、方案等正式书面语 |
| 游戏交流 | PG200 55% + Anthropos 45% | 游戏讨论与攻略用语 |
| 技术增强 | PG200 50% + Nous-Mix 50% | 技术交流，兼顾日常表达 |
| 高精度技术增强 | PG100 45% + Nous 55% | 桌面端技术写作 |

## 评测结果与性能

### 单模型能力（固定候选集，纯模型评分）

| 评测 | 题数 | PG200 | PG100 | 参照：Qwen3.5-4B-Base |
|---|---:|---:|---:|---:|
| 口语两字母简拼（48 候选） | 2,400 | 61.9% | **63.7%** | 60.0% |
| 上文 ≥ 10 字两字母简拼（子集） | — | 67.8% | **69.8%** | 73.8% |
| 全拼同音词（最多 5 候选） | 1,293 | 93.43% | **93.50%** | — |

### Syzygy 联合推理增益（独立冻结集验收）

相对组合内通用模型单独使用的首选准确率变化（48 候选两字母简拼，纯模型评分，括号为配对自助法 95% 区间）：

| 组合 | 基准模型 | 本领域变化 | 通用集变化 |
|---|---|---|---:|
| PG200 40% + Sophia 60% | PG200 | 聊天 **+2.58 pp** | **+2.32 pp** |
| PG200 70% + Aletheia 30% | PG200 | 正式 **+6.46 pp**（+4.94，+8.05） | +0.48 pp |
| PG200 55% + Anthropos 45% | PG200 | 游戏 **+3.65 pp**（+2.16，+5.23） | +0.08 pp |
| PG200 50% + Nous-Mix 50% | PG200 | 技术 **+4.50 pp**（+2.97，+6.02） | **+1.36 pp** |
| PG100 45% + Nous 55% | PG100 | 技术 **+4.24 pp**（+2.60，+5.93） | −0.48 pp |

### 端到端输入准确率（2026-12-24，Suzu 3.1.0）

在 Suzu 输入法核心中带上文逐键输入，对比关闭 AI 与默认的综合增强组合（PG200 40% + Sophia 60%）。前五命中指原文出现在前五个候选中的比例。在 macOS 上测量，三端共用同一套核心：

| 输入方式 | 题数 | 关闭 AI | 综合增强 | 综合增强前五命中 |
|---|---:|---:|---:|---:|
| 全拼输入两字词，如 `nihao` | 1,196 | 91.6% | **95.1%** | **99.9%** |
| 聊天短词，含单字 | 1,019 | 80.6% | **88.5%** | **97.1%** |
| 末字只输入首字母，如 `nih` | 1,196 | 60.6% | **78.2%** | **95.6%** |
| 聊天整句，6 字及以上 | 203 | 65.0% | **83.3%** | **91.6%** |
| 两字母简拼，如 `nh` | 1,196 | 28.3% | **54.2%** | **79.8%** |
| 困难长句，6 字及以上 | 593 | 30.7% | **62.6%** | **76.1%** |

### 端侧打分速度与内存（2026-12-15）

三端连续打分延迟（1,293 题，ms）：

| 平台与设备 | PG200（P50 / P99） | PG100（P50 / P99） | Syzygy 综合增强（P50 / P99） |
|---|---:|---:|---:|
| macOS（Apple M1 Pro） | **2.32** / 5.07 | **4.12** / 7.53 | **3.23** / 4.55 |
| Windows CPU（Ryzen 7 9700X） | **1.77** / 2.76 | **4.04** / 5.72 | **3.84** / 5.42 |
| Windows GPU（RTX 5070，Vulkan） | **1.57** / 3.54 | **2.58** / 4.84 | **2.29** / 4.59 |
| Android（骁龙 8 Gen 2，i8mm） | **4.06** / 9.00 | **7.62** / 14.80 | **7.39** / 14.79 |

内存占用（各系统统计口径不同，不作跨平台横比）：Windows `SuzuServer` 私有工作集约 **65.0～83.1 MiB**（CPU 模式，开启 GPU 加速后独占显存 **206～336 MiB**），macOS 推理探针 `phys_footprint` 约 **12～21 MB**（不含映射权重与缓存文件），Android 推理探针私有匿名内存 `RssAnon` 约 **8.9～17.2 MB**（映射页 `RssFile` 约 99.4～200.8 MB）。

完整评测条件、端到端按键延迟与 Android 场景压测见各模型卡及 [suzu-ime 技术报告](https://github.com/1zumiii/suzu-ime/blob/main/docs/technical-report.md)。

## 模型使用与推理集成

### 输入协议与打分约定

模型使用字符级词表（`*.vocab.txt`），一行一个字符，行号即编号：0 为填充，1 为未知，2 为句首。打分输入由句首符、上文最后至多 30 个字和候选字符依次拼接而成，候选得分为各字符对数概率之和。模型不使用 `llama.cpp` 内置分词器，推理端须自行完成字符到编号的映射。

- 最小数值核对示例：`tools/diag/student_check.cpp`。
- 完整跨平台推理核心与三端集成：[suzu-ime](https://github.com/1zumiii/suzu-ime)（C++ 推理核心、原生候选管线与方案工具，以及 Android、macOS、Windows 接入）。

### 架构兼容性与补丁入口

- **Suzu-UER 与 Suzu-2.x 系列**：标准 GPT-2 架构 GGUF，可直接由原生 `llama.cpp` 加载。
- **Pleroma · Aeon 系列（DiffLM V2）**：实际架构为 Suzu 自研差分注意力（DiffLM V2）。GGUF 文件头中为复用加载路径保留了 `gpt2` 架构标识，**不等同于标准 GPT-2，未修改的原生 `llama.cpp` 无法正确推理**。
- 推理 DiffLM V2 模型须使用 `suzu-ime` 中的差分注意力构建补丁：[`core/third_party/llama.cpp/gpt2.cpp`](https://github.com/1zumiii/suzu-ime/blob/main/core/third_party/llama.cpp/gpt2.cpp) 与 [`core/cmake/deps.cmake`](https://github.com/1zumiii/suzu-ime/blob/main/core/cmake/deps.cmake)。在模型名录中，这类权重通过 `requires: ["diff_attn"]` 声明运行前提。

### 已知局限

- **首位门控**：模型分只略高于原首位时强行改首位容易改错。集成时须设置首位门控（`suzu-ime` 统一排序的 `top_gate`），门控值与模型分数尺度相关（Suzu-UER 系列为 1.5，Suzu-2.4 为 2.5）。
- **上文依赖**：短词排序强依赖光标前上文，建议输入法前端提供应用内光标前文字。长句在句首无上文时仍可依托句内语境完成搜索。
- **长上文短板**：上文达到 10 字以上时，PG200 与 PG100 仍比 4B 教师模型低约 6 个点与 4 个点。
- **语言与个人化**：基础模型仅覆盖简体中文且不含个人习惯。

## 公开训练代码与个人化研究

本仓库公开的代码按模型世代区分适用范围，**不直接覆盖所有当前模型**：

- **Suzu-2.x 训练管线**（`pipeline/`、`models.json` 及已归档至 `legacy/suzu2/` 的 `setup.ps1`、`run.ps1`、`run_round2.ps1`、`watchdog.ps1`）：仅适用于从零训练的字符级学生模型 Suzu-2.x（维基百科与教师蒸馏流程）。数据约定见 [`DATA.md`](DATA.md)。
- **Suzu-UER 系列**：训练设定记录在 [`MODEL_CARD_UER6-PG200.md`](MODEL_CARD_UER6-PG200.md) 与 [`MODEL_CARD_UER12-PG100.md`](MODEL_CARD_UER12-PG100.md)，相关训练脚本暂未纳入本仓库。
- **Pleroma · Aeon 系列**：内部训练配方与训练代码暂不公开。
- **个人化微调**（`personalize/`）：提供本机微调复现脚本与数据安全约束（详见 [`personalize/README.md`](personalize/README.md)），面向学生检查点。个人语料与微调权重严格保留在本机，不进入任何仓库。
- **诊断与测试**：`tools/` 包含数值核对、教师评测与早期版本续训脚本，`tests/selftest.py` 提供无需 GPU 的基础自测。

<details>
<summary>展开查看 Suzu-2.x 历史训练管线与运行说明</summary>

### 管线阶段（Suzu-2.x）

| 阶段 | 内容 | 产物 |
|---|---|---|
| fetch | 下载维基百科中文分片，转简体，抽句子 | `sentences.txt` |
| build | 分词、标拼音，出题：上文 + 拼音 → 同音候选，答案取语料中真实出现的词 | `items_eval.jsonl`、`items_train.jsonl` |
| score_* | n-gram 基线与 Qwen3.5 的 0.8B、4B、9B 给每道题的候选打分 | `scores/*.jsonl` |
| report0 | 汇总首选准确率，判定是否值得训练学生 | `report_stage0.md`、`gates.json` |
| teacher_train | 教师给训练题打分 | `scores/<教师>__train.jsonl` |
| train | 训练字符级学生：语言模型损失加候选排序的 KL | `ckpt/student_best.pt` |
| score_student、report_final | 学生在评测题上打分并出终稿 | `report.md` |

### 运行方式（Windows / CUDA）

管线在 Windows（RTX 5070 12 GB）上验证，支持后台无人值守和断点续跑。脚本内的数据目录按本机修改，评测词库目录通过环境变量 `CN_DICTS` 指定。下载量约 590 MB（维基第一分片）加教师权重（0.8B 约 1.6 GB，4B 约 9 GB，9B 约 19 GB），建议预留 45 GB，可用 `HF_ENDPOINT` 指定镜像站。

```powershell
# 以下脚本已归档至 legacy/suzu2/，运行前可按需调整脚本内路径或放回仓库根目录
# 需要 Python 3.12 或 3.13；没有 py 启动器时：.\legacy\suzu2\setup.ps1 -Python "路径\python.exe"
.\legacy\suzu2\setup.ps1          # 建虚拟环境，装 CUDA 12.8 版 torch 和依赖，并预检
.\legacy\suzu2\run.ps1 smoke      # 冒烟测试：小语料、仅 0.8B、学生训练 150 步，约 10～20 分钟
.\legacy\suzu2\run.ps1 start      # 正式运行，后台，关窗口、注销都不受影响
.\legacy\suzu2\run.ps1 status     # 查看进度、最近日志与显卡占用
.\legacy\suzu2\run.ps1 stop       # 在当前批次存盘后停止
.\legacy\suzu2\run.ps1 autostart  # 登录后自动续跑
```

各阶段完成后留标记文件，支持断点续跑。`watchdog.ps1` 在异常退出时自动重启，连续失败 4 次后跳过，排查后用 `.\run.ps1 retry` 清除标记。

已知环境说明：Qwen3.5 需要较新的 `transformers`（`setup.ps1` 会安装 `triton-windows` 与 `flash-linear-attention`，未安装 `causal_conv1d` 时会有退回提示）。4 位量化依赖 `bitsandbytes`，加载失败时跳过该阶段。

</details>

## 历史模型与研究记录

以下模型已由当前在役模型替代，保留作研究对照与历史归档：

| 模型 | 结构 | 说明 | 模型卡 |
|---|---|---|---|
| [Suzu-UER6-KD500](https://huggingface.co/IzumiThe3rd/Suzu-UER6-KD500) | 6 层、768 维，词表 5,142 字，Q8_0 52.8 MB | UER 路线首版，以 Qwen3.5-4B-Base 为教师蒸馏 500 步 | [`MODEL_CARD_UER6-KD500.md`](MODEL_CARD_UER6-KD500.md) |
| [Suzu-2.4](https://huggingface.co/IzumiThe3rd/Suzu-2.4) | 12 层、512 维，词表 6,000 字，约 40.9M，Q8_0 43.9 MB | 从零训练路线终版，在 Suzu-2.1 上补训简拼 | [`MODEL_CARD_2.4.md`](MODEL_CARD_2.4.md) |
| [Suzu-2.1](https://huggingface.co/IzumiThe3rd/Suzu-2.1) | 同 Suzu-2.4 | 在 Suzu-2 上补训口语、技术、二次元合成句子 | [`MODEL_CARD_2.1.md`](MODEL_CARD_2.1.md) |
| [Suzu-2](https://huggingface.co/IzumiThe3rd/Suzu-2) | 同 Suzu-2.4 | 首个发布版本，仅使用维基百科训练 | [`MODEL_CARD.md`](MODEL_CARD.md) |

`Suzu-1`（8 层、384 维）与 `Suzu-2.2`、`Suzu-2.3` 为内部对照实验，未发布权重。Suzu-2.x 模型卡中的维基百科评测已不再作为现行评测基准。

### 路线演进摘要：为何从零训练转向预训练起点

Suzu-2.x 采用从零训练路线。2026 年 11 月复核评测时发现，旧评测存在上文偏短、单一答案与词中截取等问题，导致离线分数虚高。换用论坛与问答真实口语句子评测后，Suzu-2.4 的两字母简拼首选准确率为 41.5%，落后 Qwen3.5-4B-Base（60.0%）18.5 个百分点，主要差距在长上文语境利用能力。

改用 14 GB 中文网页预训练的 UER 6 层中文 GPT-2 作为起点后，零样本首选准确率即达到 56.2%（较 Suzu-2.4 提高 14.7 个百分点），蒸馏 500 步（KD500）升至 59.5%，端侧单次打分仅增加 1.5～2 ms。后续进一步发展为当前的 PG200 / PG100，以及自研 DiffLM V2 架构的 Pleroma · Aeon 系列与 Syzygy 联合推理。

## 相关项目与许可证

| 项目 | 内容 |
|---|---|
| **[Suzu](https://github.com/1zumiii/Suzu)** | 本仓库：模型体系说明、评测记录、公开训练与个人化脚本 |
| [suzu-ime](https://github.com/1zumiii/suzu-ime) | Android、macOS、Windows 输入法客户端与跨平台 C++ 推理核心 |
| [rime-suzu](https://github.com/1zumiii/rime-suzu) | 雾凇拼音词库包与 Rime 配置 |

模型下载：[Suzu-UER6-PG200](https://huggingface.co/IzumiThe3rd/Suzu-UER6-PG200) · [Suzu-UER12-PG100](https://huggingface.co/IzumiThe3rd/Suzu-UER12-PG100) · [Suzu-Pleroma](https://huggingface.co/IzumiThe3rd/Suzu-Pleroma)

### 许可证

- 本仓库代码采用 [GPL-3.0](LICENSE) 许可证。
- Suzu-2.x 与 Pleroma · Aeon 系列模型权重采用 CC BY-SA 4.0 许可证。
- Suzu-UER 系列基于 UER 预训练权重，因上游未写明权重许可，暂不标注许可，详见 [`NOTICE.md`](NOTICE.md)。
