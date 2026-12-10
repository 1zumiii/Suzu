# Suzu：输入法候选排序小模型

Suzu 是输入法用的候选排序与整句搜索小模型，根据上文与句内语境给候选打分。它在 Rime 词库与用户词典的基础上优化候选排序、生成简拼候选，并在长句场景下参与整句搜索。推理在本机完成。

本仓库是模型说明与训练代码。安装输入法请前往 [suzu-ime](https://github.com/1zumiii/suzu-ime)（Android、macOS、Windows）。在鼠须管或小狼毫中使用 Suzu 模型，见 [rime-suzu](https://github.com/1zumiii/rime-suzu) 的安装说明。

当前版本为 Suzu-UER6-PG200 和 Suzu-UER12-PG100：在 UER 的中文 GPT-2 6 层版和 12 层版上裁剪词表，用论坛口语文本继续预训练，再用原词微调。在 2,400 道口语两字母简拼题上，首选准确率分别为 61.9% 和 63.7%，都高于 Qwen3.5-4B-Base（60.0%）和上一版 Suzu-UER6-KD500（59.5%）。PG200 是轻量模型，资源占用低，在实时计算预算内能更充分地完成长句整句搜索，适合移动端以及看重长句流畅度的用户。PG100 是高精度模型，在简拼与短词单次打分场景下准确率更高，适合算力充裕的桌面端及支持 i8mm 的主流移动设备。

Pleroma · Aeon 系列是基于 Suzu 自研差分注意力（DiffLM V2）架构的通用模型与领域专家，配合联合推理（Syzygy）与 PG200 或 PG100 按权重并行合并打分。在独立冻结集上，正式表达、游戏、技术组合在本领域的首选准确率提高 3.7～6.5 个百分点，通用题基本不降，详见“联合推理（Syzygy · Pleroma 系列）”一节。

训练只使用公开语料和公开词库，不含任何个人数据。

## 模型

权重发布在 Hugging Face，不纳入本仓库。

| 名称 | 结构 | 说明 |
|---|---|---|
| [Suzu-UER6-PG200](https://huggingface.co/IzumiThe3rd/Suzu-UER6-PG200) | 6 层、768 维，词表 5142 字，约 47M 参数，Q8_0 52.8 MB | 轻量模型，长句实时搜索表现更强，适合移动端与看重长句体验的用户，模型卡见 `MODEL_CARD_UER6-PG200.md` |
| [Suzu-UER12-PG100](https://huggingface.co/IzumiThe3rd/Suzu-UER12-PG100) | 12 层、768 维，词表同上，约 90M 参数，Q8_0 98.2 MB | 高精度模型，简拼与短词单次打分更强，适合桌面端及支持 i8mm 的主流移动设备，模型卡见 `MODEL_CARD_UER12-PG100.md` |
| [Suzu-Pleroma](https://huggingface.co/IzumiThe3rd/Suzu-Pleroma) | Suzu 自研差分注意力（DiffLM V2），6 层，词表 6000 字，约 47M 参数，每个 Q8_0 55.1 MB | 联合推理（Syzygy）用的 Pleroma · Aeon 系列 5 个模型：通用模型 Sophia，正式表达专家 Aletheia，游戏专家 Anthropos，技术专家 Nous 与 Nous-Mix |
| [Suzu-UER6-KD500](https://huggingface.co/IzumiThe3rd/Suzu-UER6-KD500) | 同 PG200 | 上一版，以 Qwen3.5-4B-Base 为教师蒸馏，模型卡见 `MODEL_CARD_UER6-KD500.md` |
| [Suzu-2.4](https://huggingface.co/IzumiThe3rd/Suzu-2.4) | 12 层、512 维，词表 6000 字，约 40.9M 参数，Q8_0 43.9 MB | 早期版本，在 Suzu-2.1 上补训简拼 |
| [Suzu-2.1](https://huggingface.co/IzumiThe3rd/Suzu-2.1) | 同上 | 在 Suzu-2 上补训口语、技术、二次元合成句子 |
| [Suzu-2](https://huggingface.co/IzumiThe3rd/Suzu-2) | 同上 | 第一个发布的版本，只用维基百科训练 |

每个版本都有 GGUF 权重和配套词表两个文件，要成对使用，换模型时一起替换。Suzu-UER 系列暂不标注许可，见“许可”一节。Suzu-1（8 层、384 维）与 Suzu-2.2、2.3 是对照实验，没有发布权重。

## 为什么换成预训练起点

Suzu-2.x 从零训练，语料是维基百科和教师生成的句子。2026 年 11 月重新检查评测时发现，旧评测的上文短、每题只认一个答案，部分简拼题从词中间截取，离线分数明显偏高。改用论坛与问答的真实口语句子出题后，Suzu-2.4 的首选准确率为 41.5%，教师模型为 60.0%，相差 18.5 个百分点。

逐题分析表明，Suzu-2.4 与教师模型的差距主要体现在利用上文选择候选词的能力上。UER 的 6 层中文 GPT-2 使用 14 GB 中文网页文本预训练，计算量与 Suzu-2.4 相当。直接使用预训练权重时，首选准确率为 56.2%，比 Suzu-2.4 高 14.7 个百分点。在此基础上蒸馏 500 步后，首选准确率升至 59.5%。手机上每次打分只比 Suzu-2.4 多 1.5～2 ms，常驻内存多约 40 MB，全拼准确率持平。

## 评测

### 固定候选集（纯模型评分）

| 评测 | Suzu-2.4 | KD500 | PG200 | PG100 |
|---|---:|---:|---:|---:|
| 两字母简拼，48 候选（2,400 题） | 41.5% | 59.5% | 61.9% | **63.7%** |
| 全拼同音词，最多 5 候选（1,293 题） | 92.73% | 92.81% | 93.43% | **93.50%** |

### 输入法端到端实测（v1.1.0 与 v1.2.0 对照）

macOS（Apple M1 Pro）逐键输入准确率（两字母简拼关闭 AI 为 28.5%，长句关闭 AI 为 v4 61.1%、v5 27.7%）：

| 指标 | PG200 v1.1.0 | PG200 **v1.2.0** | PG100 v1.1.0 | PG100 **v1.2.0** |
|---|---:|---:|---:|---:|
| 两字母简拼（1,196 题） | 53.9% | **53.9%** | 56.0% | **56.0%** |
| 聊天长句 Neutral v4（203 题） | 83.7% | **82.3%** | 75.9% | **80.8%** |
| 困难长句 Neutral v5（593 题） | 61.6% | **61.9%** | 53.8% | **56.7%** |

Android（Zenfone 10 亮屏，i8mm，每组 10 候选，v1.1.0 固定 2 线程 → v1.2.0 自动 4 线程 / 小批量 3 线程）：

| 模型 | 指标 | v1.1.0 | **v1.2.0** | 降幅 |
|---|---|---:|---:|---:|
| PG200 | 打分加生成 P99 | 21.2 ms | **15.1 ms** | -29% |
| PG200 | 常驻内存 | 约 159 MB | **约 158 MB** | -1% |
| PG100 | 打分加生成 P99 | 33.8 ms | **20.9 ms** | -38% |
| PG100 | 常驻内存 | 约 297 MB | **约 293 MB** | -1% |

### 联合推理（Syzygy · Pleroma 系列）

Pleroma · Aeon 系列基于 Suzu 自研差分注意力（DiffLM V2）架构，包含通用模型 Sophia 与四个领域专家（Aletheia、Anthropos、Nous、Nous-Mix）。联合推理（Syzygy）支持两个不同架构、不同词表的模型在端侧并行打分，并按线性权重合并对数概率。组合权重在调参集上确定，再在独立冻结集上一次性验收。

相对组合内通用模型单独使用的首选准确率变化（48 候选两字母简拼，括号为 95% 区间）：

| 组合 | 本领域 | 通用 |
|---|---|---:|
| PG200 40% + Sophia 60% | 聊天 +2.58 pp | +2.32 pp |
| PG200 70% + Aletheia 30% | 正式 +6.46 pp（+4.94，+8.05） | +0.48 pp |
| PG200 55% + Anthropos 45% | 游戏 +3.65 pp（+2.16，+5.23） | +0.08 pp |
| PG200 50% + Nous-Mix 50% | 技术 +4.50 pp（+2.97，+6.02） | +1.36 pp |
| PG100 45% + Nous 55% | 技术 +4.24 pp（+2.60，+5.93） | −0.48 pp |

领域专家单独使用时通用表现弱于通用模型，因此只以联合推理组合形式提供。在端侧运行时，双 6 层组合（PG200 + Sophia）并行推理的冷打分延迟与内存占用均略低于 12 层单模型 PG100，在异构能力互补的同时保持较低的端侧资源开销。

在上文至少有 10 个字的简拼题中，PG200、PG100 和教师模型的首选准确率分别为 67.8%、69.8% 和 73.8%。完整对照见各模型卡与 [suzu-ime 技术报告](https://github.com/1zumiii/suzu-ime/blob/main/docs/technical-report.md)。

Suzu-2.x 的模型卡（`MODEL_CARD.md`、`MODEL_CARD_2.1.md`、`MODEL_CARD_2.4.md`）保留作历史记录，其中的维基百科评测已不再使用。

## 使用模型

模型为 GGUF（gpt2 架构），词表为单独的 `*.vocab.txt`，一行一个字符，行号即编号：0 为填充，1 为未知，2 为句首。打分时，输入为句首符、上文最后至多 30 个字和候选的字，候选得分为各字对数概率之和。模型不使用 llama.cpp 的分词器，推理端须自行把字符映射成编号。

`tools/diag/student_check.cpp` 是核对数值的最小示例。完整的输入法集成见 [suzu-ime](https://github.com/1zumiii/suzu-ime)：推理核心、原生候选管线与方案工具，以及 macOS、Windows 与 Android 三端接入。雾凇拼音的词库与配置见 [rime-suzu](https://github.com/1zumiii/rime-suzu)。

## 局限

- 模型改动首位要谨慎。模型分只比原首位高一点时改首位，相当一部分是错的，用户又常常顺手接受首位。集成时要加首位门控：模型分高出一定幅度才改首位，其余位置照常重排（suzu-ime 统一排序的 `top_gate`）。门控与模型的分数尺度有关，Suzu-UER 系列用 1.5，Suzu-2.4 用 2.5。
- 短词更依赖上文，上文越充分效果越好，最好由输入法提供应用里光标前的文字。长句即使在句首缺少上文时，也能结合句内语境参与搜索与排序。
- 长上文仍是短板：上文 10 字以上时，Suzu-UER6-PG200 比教师低约 6 个点，Suzu-UER12-PG100 低约 4 个点。
- 只覆盖简体中文。基础模型不含个人习惯，个人化见 `personalize/README.md`，个人语料和个人权重不应进入任何仓库。

## 许可

代码按 GPL-3.0 许可（`LICENSE`）。

- Suzu-2.x 与 Pleroma 系列的权重按 CC BY-SA 4.0 许可。
- Suzu-UER 系列基于 UER 的预训练权重，UER 没有写明这些权重的许可，所以暂不标注许可，见 `NOTICE.md`。

## Suzu-2.x 训练流程

本仓库的 pipeline 是 Suzu-2.x 的训练流程：下载维基百科、出题、教师打分、训练字符级学生、出报告。Suzu-UER 系列的训练脚本暂未放进本仓库，训练设定写在各模型卡里。

| 阶段 | 内容 | 产物 |
|---|---|---|
| fetch | 下载维基百科中文分片，转简体，抽句子 | `sentences.txt` |
| build | 分词、标拼音，出题：上文 + 拼音 → 同音候选，答案取语料中真实出现的词 | `items_eval.jsonl`、`items_train.jsonl` |
| score_* | n-gram 基线与 Qwen3.5 的 0.8B、4B、9B 给每道题的候选打分 | `scores/*.jsonl` |
| report0 | 汇总首选准确率，判定是否值得训练学生 | `report_stage0.md`、`gates.json` |
| teacher_train | 教师给训练题打分 | `scores/<教师>__train.jsonl` |
| train | 训练字符级学生：语言模型损失加候选排序的 KL | `ckpt/student_best.pt` |
| score_student、report_final | 学生在评测题上打分并出终稿 | `report.md` |

数据目录的约定和各轮新增语料的来源见 `DATA.md`。

### 运行

pipeline 在 Windows（RTX 5070 12 GB）上运行，支持后台无人值守和断点续跑。脚本里的数据目录（`D:\distill-data-*`、`E:\Suzu-data`）按本机情况修改，评测用的词库目录用环境变量 `CN_DICTS` 指定。

下载量：维基百科中文第一分片约 590 MB，Qwen3.5-0.8B 约 1.6 GB，4B 约 9 GB，9B 约 19 GB。数据目录建议预留 45 GB，网络不通时可用 `HF_ENDPOINT` 指向镜像站。

```powershell
# 需要 Python 3.12 或 3.13（3.14+ 目前没有 torch cu128 轮子）；没有 py 启动器时：.\setup.ps1 -Python "路径\python.exe"
.\setup.ps1          # 建虚拟环境，装 CUDA 12.8 版 torch 和依赖，并预检
.\run.ps1 smoke      # 冒烟测试：小语料、仅 0.8B、学生训练 150 步，约 10～20 分钟
.\run.ps1 start      # 正式运行，后台，关窗口、注销都不受影响
.\run.ps1 status     # 查看进度、最近日志与显卡占用
.\run.ps1 stop       # 在当前批次存盘后停止
.\run.ps1 autostart  # 登录后自动续跑
```

每个阶段完成后留标记文件，重启后跳过。打分以追加方式写 JSONL，续跑时跳过已写出的题号。训练每 1000 步原子写检查点，续跑后的数据顺序与不中断时一致。`watchdog.ps1` 在进程异常退出时自动重启，同一阶段连续失败 4 次就标记失败并跳过，排查后用 `.\run.ps1 retry` 清除标记。

### 已知问题

- Qwen3.5 为混合线性注意力架构，需要较新的 transformers。`setup.ps1` 会装 `triton-windows` 和 `flash-linear-attention` 加速，`causal_conv1d` 没有安装，运行时有一条退回提示。
- 4 位量化需要 bitsandbytes，加载失败时该阶段标记失败，其余结果照常出报告。

## 目录

- `pipeline/`：各阶段代码。`student_model.py` 为学生模型，`export_gguf.py` 导出 GGUF，`preflight.py` 预检。
- 根目录：`setup.ps1`、`run.ps1`、`run_round2.ps1`、`watchdog.ps1` 启停与守护脚本，`models.json` 教师模型清单，`requirements.txt`。
- `tests/`：自测（`tests/selftest.py` 无需 GPU）。
- `tools/`：数值核对、教师评测、Suzu-2.1 与 2.4 的续训和评测脚本。
- `personalize/`：个人化微调。
