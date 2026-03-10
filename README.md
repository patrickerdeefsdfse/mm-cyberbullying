# MM-CyberBully

多粒度多模态网络霸凌相关有害内容识别与解释项目。

本项目聚焦社交平台短视频或社交视频场景中的有害内容检测，核心目标是融合多模态信息，对视频进行分类，并进一步提供片段级的重要性分析与可解释线索。

项目整体思路吸收了 `claudefinal1.txt` 和 `claudefinal2.txt` 中收敛出的主线：

- 数据层面：以视频级有害内容检测为核心，兼顾平衡基准、迁移训练、外部泛化与解释增强
- 模型层面：以 `two-stage contrastive + OCR-aware cross-modal attention + temporal reasoning` 为主线
- 工程层面：采用“离线特征提取 + 轻量融合训练”的标准范式

当前代码已经实现的核心是：视频级多模态分类、对比学习、OCR-aware CMA、片段级时序建模、多任务头、评估与 Demo。  
更复杂的数据扩展和跨数据集实验，可在此基础上继续接入。

## 1. 项目定位

这个项目不是单纯做“文本仇恨检测”，而是面向视频内容的多模态检测系统。  
系统输入的是原始视频，输出的是：

- 视频级类别预测
- 各类别概率
- 可选的 sentiment / severity 辅助预测
- 片段级重要性权重
- ASR 文本和 OCR 文本，作为解释线索

当前默认主任务是二分类：

- `non_hate`
- `hate`

如果标注中提供了额外辅助标签，训练时还能同时学习：

- `sentiment`
- `severity`

## 2. 研究思路与来源

README 里的整体设计并不是凭空拼接，而是对应几条明确的参考路线。

### 2.1 ImpliHateVid 路线

主要吸收的是：

- two-stage contrastive learning
- 视频有害内容场景中的多模态对齐思路

在当前项目中，对应模块是：

- `src/models/contrastive.py`
- `contrastive` 训练阶段

### 2.2 MM-HSD 路线

主要吸收的是：

- OCR-aware cross-modal attention
- 视频帧、音频、文本、OCR 的多模态融合
- “先提离线特征，再训练融合网络”的工程范式

在当前项目中，对应模块是：

- `src/data/feature_extractor.py`
- `src/models/attention.py`

### 2.3 MultiHateGNN 路线

主要吸收的是：

- segment-level / instance-level temporal reasoning
- 视频片段的重要性建模

在当前项目中，对应模块是：

- `src/models/temporal.py`

### 2.4 claudefinal1 / claudefinal2 的体现

这两份文本里最核心的判断，当前 README 现在明确体现为：

- 主线不是端到端训练所有大模型，而是离线提特征再融合训练
- 主模型不是“堆一堆花哨组件”，而是三件核心模块：
  - two-stage contrastive
  - OCR-aware CMA
  - temporal reasoning
- 数据的角色要区分：
  - 平衡主基准
  - 大规模迁移集
  - 保底或外测集
  - 解释/会话增强集

## 3. 数据集在方案里的角色

从方案设计上，推荐的数据角色如下：

| 数据集 | 角色 | 在方案中的意义 |
|---|---|---|
| HateMM | 保底主集 / 最容易直接开跑的数据集 | 用于先打通完整训练流程 |
| ImpliHateVid | 平衡主基准 | 适合验证对比学习路线 |
| DeHate | 大规模迁移训练集 | 扩展样本规模和更丰富标注 |
| MultiHateClip | 跨平台外测集 | 看泛化能力 |
| MultiBully-Ex / SCCD | 解释或会话级补充数据 | 强化 cyberbullying 相关语义和解释 |

当前代码里直接支持并写进默认流程的主入口数据集是：

- `hatemm`
- `implihate`
- `dehate`

也就是说，当前工程核心先落在“视频级多模态分类主线”上。  
像 `MultiHateClip`、`MultiBully-Ex`、`SCCD` 这类数据集，更适合作为后续实验扩展方向。

## 4. 系统整体流程

完整流程可以分成 6 个阶段。

### 阶段 1：准备原始视频与标注

你需要把原始视频和标注放到：

```text
data/raw/<dataset>/
├── videos/
└── annotations.csv
```

其中 `annotations.csv` 至少要有：

```csv
video_id,label
video_001,0
video_002,1
```

如果有辅助任务标签，可以继续加列：

```csv
video_id,label,sentiment,severity
video_001,0,2,0
video_002,1,0,2
```

### 阶段 2：视频预处理

原始视频不会直接拿去训练，而是先做预处理：

1. 均匀采样视频帧
2. 划分视频片段并抽取代表帧
3. 从视频中抽取音频
4. 使用 Whisper 做 ASR
5. 使用 PaddleOCR 提取屏幕文字

对应代码：

- `src/data/preprocessing.py`

### 阶段 3：离线特征提取

预处理后，系统用冻结的预训练模型把不同模态编码为向量，并保存到磁盘。

输出目录：

```text
data/features/<dataset>/
├── visual/
├── audio/
├── text/
├── ocr/
└── segment/
```

每个视频最终会得到：

- 视频帧级视觉特征
- 音频特征
- ASR 文本特征
- OCR 文本特征
- 片段级视觉特征

对应代码：

- `src/data/feature_extractor.py`
- `scripts/extract_features.py`

### 阶段 4：训练融合网络

训练阶段不再读取原始视频，而是直接读取离线特征。

训练按三个 phase 组织：

1. `baseline`
2. `contrastive`
3. `full`

这样做的优点是：

- 流程清晰
- 实验容易拆解
- 可以做阶段性对比

### 阶段 5：评估与可视化

评估阶段会：

- 读取测试特征
- 加载指定 checkpoint
- 输出分类指标
- 保存混淆矩阵
- 保存 ROC 曲线
- 在 full 模型下保存片段重要性分布

对应代码：

- `scripts/evaluate.py`
- `src/evaluation/metrics.py`

### 阶段 6：单视频 Demo 推理

Demo 会对单个视频重新执行：

- 预处理
- 特征编码
- 模型推理

最终返回：

- 类别预测
- 置信度
- 各类别概率
- ASR 文本
- OCR 文本
- 片段重要性

对应代码：

- `scripts/demo.py`

## 5. 项目里具体用了什么模型

这一部分是整个 README 的核心。

### 5.1 视频帧编码器：ViT

默认模型：

- `google/vit-base-patch16-224-in21k`

作用：

- 对采样得到的视频帧编码
- 得到帧级视觉特征
- 对 full 模型还会额外生成片段级视觉特征

为什么用它：

- 是 MM-HSD 路线中比较典型的视觉 backbone
- 输出稳定，适合作为冻结特征提取器

在代码中的位置：

- `src/data/feature_extractor.py`
- `scripts/demo.py`

### 5.2 音频编码器：Wav2Vec2

默认模型：

- `facebook/wav2vec2-base-960h`

作用：

- 把音频波形编码为语义音频向量

为什么用它：

- 比传统 MFCC 更强
- 作为冻结编码器适合离线提取

在代码中的位置：

- `src/data/feature_extractor.py`
- `scripts/demo.py`

### 5.3 ASR 模型：Whisper

默认模型：

- `openai/whisper-small`

作用：

- 将视频语音转为文本

为什么需要它：

- 视频中的仇恨或霸凌信息，很多直接出现在说话内容中
- ASR 文本后续还会被文本编码器转换为向量

在代码中的位置：

- `src/data/preprocessing.py`

### 5.4 OCR 模型：PaddleOCR

默认模型：

- `PaddleOCR`

作用：

- 提取视频画面中的字幕、弹幕、标题、贴图文字等

为什么需要它：

- 社交视频里，很多攻击性信息并不在语音中，而是直接写在画面上
- 这也是 MM-HSD 系列思路里非常重要的一环

在代码中的位置：

- `src/data/preprocessing.py`

### 5.5 文本编码器：Toxic-BERT

默认模型：

- `unitary/toxic-bert`

作用：

- 对 ASR 文本做编码
- 对 OCR 文本做编码

输出：

- 768 维文本向量

为什么这么用：

- OCR 文本和转录文本本质上都是文本模态
- 共用同一个编码器可以让文本空间更统一

在代码中的位置：

- `src/data/feature_extractor.py`
- `scripts/demo.py`

## 6. 融合模型结构详解

训练阶段真正学习的不是上面的 ViT / Whisper / Wav2Vec2 / Toxic-BERT 本体，而是下面这些融合模块。

### 6.1 MultiModalProjectors

位置：

- `src/models/projectors.py`

作用：

- 把各模态 `768` 维特征投影到统一空间
- 默认投影到 `256` 维

为什么需要：

- 不同模态虽然维度一样，但语义空间不同
- 投影层有助于后续对比学习和融合

### 6.2 TwoStageContrastive

位置：

- `src/models/contrastive.py`

作用：

- 对模态表示做两阶段对齐

阶段 1：

- 模态内监督对比
- 同类样本更近，不同类样本更远

阶段 2：

- 跨模态对比
- 同一视频的不同模态表示进行对齐

为什么重要：

- 它是整个项目从“简单拼接融合”提升到“模态对齐融合”的关键步骤

### 6.3 OCRAwareCMA

位置：

- `src/models/attention.py`

作用：

- 用 OCR 作为 query
- 用 text / visual / audio 作为 key-value
- 做跨模态注意力交互

为什么这样设计：

- 视频中的 OCR 文本往往是非常直接的语义锚点
- 把 OCR 放在中心位置，有助于拉起其他模态的信息

### 6.4 TemporalAttention / InstanceGNN

位置：

- `src/models/temporal.py`

作用：

- 对片段级特征做时序建模
- 输出视频级时序表示
- 同时学习每个片段的重要性

当前默认：

- `TemporalAttention`

可选增强：

- `InstanceGNN`

为什么重要：

- 有害内容常常不是整个视频始终存在
- 片段级建模能帮助模型找出“哪一段最关键”

### 6.5 MultiTaskHead

位置：

- `src/models/classifier.py`

作用：

- 输出主分类结果
- 如果有辅助标签，也输出 sentiment / severity

为什么要做多任务：

- 在一些数据集里，情绪和严重度能提供额外监督
- 有助于提高表示质量

## 7. 三个训练阶段分别做什么

### `baseline`

结构：

- 四模态投影
- 简单拼接
- MLP 融合
- 分类头

用途：

- 验证主流程
- 作为后续 contrastive 和 full 的对照基线

### `contrastive`

结构：

- baseline 主干
- 加入 two-stage contrastive learning

训练逻辑：

- 先执行 `stage1_epochs`
- 再执行 `stage2_epochs`

用途：

- 强化模态对齐
- 给 full 模型提供更好的初始化

### `full`

结构：

- 模态投影
- 对比学习
- OCR-aware CMA
- temporal reasoning
- 多任务分类头

用途：

- 最终主模型
- 用于正式评估和 Demo

## 8. 目录结构

```text
mm-cyberbullying/
├── config/
│   └── default.yaml
├── data/
│   └── raw/
│       └── hatemm/
│           └── annotations.csv
├── outputs/
├── scripts/
│   ├── extract_features.py
│   ├── train.py
│   ├── evaluate.py
│   ├── demo.py
│   └── quick_test.py
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   ├── training/
│   └── utils/
├── requirements.txt
└── README.md
```

## 9. 环境安装

```bash
cd mm-cyberbullying

conda create -n mmbully python=3.10
conda activate mmbully

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

如果你已经有自己的环境，直接激活后安装依赖即可。

建议先执行：

```bash
python scripts/quick_test.py
```

它会用合成数据验证：

- dataloader
- 模型前向
- loss
- metrics

## 10. 数据准备

推荐目录：

```text
data/
├── raw/
│   ├── hatemm/
│   │   ├── videos/
│   │   ├── annotations.csv
│   │   ├── transcripts/
│   │   ├── ocr_texts/
│   │   └── audio/
│   ├── implihate/
│   │   ├── videos/
│   │   └── annotations.csv
│   └── dehate/
│       ├── videos/
│       └── annotations.csv
├── features/
│   └── <dataset>/
└── processed/
```

最小标注格式：

```csv
video_id,label
video_001,0
video_002,1
```

可选辅助标签：

```csv
video_id,label,sentiment,severity
video_001,0,2,0
video_002,1,0,2
```

## 11. 从零开始跑完整流程

### Step 1: 提取特征

```bash
python scripts/extract_features.py --config config/default.yaml --dataset hatemm
```

这个脚本会：

1. 读取原始视频
2. 采样帧和片段
3. 提取音频
4. 做 ASR
5. 做 OCR
6. 调用冻结编码器生成特征
7. 保存到 `data/features/<dataset>/`

### Step 2: 训练 baseline

```bash
python scripts/train.py --config config/default.yaml --phase baseline --dataset hatemm
```

输出：

- `outputs/checkpoints/baseline_fold*.pt`
- `outputs/results_baseline_hatemm.json`

### Step 3: 训练 contrastive

```bash
python scripts/train.py --config config/default.yaml --phase contrastive --dataset hatemm
```

行为：

- 自动读取 baseline 权重
- 自动执行 stage1 + stage2
- 输出 `contrastive_fold*.pt`

### Step 4: 训练 full

```bash
python scripts/train.py --config config/default.yaml --phase full --dataset hatemm
```

行为：

- 优先加载 `contrastive_fold*.pt`
- 如果没有，就回退加载 `baseline_fold*.pt`
- 输出 `full_fold*.pt`

### Step 5: 评估

```bash
python scripts/evaluate.py --config config/default.yaml --phase full --dataset hatemm --fold 0
```

或手动指定 checkpoint：

```bash
python scripts/evaluate.py --config config/default.yaml --checkpoint outputs/checkpoints/full_fold0.pt
```

### Step 6: Demo

```bash
python scripts/demo.py --phase full --fold 0
```

## 12. 主要脚本说明

### `scripts/extract_features.py`

负责：

- 视频预处理
- 多模态离线特征提取

常用参数：

```bash
python scripts/extract_features.py --dataset hatemm
python scripts/extract_features.py --dataset hatemm --skip-asr
python scripts/extract_features.py --dataset hatemm --skip-ocr
```

### `scripts/train.py`

负责：

- 创建 dataloader
- 加载上一阶段 checkpoint
- 训练 baseline / contrastive / full

常用参数：

```bash
python scripts/train.py --phase baseline
python scripts/train.py --phase contrastive
python scripts/train.py --phase full
python scripts/train.py --phase full --fold 0
python scripts/train.py --phase full --resume outputs/checkpoints/full_fold0.pt
```

### `scripts/evaluate.py`

负责：

- 计算 accuracy / macro-f1 / weighted-f1 / precision / recall / auroc
- 生成混淆矩阵、ROC、片段重要性图

### `scripts/demo.py`

负责：

- 单视频推理
- 展示预测结果和解释线索

### `scripts/quick_test.py`

负责：

- 在没有真实数据时快速验证工程代码是否通顺

## 13. 配置文件说明

核心配置位于：

- [default.yaml](f:/project/mm-cyberbullying/config/default.yaml)

### 13.1 数据配置

```yaml
dataset:
  name: "hatemm"
  train_ratio: 0.7
  val_ratio: 0.1
  test_ratio: 0.2
  num_folds: 5
```

### 13.2 预处理配置

```yaml
preprocessing:
  max_frames: 16
  frame_size: 224
  sample_rate: 16000
  max_audio_length: 30
  max_text_length: 512
  num_segments: 10
  num_instances: 5
```

### 13.3 特征提取配置

```yaml
feature_extraction:
  visual:
    model_name: "google/vit-base-patch16-224-in21k"
  audio:
    model_name: "facebook/wav2vec2-base-960h"
  text:
    model_name: "unitary/toxic-bert"
  asr:
    model_name: "openai/whisper-small"
```

### 13.4 模型配置

```yaml
model:
  projection_dim: 256
  dropout: 0.3
  cma:
    num_heads: 4
    num_layers: 2
  temporal:
    method: "attention"
  contrastive:
    enabled: true
    stage1_epochs: 20
    stage2_epochs: 20
```

## 14. 输出文件

训练和评估后，你通常会看到：

```text
outputs/
├── checkpoints/
│   ├── baseline_fold0.pt
│   ├── contrastive_fold0.pt
│   └── full_fold0.pt
├── logs/
├── visualizations/
├── results_baseline_hatemm.json
├── results_contrastive_hatemm.json
├── results_full_hatemm.json
└── eval_metrics_full_fold0.json
```

## 15. 常见问题

### 15.1 为什么要先提特征再训练

因为这个项目的训练对象不是大模型编码器本体，而是融合网络。  
先提特征有三个好处：

- 流程更稳定
- 训练更快
- 更适合做结构比较和消融实验

### 15.2 如果没有 sentiment / severity 标签怎么办

没问题。  
系统会自动只训练主分类任务。

### 15.3 如果没有 `annotations.csv` 能不能提特征

可以。  
`extract_features.py` 会扫描视频并提取特征。

但如果没有真实标签，就不能做正式训练和正式评估。

### 15.4 Demo 为什么还要重新跑特征提取

因为 Demo 面向单个新视频，需要即时完成：

- 预处理
- 编码
- 融合
- 推理

而训练时走的是离线特征读取路线。

## 16. 参考论文

1. ImpliHateVid, ACL 2025
2. MM-HSD, ACM MM 2025
3. MultiHateGNN, BMVC 2025
4. HateMM, ICWSM 2023
5. ToxVidLM, Findings of ACL 2024
6. RA-HMD, EMNLP 2025
