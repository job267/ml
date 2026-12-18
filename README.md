# 中文客服意图识别与主动澄清

用户问“怎么还没到”，指的是商品没送到，还是退款没到账？本项目用中文电商客服对话研究三个问题：信息充分时由谁分类，信息不足时要不要追问，决定追问后怎样问才有用。

我们比较字符级 SVM 与 Qwen3-0.6B 的多种后训练方法，再把分类、分流和问句生成接入一个本地实验平台。**在本次八分类测试中，SVM 的准确率最高。联合奖励策略在离线模拟中略高于监督微调，但差异不足以确认真实用户会因此提供更有价值的回答。**

[快速体验](#quick) · [数据与方法](#method) · [实验结果](#results) · [环境配置](#env) · [训练复现](#train) · [交互平台](#lab) · [常见问题](#faq)

<a id="quick"></a>
## 1. 快速体验

按需选择一条路径。以下命令均从仓库根目录执行，示例终端为 PowerShell。

```powershell
git clone https://github.com/job267/ml.git
cd ml
```

| 目标 | 操作 | 所需资源 |
| --- | --- | --- |
| 查看实验结果 | 用浏览器直接打开 [adaptive_lab.html](adaptive_lab.html)，或在 Windows 运行 `Start-Process .\adaptive_lab.html` | 只需浏览器，无需 Python |
| 核对指标、重新生成页面 | 按第 4 节安装分析依赖，运行下方命令 | CPU 和仓库内的 JSON |
| 输入新问题、实时生成追问 | 按第 5 节重建分类器并训练所需适配器，再按第 6 节启动服务 | CSDS 原始数据、Qwen 主干和 CUDA GPU |

请先将文件下载到本地。GitHub 的 HTML 源码预览不会运行实验台。仓库包含脱敏评估数据和预生成页面，**未包含原始客服对话、Qwen 主干、LoRA 权重或本机分类器**。

```powershell
python analyze.py       # 八分类准确率、宏 F1、配对区间
python diagnose.py      # 文本相似度、错误排序与校准
python audit_ask.py     # 从已保存的追问预测复核指标
python ig_analysis.py   # 复算问句收益、配对区间与消融结果
python lab.py           # 生成 adaptive_lab.html 和 adaptive_audit.json
```

以上命令使用仓库内已有预测即可运行。脚本会写入同名结果文件，建议用单独的克隆目录开展新实验，避免与原始结果混用。

<a id="method"></a>
## 2. 数据与算法设计

### 2.1 从多轮对话构造三个任务

数据来自 [CSDS 中文客服对话摘要数据集](https://aclanthology.org/2021.emnlp-main.365/)。保留原始训练、验证和测试划分。分类任务依据人工标注定位用户关键发言，进行 Unicode 规范化、敏感模式替换、长度过滤和跨划分去重，最多保留 96 个字符。类别定义见 [labels.json](labels.json)。

| 任务 | 样本单位 | 训练 | 验证 | 测试 |
| --- | --- | ---: | ---: | ---: |
| 意图识别 | 八类业务问答片段 | 4,926 | 448 | 428 |
| 追问时机 | 用户发言结束后的决策点 | 10,713 | 962 | 884 |
| 历史问答分析 | 可对齐前文、客服追问及补充发言的记录 | 244 | 26 | 26 |

八类业务覆盖保修与退换货政策、配送周期、订单修改、订单取消、订单状态、退款周期、发票修改和返回方式。追问时机任务覆盖更多业务，用规则从客服下一轮提取弱标签。测试集 884 个决策点中有 181 个参考追问。历史训练记录初筛得到 245 条，其中 1 条无法按会话匹配分类训练集。

**样本口径**　428 条分类测试片段来自 347 段会话。其中 220 条有额外关键发言，可用于模拟问句收益。26 条历史问答用于描述已发生的变化，不能代表用户对新生成问题的实际反应。

### 2.2 分类、分流与生成

```mermaid
flowchart TD
    A[用户当前可见发言] --> B[字符 TF-IDF 与线性 SVM]
    B --> C[结合置信度和成本选择动作]
    C --> D[输出意图]
    C --> E[人工复核建议]
    C --> F[调用 Qwen 意图分类适配器]
    F --> G[加入模型分差与一致性特征]
    G --> C
    C --> H[请求补充信息]
    H --> I[现场生成问句或离线揭示历史补充]
    I --> B
```

- **意图分类**　[baseline.py](baseline.py) 使用 1 至 3 字符的 TF-IDF 特征和线性 SVM。[train.py](train.py) 冻结 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 主干，在 28 层注意力的查询和值投影中加入秩 8 的 LoRA，共训练 1,146,880 个参数。预测时比较首位置 A 至 H 八个候选词元的分数。
- **后训练对照**　从相同的全量 SFT 权重出发，一支继续监督微调，另一支用 SFT 分数最高的错误类构造偏好对，执行直接偏好优化（DPO）。偏好来自已有标签，没有额外的人工偏好标注。[multi.py](multi.py) 扩展到七个错误类，[hybrid.py](hybrid.py) 联合优化偏好损失、交叉熵和 Brier 误差。
- **动态分流**　[adaptive.py](adaptive.py) 将 448 条验证片段按会话拆为 147 条校准样本和 301 条策略训练样本。每条路径最多追问一次，每阶段最多调用一次 Qwen。策略梯度使用整条路径的负代价更新。代价为自动误分次数加上模型调用、追问与复核的加权次数，权重是实验假设。人工复核不计为自动答对。
- **自主追问**　[ask_model.py](ask_model.py) 在独立适配器中先预测 Y 或 N，再在 Y 后生成问题。平台可比较贪心生成和四候选重排。这个模块单独评估是否该问，下面的强化学习实验固定追问一次，只优化问句内容。

### 2.3 用用户回答前后的变化训练问句策略

[ig_model.py](ig_model.py) 用种子 72 选取 480 条训练片段。每条只向生成器展示用户首句，采样 4 个候选，共 1,920 个。冻结主干评估候选问题与历史补充的相关性，得到模拟展示概率 w。若展示补充，分类器读入整段补充，否则保留首句预测。训练阶段按会话做五折交叉预测，减少分类器在自身训练样本上的偏差。

设回答前后八类概率分别为 p、r，真实标签为 y。正的 h 表示分布更集中，正的 b 表示概率预测更接近真实标签。

```text
h = H(p) − H(r)                         # 以 2 为底，八类熵上限为 3 bit
b = Brier(p,y) − Brier(r,y)             # 各类概率与独热标签的平方误差之和的改善量
c = 正确指示值(回答后) − 正确指示值(回答前)
d = 问句中已出现在首句的字符二元组占比

纯熵降奖励 = w × h / 3 − 0.04 − 0.08d
联合奖励   = w × (0.1h + 0.5b + 0.3c) − 0.04 − 0.08d
```

不合规问句统一得 −0.65。两组共享候选，分别从监督微调权重开始。每组奖励减去组均值，除以不小于 0.03 的组内标准差，再按词元计算新旧策略概率比，使用区间 [0.8, 1.2] 的裁剪目标。每批两组，学习率 6×10⁻⁶，各更新 240 步。实现见 [奖励计算](ig_reward.py) 和 [策略更新](ig_train.py)。

**模拟器的限制**　同一首句的四个问题共享同一段历史补充。问题只能影响展示概率、合规性和重复惩罚，无法决定用户会补充哪一项事实。w 未按真实应答率校准。现场模式使用实际输入的回答直接计分，不再乘 w。

<a id="results"></a>
## 3. 实验结果

### 3.1 完整文本分类

各方法在同一批 428 条片段上评测。宏 F1 对八类等权平均。数据见 [analysis.json](analysis.json) 和 [diagnostics.json](diagnostics.json)。

| 方法 | 正确数 | 准确率 | 宏 F1 |
| --- | ---: | ---: | ---: |
| Qwen3-0.6B 原模型 | 70 | 16.36% | 0.1586 |
| 96 条样本 SFT | 185 | 43.22% | 0.3399 |
| 全量 SFT | 356 | 83.18% | 0.7980 |
| 继续 SFT | 358 | 83.64% | 0.8039 |
| 单负例 DPO | 351 | 82.01% | 0.7831 |
| **字符级 SVM** | **361** | **84.35%** | **0.8222** |

相对继续 SFT，DPO 纠正 2 条、改错 9 条。按会话重采样的准确率差为 −1.64 个百分点，95% 区间为 [−3.35, 0.00]。单负例训练能够拉开指定类别的分差，其他错误类别仍可能超过正确类别。这里的排序受任务、数据规模和提示方式影响，不能推广到所有后训练任务。

### 3.2 首句分流与追问时机

- **全自动场景**　允许追问后，策略平均代价从 0.2097 降至 0.1729。阈值规则为 0.1707，准确率 85.28%。十次策略训练的平均准确率为 85.02%。平台逐条回放使用固定种子 0，均值见 [adaptive_audit.json](adaptive_audit.json)。
- **追问时机**　在 884 个决策点上，原模型、含历史的微调模型和含历史的字符级逻辑回归模型的追问 F1 分别为 0.336、0.384 和 0.412。该指标衡量与历史客服动作的一致性。详见 [clarify_metrics.json](clarify_metrics.json)。

### 3.3 问句收益模拟

在 220 条有后续发言的片段上，首句分类准确率为 73.64%，直接展示全部历史补充后为 84.09%。下表按模拟展示概率计算期望值，详见 [ig_summary.json](ig_summary.json)。

| 问句策略 | 合规率 | 不同问句数 | 平均熵降（bit） | 期望准确率 |
| --- | ---: | ---: | ---: | ---: |
| 固定问句 | 100.00% | 1 | 0.0507 | 78.72% |
| 监督微调 | 97.27% | 119 | 0.0596 | 79.14% |
| 纯熵降奖励 | 97.73% | 108 | 0.0599 | 79.15% |
| 联合奖励 | 98.18% | 97 | 0.0583 | 79.23% |

按 204 个会话配对重采样 5,000 次，联合奖励相对监督微调的准确率差为 **+0.096 个百分点**，95% 区间为 **[−0.284, +0.483]**。将所有合规问题的展示概率统一改为 0.5 后，四组均为 78.86%。当前结果无法确认强化学习带来稳定提升，问句多样性也有所下降。

历史记录提供了一个反例。在 26 条真实配对中有 12 条熵下降，其中 1 条的 Brier 误差反而增大。该条的正确意图为取消订单，回答后正确类概率从 11.87% 降至 10.05%。这也是同时考察确定性和正确性的原因。

<a id="env"></a>
## 4. 环境配置

建议使用 Python 3.10 或 3.11 的独立环境。以下为 Windows PowerShell 示例。其他系统需相应调整虚拟环境激活方式与环境变量语法。

```powershell
python -m venv ..\ml-venv
..\ml-venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# 仅复核结果时安装这些包即可
python -m pip install numpy==1.26.4 scipy scikit-learn==1.5.1 joblib
```

完整训练和实时生成使用 CUDA 与 BF16。实验使用 RTX 4060 Laptop GPU、PyTorch 2.8.0 和 CUDA 12.6 构建。下方安装命令对应这一构建，其他环境需匹配本机驱动。代码中有直接调用 CUDA 的位置，当前未提供纯 CPU 训练路径。

```powershell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
$env:QWEN_MODEL = "Qwen/Qwen3-0.6B"
$env:SEED = "42"
$env:RUN_DIR = "results"
Remove-Item Env:SMALL -ErrorAction SilentlyContinue
```

最后两个布尔值应为 True。模型可在首次加载时从模型库获取，也可将 `QWEN_MODEL` 指向本地完整模型目录。未设置时默认读取 `../qwen_model`。新开终端后请重新设置环境变量。若分析和推理使用不同环境，可通过 `GPU_PYTHON` 指定推理解释器，按需用 `GPU_LIB` 指定额外依赖目录。

<a id="train"></a>
## 5. 从原始数据复现训练

按以下顺序执行。训练会覆盖同名预测与指标文件。每个阶段成功后再进行下一阶段。若只需要实时演示，保留仓库内的评估 JSON，按第 6 节的依赖表选择步骤即可。

### 5.1 下载和清洗 CSDS

```powershell
python download.py
python prepare.py
python baseline.py
```

[download.py](download.py) 从数据集下载地址获取三个划分。若网络不可用，可将合法取得的原始 JSON 数组分别放到 `raw/train.json`、`raw/val.json`、`raw/test.json`，从清洗步骤继续。使用前请核对原始语料及模型的使用条件。可用仓库初始版本的 [stats.json](stats.json) 核对文件摘要和清洗计数。清洗脚本会重写此文件。

### 5.2 分类基线与偏好优化

```powershell
# 全量 SFT、继续 SFT、单负例 DPO
python train.py

# 96 条样本的独立对照
$env:RUN_DIR = "small"
$env:SMALL = "1"
python train.py
Remove-Item Env:SMALL
$env:RUN_DIR = "results"

# 七负例扩展、统计与误差分析
python multi.py
python analyze.py
python diagnose.py
```

主实验种子为 42，批量为 16。初始 SFT 学习率为 1×10⁻⁴，继续 SFT 与 DPO 均为 2×10⁻⁵。检查 `results/` 中的 `sft.safetensors`、`continued.safetensors`、`dpo.safetensors` 与 `pairs.json`。负例表必须与生成它的 SFT 检查点配套。不同硬件和库版本可能改变采样与临界预测。

### 5.3 分流模型、概率校准与预算实验

```powershell
python routing.py      # 训练并保存 raw/local_svm.joblib，计算完整工单分流
python sampled.py
python route_check.py
python episodes.py     # 提取首句
python hybrid.py       # 训练混合损失适配器，并对首句评分
python signals.py      # 汇总各阶段预测
python adaptive.py     # 训练多场景分流策略
python budget_gpu.py
python budget.py
```

`routing.py` 需要清洗后的语料及对应的分类预测。仅运行 `baseline.py` 不会保存实时服务需要的分类器。按需运行 `python dashboard.py` 可生成早期的独立分流回放页面。

### 5.4 自主追问

```powershell
python clarify_data.py
python ask_eval.py classic
python ask_model.py fit
python ask_model.py base
python ask_beam.py test
python ask_eval.py
python ask_stats.py
python ask_limit.py
python audit_ask.py
```

`ask_model.py fit` 从 Qwen 主干开始训练，生成 `results/clarify.safetensors`。情境判断和问句生成共用该适配器。后续步骤评估动作、参考问句重合度、候选重排和限频阈值。

### 5.5 信息增益强化学习与最终评估

```powershell
python ig_data.py
python ig_model.py rollout
python ig_reward.py
python ig_train.py fit
python ig_test.py test
python ig_analysis.py
python lab.py
```

| 文件 | 用途 |
| --- | --- |
| [ig_episodes.json](ig_episodes.json)、[ig_observed.json](ig_observed.json) | 首句与补充后概率、历史配对统计 |
| [ig_sim.json](ig_sim.json)、[ig_reward.json](ig_reward.json) | 模拟相关性评分与候选奖励 |
| [ig_fit.json](ig_fit.json) | 每步的目标损失、裁剪前梯度范数及超出概率比裁剪区间的词元比例 |
| `results/ig_entropy.safetensors`、`results/ig_guard.safetensors` | 本地生成的纯熵降与联合奖励适配器 |
| [ig_eval.json](ig_eval.json)、[ig_summary.json](ig_summary.json) | 测试评分、差值区间和模拟器消融 |

<a id="lab"></a>
## 6. 交互平台

### 启动实时模式

离线页面支持查看已保存的结果和示例。自由输入需要启动本地服务。下表假定仓库随附的 JSON 文件完整，且已完成第 5.1 节。

| 使用范围 | 额外准备 |
| --- | --- |
| 重建实时服务所需的 SVM（单独使用它无法运行全部分流路径） | 运行 `python routing.py` 生成本地分类器 |
| 自主追问 | 准备本地分类器、Qwen 主干及第 5.4 节的追问适配器 |
| 信息增益三策略对比 | 在自主追问基础上完成第 5.5 节 |
| 全功能分流与实时生成 | 完成第 5 节，确保混合损失、追问及两种奖励适配器均可加载 |

```powershell
python serve_lab.py
# Windows 也可使用 .\start_lab.ps1，两种方式任选一种
```

浏览器打开 [本地实验平台](http://127.0.0.1:8757/)。建议使用地址中的 `127.0.0.1`，服务会核对请求来源。首次调用语言模型时需等待 GPU 加载。使用 Ctrl+C 停止服务。端口被占用时，在启动前设置 `$env:LAB_PORT = "8760"`，同时修改浏览器地址。

| 页面 | 可进行的实验 |
| --- | --- |
| 分流总览、逐条回放 | 切换成本场景，查看自动处理、误分、复核和模型调用路径 |
| 校准对比、推理预算 | 比较温度缩放前后的置信度，观察增加推理次数的收益 |
| 分流试验 | 用自行编写的请求比较策略梯度、阈值分流和直接调用混合模型 |
| [自主追问](http://127.0.0.1:8757/#ask) | 判断是否需要追问，对比限频重排、贪心与强制提问，最多追问两轮 |
| [信息增益](http://127.0.0.1:8757/#ig) | 强制追问一次，切换生成策略，比较回答前后概率、熵与奖励 |

### 用一个虚构案例核对流程

1. 打开“信息增益”，选择“联合奖励”，输入“怎么还没到”，点击“生成追问”。
2. 补充“我想知道订单什么时候送到”，点击“计算回答收益”，选择真实意图“B 配送周期”。
3. 比较前后概率与熵降。保持首句和回答相同，切换到“监督微调”和“熵降奖励”重复实验。
4. 再把回答改为“我退货的退款还没到账”，真实意图改为“F 正常退款周期”，观察预测是否随证据改变。

分类器只读取用户发言，所以同样的首句与回答会产生相同的分类概率。问句不同可能改变重复惩罚。页面不会在线更新权重，也不连接真实订单系统。

<a id="faq"></a>
## 7. 常见问题与数据保护

- **找不到适配器**　确认已在仓库根目录启动，`RUN_DIR` 为 `results`，并完成对应训练。仅下载 Qwen 主干无法恢复项目适配器。
- **负例或样本顺序断言失败**　检查原始文件、划分、种子和模型版本。使用同一次训练产生的预测、权重与偏好对重建下游结果，不要跳过一致性检查。
- **离线页面仍显示旧结果**　更新各阶段评估后重新运行 `python lab.py`，刷新浏览器。页面内置的示例是预先保存的演示记录，重训不会自动替换示例。
- **显存不足**　先停止已加载模型的实时服务，再单独运行训练。若改变采样批量或精度，需记录设置并重新核对对照结果。
- **数据保护**　仅使用虚构输入。不要提交原始对话、订单编号、联系方式、凭证、本地环境或模型缓存。部分训练中间文件含文本，保存在 `raw/`。只加载可信来源的模型及自行生成的 joblib 文件。提交前检查 `git status` 和 `git diff --cached`，避免将本机文件带入仓库。
