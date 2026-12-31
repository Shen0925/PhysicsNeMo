# PhysicsNeMo 与基础 PINN 的流体参数反演及优化分析

云南大学 · 最优化课程大作业 · 第 15 组 · 选题四「物理信息融合机器学习」

本项目用散热器下游的速度、压力和温度反演运动黏度 ν 和热扩散率 D。实验一比较实现与优化策略，实验二改变传热损失权重，实验三用有解析解的通道流检验场预测。前两个实验求参数，第三个实验给定参数求场。

[实验一 · 反演与优化](exp1/)　[实验二 · 损失权重](exp2/)　[实验三 · 解析通道流](exp3/)　[原始结果](archive/)　[数据与示例](source/)

## 1. 先复核论文结果

克隆仓库，或在 GitHub 上选择 **Code → Download ZIP** 并解压。在包含本文件和 `run.py` 的项目根目录打开终端。以下命令均从该目录运行。建议使用 64 位 Python 3.12。已有 NumPy 和 Pillow 可跳过安装。

```sh
python -m pip install -r requirements.txt
python run.py check
python run.py figures
```

- **检查数据**。第二条命令只依赖 NumPy，通常数秒完成。它校验归档文件、重建训练和测试划分、核对原始日志，利用预测场重算主要指标和三种子的均值、样本标准差。末行应出现 `PASS  All archived experiments verified`。请勿用 Python 的 `-O` 模式运行。
- **重绘论文图 1 至图 8**。第三条命令在 `output/figures/` 生成 `g1.png` 至 `g8.png` 及缩小版。Windows 优先使用系统中文字体，其他系统可用环境变量 `PINN_FONT` 指定中文 TTF 或 TTC 文件。图 7 以 PNG 为准。论文的 8 张 PNG 已保存在 `archive/analysis/`。原始训练脚本生成的图另存于各实验归档中。
- **快速阅览**。三组结果表、训练配置、逐步日志、预测场及图形在 `archive/`，无需 GPU、联网或重新训练。新训练默认写到 `exp1/runs/`、`exp2/runs/` 和 `exp3/runs/时间戳/`，短测写到各自的 `smoke/`。新输出与论文归档分开。

| 论文位置 | 原始结果入口 | 可核对的主要结果 |
| --- | --- | --- |
| 第 6 节，实验一 | `archive/exp1/summary.csv` | 两种实现的 Adam 终点 ν、D 平均相对误差为 2.67%、28.17%。冻结场后，L-BFGS 使 D 误差平均降低 0.0524 个百分点 |
| 第 7 节，实验二 | `archive/exp2/summary.csv` | 权重 0.1、1、10 下，D 平均相对误差的极差为 0.001581 个百分点 |
| 第 8 节，空间诊断 | `archive/analysis/regions.csv`、`archive/exp1/reference_checks.csv` | 观测窗口上游三分之一贡献约 87.52% 的温度拉普拉斯平方和 |
| 第 9 节，实验三 | `archive/exp3/20261223_111413/summary.csv` | 基础版与框架版的归一化温度相对二范数误差分别为 0.1003% 和 0.1018% |

## 2. 数据、划分与配置

`source/heat_sink_Pr5_clipped2.csv` 是 NVIDIA 提供的 OpenFOAM 仿真数据，已随包附上。文件含坐标、温度、压力和速度分量。13,200 条记录位于两个平面，按二维位置去重后为 6,600 个点。实验一、二共用 5,882 个训练点、663 个内部测试点和 55 个单列下游点，具体坐标见各自的 `split.csv`。按原示例令 c = T / 293.498 − 1，温度误差换算回 K。实验三的 c 是解析无量纲场。

```sh
python prepare_data.py
python prepare_data.py --download
```

第一行只校验数据。第二行仅在 CSV 缺失时访问 `source/config.yaml` 中的 NVIDIA NGC 地址，验证 SHA-256 和点数后才写入。已有文件不会被覆盖。实验三由 `exp3/model.py` 和 `exp3/train.py` 生成解析场、边界和内部点，不读取该 CSV。

正式实验配置记录在实验一、二各组的 `config.json` 及实验三时间戳目录下的 `config.json`。论文对应的训练入口是下表中的脚本。直接运行 `source/` 中的原始示例会使用全量数据，不能复现论文的留出测试指标。

| 实验 | 实现与设置 | 论文原机 | 记录的训练时间 |
| --- | --- | --- | --- |
| 一 | 两套 6×512 SiLU 场网络，批量 1,024，两个参数从 0.1 起步。基础版及 PhysicsNeMo 版分别运行 3 个种子，每次 50,000 步，再固定场做参数微调 | Windows，RTX 5060 Laptop GPU，PyTorch 2.11.0+cu128，PhysicsNeMo 2.1.0 | Adam 六次合计约 72.4 分钟，另计微调、评估和绘图 |
| 二 | PhysicsNeMo，固定流动项权重为 1，共享场网络，三个 D 分支独立更新。每个种子 50,000 步 | 同实验一 | 共享训练约 37.5 分钟，另计 500 步分支验证及评估 |
| 三 | 已知 ν=0.01、D=0.002，四条边给定场值。4×128 SiLU 网络，内部批量 512。两种实现各 3 次，每次 10,000 步 | Windows，RTX 5060，PyTorch 2.14.1+cu130，PhysicsNeMo 2.3.0 | 六次约 42.2 分钟，另计初始化与评估 |

随机种子均为 **11、22、33**。同一实验内按种子匹配初值与采样。表中时间由原始结果按训练任务去重后求和，硬件或软件版本变化会影响结果与耗时。

## 3. 训练环境与入口

提交包已在 Windows、RTX 5060、PyTorch 2.14.1+cu130、PhysicsNeMo 2.3.0 环境下通过三个实验的 10 步短测，并对照归档复核指标和图表。短测未替代正式实验记录。

核查归档只需第 1 节。完整训练建议为实验一、二与实验三分别创建 Python 3.12 环境。以下命令适用于匹配原实验 CUDA 构建的设备，已配置对应环境时可直接运行短测。实验一、二使用 CUDA Graph，正式训练需 NVIDIA GPU。实验三也支持 CPU，但耗时会增加。

**实验一、二**。在第一套环境中安装依赖。

```sh
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r env/exp12.txt
python run.py smoke 1
python run.py smoke 2
```

**实验三**。在另一套环境中安装依赖。

```sh
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r env/exp3.txt
python run.py smoke 3
```

`env/base-lock.txt` 和 `env/deps-lock.txt` 分别保存实验一、二原机的基础环境与附加包快照，部分包版本有重叠，供查阅。安装以对应的精简依赖表为准。换用兼容版本时请保留新结果目录及版本记录。十步短测只检查程序能否运行，不能用于报告精度。

**正式运行**。激活相应环境后按需执行，每次只启动一个实验。

```sh
python run.py all 1
python run.py all 2
python run.py all 3
```

- 实验一、二可将 `all` 换为 `train` 只训练，或换为 `analyze` 对新训练的检查点做评价、绘图与核查。每 1,000 步保存进度。相同配置可续训，需重新开始时可解压到另一目录。原机归档未包含这两个实验的大型 `state.pt`，重新计算网络导数或继续训练需先运行完整训练。离线核查直接使用已保存的场值和残差。
- 实验二单独训练即可。程序从 `archive/exp1/` 读取论文固定基线，仅在评估时比较权重 1 的轨迹。不同环境或随机算法可能使新训练与原基线的严格差值检查超出阈值，具体差值见新生成的 `baseline_check.csv`。
- 实验三 `all 3` 与 `train 3` 均包含训练、评价和绘图。`analyze 3` 复核论文归档的测试集与边界误差，生成 `output/profiles.csv`。新一轮的评价数据已在各自时间戳目录内。
- Windows 用户也可在实验一、二目录运行原有形式的 `.\run.ps1 -Mode all`。启动脚本已取消指定盘符和个人解释器路径，默认使用当前环境的 Python。无参数调用只验证归档。

## 4. 代码与论文的对应关系

| 文件 | 对应内容 |
| --- | --- |
| `source/basic_inverse_pinn.py`、`source/train_inverse_pinn.py` | 式（3）至（6）。基础版用 PyTorch 逐阶求导，框架版用符号方程和 PhysicsInformer 计算残差 |
| `exp1/train.py`、`exp1/evaluate.py` | 式（7）至（16）。固定划分、梯度分离、配对 Adam 训练、L-BFGS 微调及最小二乘核对 |
| `exp1/reference.py`、`exp1/verify.py` | 表 9 差分复核、残差与参数梯度隔离检查 |
| `exp2/train.py`、`validation.py`、`evaluate.py`、`verify.py` | 三档权重、向量化更新与独立训练对照、基线核对和稳定性统计。文件均位于 `exp2/` |
| `exp3/model.py`、`exp3/train.py`、`exp3/plots.py` | 式（19）至（22）。解析解、两套残差、边界约束、测试及训练图 |
| `analysis/wake_figures.py`、`analysis/channel_figures.py` | 从归档重绘论文图 1 至 5、图 6 至 8。各实验自带的绘图模块另用于新训练结果 |
| `analysis/regions.py`、`analysis/metrics.py`、`analysis/diagnostics.py` | 式（17）、（18）的分区统计、横向剖面、终点梯度夹角及 256×256 网格的全域误差 |

补充核查可分别运行以下命令。

```sh
python analysis/regions.py
python run.py analyze 3
python run.py diagnostics
```

前两项使用 NumPy。最后一项使用实验三环境的 PyTorch，在 CPU 上读取六份 `model.pt`，以双精度复算，耗时约数分钟。输出依次为 `output/regions.csv`、`output/profiles.csv` 和 `output/diagnostics.json`。对应复核结果已保存在 `archive/analysis/`。其中梯度夹角仅描述训练终点。第 10.2 节的采样加密为后续研究设想。

原始记录中，`history.csv` 保存各组训练轨迹，`results.csv` 按种子列出结果，`summary.csv` 提供汇总。实验一的 `lbfgs.csv` 保存函数求值记录。实验一、二的 `fields.npz` 按 u、v、p、T 存场值，实验一以 A、B 保存残差系数，实验二的 ad 列序见 weights。实验三的 `test.csv`、`boundary.csv` 保存逐点解析值与预测值。

## 5. 来源和工作范围

- NVIDIA [Inverse PINN 示例](https://github.com/NVIDIA/physicsnemo/tree/main/examples/cfd/inverse_pinns) 提供了符号方程、网络调用及原始算例。保留本组使用的 `source/train_inverse_pinn.py`、`config.yaml`、英文说明与 Apache-2.0 许可文本。网页主分支可能更新，复核以随包版本和上述运行环境为准。
- 数据来自 NVIDIA NGC 的 PhysicsNeMo Sym 示例补充材料 0.0.1 版，原始路径为 `examples/three_fin_2d/openfoam/heat_sink_Pr5_clipped2.csv`。完整获取地址见 `source/config.yaml`。
- 本组完成基础 PyTorch 实现、实验划分与配对、两阶段优化及权重对照、解析通道流验证、结果统计和绘图。使用 ChatGPT 辅助编程、核对指标、推导、绘图和整理复现材料。
- 提交整理时合并了实验一、二相同的源文件与数据，统一了相对路径，分离了正式归档和复跑输出。保留原训练参数及日志。实验一、二的原始数据与依赖均无需从个人盘符加载。
