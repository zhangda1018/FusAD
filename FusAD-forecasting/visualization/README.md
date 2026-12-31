# ETTh2 预测可视化

本目录提供 FusAD 和 PatchTST 在 ETTh2 数据集上的预测可视化代码。脚本会加载已经保存的模型权重，对固定测试窗口执行推理，并导出图像和逐点数据。

## 目录结构

    fig11_visualization/
    ├── plot_fig11.py          # 推理和绘图入口
    ├── common.py              # 数据协议和权重加载
    ├── data/ETTh2.csv         # 示例使用的 ETTh2 数据
    ├── models/                # 绘图所需的 FusAD 和 PatchTST 模型源码
    ├── weights/               # FusAD 和 PatchTST 预测权重
    └── requirements.txt       # NumPy、Matplotlib、einops

## 环境安装

推荐使用 Python 3.8 或更高版本。先安装绘图依赖：

    pip install -r requirements.txt

还需要安装 PyTorch 2.0 或更高版本。CPU 环境可以直接运行：

    pip install torch

如果使用 GPU，请按照 PyTorch 官方页面选择对应 CUDA 版本的安装命令。

## 生成可视化结果

在本目录中运行：

    python plot_fig11.py --device cpu

使用 GPU 时运行：

    python plot_fig11.py --device cuda

脚本只执行模型推理，不会重新训练 FusAD 或 PatchTST。

## 输出文件

默认输出目录为 results/。

- fig11.png 和 fig11.pdf 是标准化 OT 值的 FusAD、PatchTST 双面板图。
- fig11_raw.png 和 fig11_raw.pdf 是原始 OT 单位的双面板图。
- fig11.csv 和 fig11.npz 保存图中的时间戳、真实值、预测值和标准化参数。
- figure_metrics.json 保存数据窗口、权重校验和、配置及单窗口指标。
- fig11_hull.* 是脚本生成的 HULL 通道补充可视化。

## 指定窗口和通道

可以指定测试集中的预测起点和展示通道：

    python plot_fig11.py --row 11520 --channel OT --device cpu

指定参数后，结果会写入 results/custom/。

## 可视化协议

- 数据文件为 data/ETTh2.csv，包含 7 个通道，顺序与 CSV 列顺序一致。
- 标准化器只使用数据行 0:8640 拟合，标准差使用总体标准差。
- 输入长度为 336，预测长度为 96。
- 图中保留预测前 104 个历史点。
- 主图使用测试集第一个预测起点 11520 和 OT 通道。
- 权重文件为 weights/FusAD.pt 和 weights/PatchTST.pt。

数据行编号从 0 开始，CSV 表头不计入行号。
