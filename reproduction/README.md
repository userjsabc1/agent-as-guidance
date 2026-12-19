# HOIDiNi 论文表格复测

## GRAB

代码版本 0fc3a78，作者 Hugging Face 数据快照 Roey/hoidini@15711bdd8b26d4614e974af0aef6cbea9fbe0e03。使用 README 的评测入口、默认 opt_1 裁剪策略和完整几何指标。测试输入为作者的 GRAB_RETARGETED_compressed。作者发布的 1_ours_0 文件清单有 115 条，对齐同一测试 split；数据加载器按与桌面距离裁剪并过滤长度后保留 114 条。评测读取发布的 final.pickle，没有重新进行 DNO 生成。分类指标采用 HOIDiNi 自己的动作分类器，穿透与悬浮距离在 CSV 中为毫米。Diversity 和 Multimodality 沿用作者脚本的随机抽样。

从 HOIDiNi 项目目录运行：

```bash
bash reproduction/run_grab.sh > reproduction/grab/eval.log 2>&1
```

脚本使用指定的 hoi 解释器。若临时依赖目录已清除，可用同一解释器执行 `python -m pip install --no-deps --target /tmp/hoidini_eval_deps rtree`。SMPL-X 模型复用本地 processed_data/smpl_all_models。评测从预测字典读取 smpldata，从 SMPL-X NPZ 读取面索引，无需加载 Blender。单序列 SMPL-X 调用保留官方脚本传入的 cancel_offset；SciPy 的矩阵平方根使用当前环境支持的返回接口。IMoS 附加分类器的单行协方差显式沿用 NumPy 1.x 行为；论文 Table 1 使用的 HOIDiNi 分类器 FID 在整组样本上计算。

## OMOMO

本地代码与官方 Hugging Face 快照未提供 OMOMO 训练的权重、对应的预测文件或论文的 OMOMO 推理配置。table2_omomo.csv 只记录论文 Table 2 参考值。完整复测需获得对应 HOIDiNi 预测，或 OMOMO 模型权重及输入、DNO 配置。
