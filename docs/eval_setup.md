# 评测方案与工具(2026-12-20)

试跑结论(`pilot_findings.md` §10–12)暴露的问题: 现有几何代理指标下, "只改最终结果"追平逐步引导。
要判断方法是否真有价值, 需要能抓住"真实感/协调性"的评测。本文件说明怎么评、用什么工具。

## 三个层次, 按小样本(~15 条)下的可信度排序

### 1. 人工盲评 —— 小样本下的决定性工具 (`scripts/blind_eval.py`)

每条样本的每个设置渲成同机位的骨架 GIF, 打乱顺序、只给盲号, 密钥另存。评判者不知道哪条来自哪个设置,
按三项打分: 交互是否完成、动作自然度(1–5)、是否穿模/滑步。填完 `aggregate` 反盲, 给出每设置均值与
guided-vs-final 的配对胜负。

    python3 scripts/blind_eval.py build --out eval/round1 --tag hug_s1 \
        --item plain outputs/hug_g_s1/plain.npy \
        --item guided outputs/hug_g_s1/guided.npy \
        --item final outputs/hug_f_s1/guided.npy
    # 看 eval/round1/clips/*.gif, 填 eval/round1/ratings.csv
    python3 scripts/blind_eval.py aggregate --out eval/round1

为什么它是决定性的: FID 在 15 条上被采样噪声主导, 基本无意义(InterGen 官方评测用 ~82k 条/次)。
一个人却能逐条判断。配对设计(同一样本比两个设置)进一步消掉样本难度的干扰。

### 2. 几何真实感面板 —— 便宜的第一眼 (`scripts/realism_panel.py`)

纯几何, 不需要权重, 本机秒出。报接触/穿模(交互成没成、身体有没有重叠)和动作质量
(骨长一致性、腕部 jerk、峰值速度、脚滑)。它不替代盲评, 只用来对照盲评、快速筛明显异常。

    python3 scripts/realism_panel.py --contact hand torso \
        --item plain:hug_s1 outputs/hug_g_s1/plain.npy \
        --item guided:hug_s1 outputs/hug_g_s1/guided.npy \
        --item final:hug_s1 outputs/hug_f_s1/guided.npy

### 3. InterCLIP 编码器指标 (FID / R-precision / matching score) —— 推迟到上规模再用

InterGen 官方评测器(`third_party/InterGen/datasets/evaluator.py`, InterCLIP, INPUT_DIM 258, "global" 表示)
给 FID、R-precision、matching score。**现在不接入**, 原因:
- FID 小样本不可信, 要几百条以上才稳。本阶段用盲评 + 面板足够判方向。
- 评测器权重约 1.4GB 在 Google Drive(`prepare/download_evaluation_model.sh`, 文件 id 1bJv5lTP7otJleaBYZ2byjru_k_wCsGvH),
  服务器连不了 Drive, 需本机下载后 scp 到 `~/work/third_party/InterGen/eval_model/`。
- 还需把我们的 262 维状态转成评测器的 258 维 global 表示并套官方归一化。

**到要上三任务全量、每设置几百条时再启用**: 先本机 `gdown` 拉权重传服务器, 再按 `tools/eval.py` 的
批处理接口写 `scripts/eval_interclip.py`, 用 matching score / R-precision(逐条有意义)为主, FID 为辅。

## 近期评测计划(未投全量前)

1. 对已有的击掌 3 种子 + 拥抱穿模, 跑盲评 round1, 看 guided 的"全身协同位移 15mm"在人眼里是加分还是扣分。
2. 若盲评里 guided 稳定胜过 final(自然度更高且接触不输), 再扩样本并接入 InterCLIP 做规模化验证。
3. 若盲评也打平, 回到 `pilot_findings.md` §12 的命题重审, 不扩大规模。
