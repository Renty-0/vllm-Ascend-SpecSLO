# Llama 70B / 1B 的 b32、b16、b8 对照

按 b32 → b16 → b8 的顺序测试：每档先将官方 vLLM Ascend v0.21.0 的 Llama 3.1 70B TP4、MC2 OFF、自回归 baseline 独立测三轮，Goodput 取三轮算术平均并冻结 1.5× 门槛，然后测试 Llama 3.2 1B TP1 draft + 70B TP3 target 的 SpecSLO。SpecSLO 保持双 batch、rolling eager。**2026-11-30 已在当前可见物理 NPU 0、1、3、7 上完成并冻结 b32 三轮；b32 SpecSLO 首轮已超过 1.5×，b16 baseline 正在进行，b8 尚未重启。**

b32 新三轮使用物理 NPU 0、1、3、7；历史 b64 和被中止的旧 b32 使用另一卡组，不混算。使用同一份 463 请求清单、在线到达时刻、每请求 256 输出 token、40/50/150 ms 三类阈值，以及引擎内部 paper TPOT 计时。baseline 的 `max_num_seqs`、`--batch-sizes` 和 warmup 请求数设置为对应档位；`max_num_batched_tokens=640`、图捕获尺寸集合、`gpu_memory_utilization=0.8` 和模型/软件版本与已冻结的 b64 baseline 相同。每轮都核对输入 token 的 SHA256 与 b64 baseline 一致。

复现入口：

```bash
cd /root/SpecSLO/specslo-linear-650-publish/research/specslo-linear-650/reproduction/llama70b
SPECSLO_VISIBLE_DEVICES=0,1,3,7 bash run_baseline_v021.sh <唯一标签> <32|16|8>
python freeze_baseline.py --batch <32|16|8> --tags <三轮标签>
```

冻结文件为 `baseline-v021-llama70b-b{batch}-three-run-mean.json`。正式比较使用该文件记录的均值，不按后续 SpecSLO 结果挑选 baseline 轮次。b64 冻结均值为 122.58 token/s，只适用于 b64。

本分支的 `gate.py` 按 SpecSLO 结果里的实际 batch 档位选对应冻结文件，并检查 `auto` 双 batch 模式、输入 token 一致、完整输出、图固定点与零回退。b64 r21/r22 与 b32 首轮结果均已重审通过。

b32 已验证的双 batch 配置可在仓库根目录用 `SPECSLO_VISIBLE_DEVICES=0,1,3,7 bash research/specslo-linear-650/reproduction/llama70b/run_candidate_b32.sh <唯一标签>` 复测。b16/b8 尚未冻结基线，不把未验证的配置列为正式复现入口。

三轮分别启动独立进程并使用独立编译缓存。b32 第 2 轮首次尝试 `...-b32-r2-20261126/` 复用第 1 轮缓存时，在正式测量前因 NPU 图加载设备不匹配失败，没有 Goodput；改用新的运行标签及独立缓存重测。计时只覆盖正式请求，编译和预热不计入 Goodput。运行目录中的 `launch-environment.json` 记录实际缓存目录。

| batch 上限 | baseline 三轮 Goodput | baseline 均值 | SpecSLO 1.5× 门槛 | SpecSLO 最好有效结果 | 结论 |
| ---: | --- | ---: | ---: | ---: | --- |
| 32 | 83.25 / 82.98 / 82.58 | **82.934** | **124.401** | **245.620（2.962×）** | 首轮达标 |
| 16 | 测量中 | 未冻结 | 未设定 | 未测 | 进行中 |
| 8 | 未测 | 未冻结 | 未设定 | 未测 | 暂停 |

Llama b64 的完整方法和已验证结果见 [REPRODUCE_zh.md](REPRODUCE_zh.md)。

b32 首轮 `baseline-results/runs/official-v021-llama70b-b32-b32-r1-20261126/result.json` 的 Raw 为 403.27、Goodput 为 83.62 token/s，达标 96/463（tight 0、normal 0、loose 96）；输入 token SHA256 为 `2327fc4be1069c109fda2450767b5e0e5230a64ae7c6ba74fe38ea22cc754631`，与 b64 冻结 baseline 相同。该值不是固定门槛。

b32 第二轮首次尝试 `...-b32-r2-20261126/` 因共享编译缓存导致图加载设备不匹配，正式测量前失败。使用独立缓存重启的 `...-b32-r2-fresh-20261126/` 随后按用户要求被主动中止，没有有效 `result.json`；排队的 r3、b16、b8 未启动。这些运行均不计入平均值，也不能据此判断 b32 的 1.5× 是否达标。

2026-11-30 从头重测的 b32 三轮均使用物理 NPU `0,1,3,7`，标签为 `r1-20261130`、`r2-20261130`、`r3-20261130`。三轮 Goodput **83.2478395 / 82.9762403 / 82.5778903 token/s**，Raw **401.4973927 / 400.1874921 / 398.2662835 token/s**；每轮均为 96/463 达标（tight 0/271、normal 0/96、loose 96/96）。冻结文件 `baseline-v021-llama70b-b32-three-run-mean.json` 记录三轮合同和逐轮 SHA256，均值 **82.93399003269913**，1.5× 门槛 **124.4009850490487 token/s**。三轮输入 token SHA256 都是 `2327fc4be1069c109fda2450767b5e0e5230a64ae7c6ba74fe38ea22cc754631`。

同卡组的双 batch SpecSLO b32 首轮 `batch-sweep-results/runs/candidate-off-llama70b-b32-r1-20261130/result.json` 使用 1B TP1 draft、70B TP3 target、MC2 OFF、γ=4、B=128、target 单轮上限 16、tight/normal 活跃上限各 8、KV 640 页与入场保护线 639 页。Raw **292.3443**、Goodput **245.6197 token/s**，为冻结 baseline 的 **2.9616×**；达标 **389/463**（tight **229/271**、normal **85/96**、loose **75/96**）。输出完整 118528 token，输入 SHA 与 baseline 一致；图资格三次回放达到固定点，正式阶段门禁 `pass`，独立活跃峰值审计为 **32**。结果 SHA256 `8eef363e029df4741389c30d07f7d67d69e611e7463158cc01f1d836d292684f`。这是单轮有效结果，尚未做同参数复测。
