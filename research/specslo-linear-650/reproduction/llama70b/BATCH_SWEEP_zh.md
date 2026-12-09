# Llama 70B / 1B 的 b64、b32、b16、b8 对照

> **Llama 结果的适用范围（2026-12-09）**　运行旧实现时，若 Transformers 将 `rope_theta` 放在 `rope_parameters` 中，Llama 的缩放频率会使用 10000。此环境的旧候选数据撤出验收。使用修复后的共享源码和匹配的三轮官方基线复测，见[双模型复现记录](../mix-sweep-20261207/README_zh.md)。

每档先将官方 vLLM Ascend v0.21.0 的 Llama 3.1 70B TP4、MC2 OFF、自回归 baseline 独立测三轮，Goodput 取三轮算术平均并冻结 1.5× 门槛，然后测试 Llama 3.2 1B TP1 draft + 70B TP3 target 的 SpecSLO。SpecSLO 保持双 batch、rolling eager。**2026-11-30 已在同一物理 NPU 0、1、3、7 上完成四档 baseline 各三轮及 SpecSLO 各一轮最终独立复测；b64、b32、b16、b8 均超过本档 1.5× 门槛。**

## 最终独立复测（2026-11-30）

四档 baseline 与候选使用同一份 463 请求清单和输入 token、在线到达时刻、每请求 256 输出 token、40/50/150 ms TPOT 约束、引擎内部 paper 计时，以及物理 NPU 0、1、3、7。下表门槛在运行候选前由各档三轮官方 baseline 算术均值冻结。候选均检查完整 118528 输出 token、零缺失计时、图资格固定点和正式阶段零图 shape/capacity 回退；`final_compare.py` 还核对三个 baseline 原始结果的 SHA256、卡组、请求和输入。

官方 baseline 四档的启动日志均显示图捕获完成以及 ACL Graph replay，结果文件记录 `enforce_eager=false` 和覆盖相应 batch 的捕获尺寸。官方原始 harness 没有逐迭代图回退计数器，因此这些日志不能单独证明 baseline 正式阶段绝对零回退；上文的零图回退计数是指 SpecSLO 候选。`target-only fallback` 是请求改走 target 直接生成的策略，不属于图执行回退。

| batch 上限 | 官方 baseline 三轮 Goodput | 均值 | 1.5× 门槛 | SpecSLO Goodput / Raw | 提升 | 达标 tight / normal / loose | 状态 |
| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| 64 | 122.027 / 121.868 / 122.142 | **122.012** | **183.018** | **226.253 / 293.431** | **1.854×** | 235 / 82 / 40 | 门禁通过 |
| 32 | 83.207 / 82.972 / 83.123 | **83.101** | **124.651** | **245.710 / 292.452** | **2.957×** | 232 / 83 / 74 | 门禁通过 |
| 16 | 50.019 / 49.950 / 50.014 | **49.994** | **74.991** | **182.112 / 184.908** | **3.643×** | 268 / 95 / 93 | 门禁通过；关闭 target-only 回退 |
| 8 | 31.610 / 31.588 / 31.670 | **31.622** | **47.434** | **109.487 / 109.487** | **3.462×** | 271 / 96 / 96 | 门禁通过；关闭 target-only 回退 |

四份新冻结文件也随分支保存在本目录，原始三轮结果仍位于本机 `/root/SpecSLO/llama-pair-20261126/baseline-results/runs/`；正式候选结果位于同目录 `final-candidate-results/runs/`。各档自动对照和机制门禁报告保存在本目录的 `final-retest-20261130/`。同机复测单档候选时，从仓库根目录执行 `bash research/specslo-linear-650/reproduction/llama70b/run_final_candidate.sh <64|32|16|8> <唯一标签>`。脚本在占用 NPU 前核验该档三轮原始 baseline 结果的 SHA256，然后选用该档冻结门槛、同一物理卡组及配置，并生成 `final-compare.json`；运行前须备齐本页所述模型、原始 baseline 结果和运行时环境。b16、b8 将 target-only 回退阈值设为 0；这指请求选择直接在 target 逐 token 生成的策略，与图执行回退不同。四档测得图 shape/capacity 回退均为 0；b16、b8 的 target-only 回退行也为 0。

## 历史探索记录

以下记录使用较早的冻结基线或配置，不与上表的新冻结门槛混算。

b32 新三轮使用物理 NPU 0、1、3、7；历史 b64 和被中止的旧 b32 使用另一卡组，不混算。使用同一份 463 请求清单、在线到达时刻、每请求 256 输出 token、40/50/150 ms 三类阈值，以及引擎内部 paper TPOT 计时。baseline 的 `max_num_seqs`、`--batch-sizes` 和 warmup 请求数设置为对应档位；`max_num_batched_tokens=640`、图捕获尺寸集合、`gpu_memory_utilization=0.8` 和模型/软件版本与已冻结的 b64 baseline 相同。每轮都核对输入 token 的 SHA256 与 b64 baseline 一致。

复现入口：

```bash
cd /root/SpecSLO/llama-pair-20261126
SPECSLO_VISIBLE_DEVICES=0,1,3,7 bash run_baseline_v021.sh <唯一标签> <32|16|8>
python freeze_baseline.py --batch <32|16|8> --tags <三轮标签>
```

冻结文件为 `baseline-v021-llama70b-b{batch}-three-run-mean.json`。正式比较使用该文件记录的均值，不按后续 SpecSLO 结果挑选 baseline 轮次。b64 冻结均值为 122.58 token/s，只适用于 b64。

`gate_llama.py` 按 SpecSLO 结果里的实际 batch 档位选对应冻结文件与同档 baseline 原始轮次，并检查 `auto` 双 batch 模式、输入 token 一致、完整输出、图固定点与零回退。旧 b64 r21 结果已用扩展后的门禁重审，仍为 `pass`。

三档 baseline 冻结后，SpecSLO 的双 batch 初始配置可用 `bash run_spec_batch.sh <32|16|8> <唯一标签> [单轮target上限]` 复测。脚本固定与 b64 最优结果相同的模型、TP1+TP3、γ=4、MC2 OFF、输入 tokenizer、B=128 和类别调度思路，并将 tight/normal 活跃上限随 batch 缩小；它只是待实测的起点，不预先宣称达到 1.5×。

已验证的 b16 配置在 `llama-b64-vchain` 分支中可直接执行 `bash research/specslo-linear-650/reproduction/llama70b/run_candidate_b16.sh <唯一标签>`。它使用本档冻结 baseline 的门禁，默认可见物理 NPU `0,1,3,7`；运行前需按 [REPRODUCE_zh.md](REPRODUCE_zh.md) 准备模型、运行时和工作负载资产。b32 对应 `run_candidate_b32.sh`。

三轮分别启动独立进程并使用独立编译缓存。b32 第 2 轮首次尝试 `...-b32-r2-20261126/` 复用第 1 轮缓存时，在正式测量前因 NPU 图加载设备不匹配失败，没有 Goodput；改用新的运行标签及独立缓存重测。计时只覆盖正式请求，编译和预热不计入 Goodput。运行目录中的 `launch-environment.json` 记录实际缓存目录。

| batch 上限 | baseline 三轮 Goodput | baseline 均值 | SpecSLO 1.5× 门槛 | SpecSLO 最好有效结果 | 结论 |
| ---: | --- | ---: | ---: | ---: | --- |
| 32 | 83.25 / 82.98 / 82.58 | **82.934** | **124.401** | **245.620（2.962×）** | 首轮达标 |
| 16 | 49.876 / 49.821 / 49.869 | **49.855** | **74.783** | **77.189（1.548×）** | 首轮达标 |
| 8 | 31.688 / 31.673 / 31.721 | **31.694** | **47.541** | **109.323（3.449×）** | 关闭 target-only fallback 后达标，待复测 |

Llama b64 的完整方法和已验证结果见 [REPRODUCE_zh.md](REPRODUCE_zh.md)。

b32 首轮 `baseline-results/runs/official-v021-llama70b-b32-b32-r1-20261126/result.json` 的 Raw 为 403.27、Goodput 为 83.62 token/s，达标 96/463（tight 0、normal 0、loose 96）；输入 token SHA256 为 `2327fc4be1069c109fda2450767b5e0e5230a64ae7c6ba74fe38ea22cc754631`，与 b64 冻结 baseline 相同。该值不是固定门槛。

b32 第二轮首次尝试 `...-b32-r2-20261126/` 因共享编译缓存导致图加载设备不匹配，正式测量前失败。使用独立缓存重启的 `...-b32-r2-fresh-20261126/` 随后按用户要求被主动中止，没有有效 `result.json`；排队的 r3、b16、b8 未启动。这些运行均不计入平均值，也不能据此判断 b32 的 1.5× 是否达标。

2026-11-30 从头重测的 b32 三轮均使用物理 NPU `0,1,3,7`，标签为 `r1-20261130`、`r2-20261130`、`r3-20261130`。三轮 Goodput **83.2478395 / 82.9762403 / 82.5778903 token/s**，Raw **401.4973927 / 400.1874921 / 398.2662835 token/s**；每轮均为 96/463 达标（tight 0/271、normal 0/96、loose 96/96）。冻结文件 `baseline-v021-llama70b-b32-three-run-mean.json` 记录三轮合同和逐轮 SHA256，均值 **82.93399003269913**，1.5× 门槛 **124.4009850490487 token/s**。三轮输入 token SHA256 都是 `2327fc4be1069c109fda2450767b5e0e5230a64ae7c6ba74fe38ea22cc754631`。

同卡组的双 batch SpecSLO b32 首轮 `batch-sweep-results/runs/candidate-off-llama70b-b32-r1-20261130/result.json` 使用 1B TP1 draft、70B TP3 target、MC2 OFF、γ=4、B=128、target 单轮上限 16、tight/normal 活跃上限各 8、KV 640 页与入场保护线 639 页。Raw **292.3443**、Goodput **245.6197 token/s**，为冻结 baseline 的 **2.9616×**；达标 **389/463**（tight **229/271**、normal **85/96**、loose **75/96**）。输出完整 118528 token，输入 SHA 与 baseline 一致；图资格三次回放达到固定点，正式阶段门禁 `pass`，独立活跃峰值审计为 **32**。结果 SHA256 `8eef363e029df4741389c30d07f7d67d69e611e7463158cc01f1d836d292684f`。这是单轮有效结果，尚未做同参数复测。

同卡组 b16 baseline 三轮标签同样为 `r1-20261130`、`r2-20261130`、`r3-20261130`，Goodput **49.8763136 / 49.8206527 / 49.8685713 token/s**，Raw **240.5493043 / 240.2808565 / 240.5119637 token/s**。每轮均为 96/463 达标（tight 0/271、normal 0/96、loose 96/96），缺失计时为 0。`baseline-v021-llama70b-b16-three-run-mean.json` 冻结均值 **49.85517923078306**、总体标准差 **0.024617671168182403** 和 1.5× 门槛 **74.78276884617459 token/s**；三轮的输入 token SHA256 与 b32 相同。

双 batch SpecSLO b16 首轮 `batch-sweep-results/runs/candidate-off-llama70b-b16-r1-20261130/result.json` 沿用 γ=4、B=128、target 单轮上限 16，将 tight/normal 活跃上限各设为 4。Raw **124.9604**、Goodput **77.1894 token/s**，相对冻结基线为 **1.5483×**；达标 **286/463**（tight **99/271**、normal **95/96**、loose **92/96**）。完整输出 118528 token，缺失计时 0，三次图资格回放达到固定点，门禁 `pass`。结果 SHA256 `736e61d91939a5bbbb1af45794b239dd140cc534dda95f746eb6d4857c9e4cf3`。仅一轮有效候选，达标余量较小，后续应复测稳定性。

同卡组 b8 baseline 三轮标签为 `r1-20261130`、`r2-20261130`、`r3-20261130`，Goodput **31.6883995 / 31.6728368 / 31.7209053 token/s**，Raw **149.7115202 / 149.6379943 / 149.8650934 token/s**。每轮均为 98/463 达标（tight 0/271、normal 2/96、loose 96/96），缺失计时为 0。`baseline-v021-llama70b-b8-three-run-mean.json` 冻结均值 **31.6940472154473**、总体标准差 **0.02002610511274235** 和 1.5× 门槛 **47.54107082317095 token/s**；三轮的输入 token SHA256 与 b32、b16 相同。

b8 SpecSLO 首次尝试 `candidate-off-llama70b-b8-r1-20261130` 在图准备期间触发原先固定的 1800 秒 worker 回复超时，四个 rank 尚未返回，没有 `result.json`，故不能计入性能比较。`body_candidate.sh` 已允许用 `SPECSLO_WORKER_TIMEOUT_SECONDS` 调整该等待上限；b8 复测将它设为 7200 秒，外层运行上限为 14400 秒。此改动只影响等待超时，不改变计时口径或算法参数。

小 batch 的下一项候选是关闭活跃请求数不超过 4 时的 target-only fallback。已完成结果中，b16 的 `request_verification_rounds` 有 165 个 tight 请求为 0，worker 记录 `spec_rhythm_target_fallback_rows=42812`；b32 同项只有 562。这个计数提示 b16 有大量请求在目标模型上直接逐 token 生成，但尚不能单凭它认定关闭 fallback 会提高 Goodput。`run.sh` 已允许覆盖 `SPECSLO_TARGET_FALLBACK_MAX_BATCH`，后续以完整 b8 结果验证。

b8 第二次尝试 `candidate-off-llama70b-b8-r2-20261130-timeout7200/result.json` 完成严格资格回放三轮和正式 463 请求，门禁 `pass`，完整输出 118528 token，缺失计时 0，固定点为真。Raw **55.7989649**、Goodput **11.5695478 token/s**，仅为三轮基线均值的 **0.3650×**；达标 tight **0/271**、normal **0/96**、loose **96/96**。其 target-only fallback 为 **93989 行**，占输出 token 数的约 **79.3%**；全部 tight、normal 请求的 `request_verification_rounds` 均为 0，平均 TPOT 分别约 **53.36/53.46 ms**。因此该配置让最需要加速的两类请求没有进入投机验证。

第三次尝试 `candidate-off-llama70b-b8-r3-20261130-no-fallback/result.json` 只将 `SPECSLO_TARGET_FALLBACK_MAX_BATCH` 从 4 改为 0，其余正式算法参数不变。Raw 和 Goodput 均为 **109.3228525 token/s**，相对已冻结 b8 baseline 为 **3.4493×**；tight **271/271**、normal **96/96**、loose **96/96**，全部 **463/463** 达标。三类平均 TPOT 为 **23.52 / 27.66 / 73.82 ms**，target-only fallback 行数为 **0**，投机接受率为 **0.5719**。完整输出 118528 token，缺失计时 0，图资格三次回放达到固定点，机制门禁 `pass`。结果 SHA256 为 `9b29a94ffab770b19329a2a9b1b73829abfdbdb532554afcfa510e20cd717e71`。这是首个有效的关闭 fallback 结果，仍需独立复测。

上述最终复测计划现已完成，结果和新冻结门槛见本页顶部。旧 b64 记录使用物理卡 `1,2,3,4`；最终四档统一使用 `0,1,3,7`，旧 b64 均值没有混入新卡组门槛。
