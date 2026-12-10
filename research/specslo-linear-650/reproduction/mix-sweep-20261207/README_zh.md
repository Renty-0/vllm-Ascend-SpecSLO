# 同一推理源码的双模型 Goodput 复测

2026-12-09 的 r35 使用生产源码提交 `d8539a81`。Llama target 与 draft 的 Llama 3 缩放路径均读取检查点的 RoPE 基数 500000。该提交之前在同一 Transformers 环境中使用默认基数 10000 的 Llama 候选撤出验收。Qwen3-32B 和 0.6B 使用默认 RoPE 路径，修复前后基数均为 1000000。

占比实验固定 463 个到达时刻和每次 256 个输出 token，按各类配额从原始请求池抽取题目，池内条目不足时循环取样。按完整 prompt 去重，原始序列包含 307 道不同输入，40%、50%、60%、70% 四份清单分别包含 289、302、301、260 道。同一占比的候选与原生使用相同清单，跨占比的绝对 Goodput 也会受到输入组成变化的影响。[清单生成程序](generate_mix_manifests.py) · [种子、配额与哈希](manifests/provenance.json)

最终验收覆盖 16 组。原始负载的 8 组均满足各自条件，Qwen b8、b16 按 463/463 达标且 Goodput 高于原生均值验收。b64 的 40%、50%、60%、70% tight 共 8 组全部超过 1.5×，Qwen 最低为 1.773×，Llama 最低为 2.110×。以发布版脚本重新核对了全部 48 轮原生基线、16 轮 SpecSLO 和 8 对跨模型记录。

## b64，40% tight

463 个请求中 tight、normal、loose 分别有 185、139、139 个，每请求生成 256 个 token。两边使用相同的到达时刻、提示和完整清单。逐请求按引擎内 paper TPOT 的 40/50/150 ms 判断达标，Goodput 为达标请求生成的 token 总数除以整轮秒数。原生基线为 vLLM-Ascend v0.21.0，target TP4。SpecSLO 为 draft TP1、target TP3，使用相同四张 910B2。

| 模型 | 官方三轮 Goodput | 基线均值 | r35 Goodput | 倍率 | tight / normal / loose 达标数 |
|---|---|---:|---:|---:|---|
| Llama 3.1 70B + 3.2 1B Instruct | 168.46 / 168.35 / 168.26 | 168.36 | 355.30 | 2.110× | 134 / 112 / 139 |
| Qwen3-32B + Qwen3-0.6B | 363.79 / 358.97 / 357.47 | 360.08 | 638.42 | 1.773× | 142 / 138 / 139 |

Llama 的 Raw 为 427.29 token/s，整轮 277.40 秒。三轮原生基线之间逐请求首 token 均有 463/463 个一致，SpecSLO 对各轮有 461/463 个一致。逐请求统计从首 token 起连续相同的长度，SpecSLO 对三轮基线的中位数分别为 201、192、186 个 token。r32 在相同清单下对三轮都是 355/463、中位数 10。[三轮基线和 Goodput 审计](results/llama-b64-mix40-g5-r35-rope-three-run-audit.json) · [生成 token 对照](results/llama-b64-mix40-g5-r35-rope-greedy-tokens.json)

Qwen 的 Raw 为 705.46 token/s，419/463 个请求达标，整轮 168.01 秒。对三轮原生基线首 token 均为 463/463 个一致，共同前缀中位数为 92、97、95 个 token。两组候选均以生产源码提交 `d8539a81` 运行，通过图固定点和零形状、容量回退检查。该数据对应 b64 的 40% tight 档。[Qwen 性能审计](results/qwen-b64-mix40-g5-r35-rope-three-run-audit.json) · [输出 token 对照](results/qwen-b64-mix40-g5-r35-rope-greedy-tokens.json) · [跨模型源码与设备核对](results/same-code-b64-40.json)

## b64，原始请求序列

原始序列的 463 个请求中有 271 个 tight、96 个 normal 和 96 个 loose。两组模型都固定 γ=4，分别在自身的三轮原生基线均值上验收 1.4×。

| 模型 | 官方三轮 Goodput | 基线均值 | r35 Goodput | 倍率 | Raw | tight / normal / loose 达标数 |
|---|---|---:|---:|---:|---:|---|
| Llama | 122.39 / 122.11 / 121.20 | 121.90 | 294.02 | 2.412× | 336.96 | 249 / 80 / 75 |
| Qwen | 283.88 / 393.77 / 379.76 | 352.47 | 675.76 | 1.917× | 739.67 | 231 / 96 / 96 |

Llama 原生三轮的 loose 都有 96 个达标，tight 和 normal 均为零。Qwen 原生三轮的 normal 分别有 29、72、73 个达标，是该档 Goodput 波动的主要来源。三轮均值包含所有预定轮次。两组候选在相同推理源码、扩展、共享脚本和卡上复测。[Llama 对照](results/llama-b64-original-r35-rope-three-run-audit.json) · [Qwen 对照](results/qwen-b64-original-r35-rope-three-run-audit.json) · [同代码核对](results/same-code-b64-original.json)

## b32 和 b16，原始请求序列

下表使用与 b64 相同的 463 个请求。Qwen b16 的原生三轮和 SpecSLO 均有 463/463 个达标，SpecSLO 的整轮时间由原生平均 252.45 秒缩短到 229.42 秒。该档按约定验收 100% SLO 且 Goodput 高于基线，其余三行按 1.4× 验收。

| 全局 batch 上限 | 模型 | 原生三轮 Goodput | 原生均值 | SpecSLO Goodput | 倍率 | tight / normal / loose 达标数 | 对照 |
|---:|---|---|---:|---:|---:|---|---|
| 32 | Llama | 82.88 / 82.68 / 82.92 | 82.83 | 308.41 | 3.724× | 248 / 85 / 96 | [审计](results/llama-b32-original-r35-rope-three-run-audit.json) |
| 32 | Qwen | 390.57 / 395.30 / 424.11 | 403.33 | 664.65 | 1.648× | 245 / 96 / 96 | [审计](results/qwen-b32-original-r35-rope-three-run-audit.json) |
| 16 | Llama | 50.02 / 50.01 / 50.00 | 50.01 | 212.85 | 4.256× | 269 / 96 / 96 | [审计](results/llama-b16-original-r35-rope-three-run-audit.json) |
| 16 | Qwen | 469.74 / 468.76 / 470.05 | 469.52 | 516.65 | 1.100× | 271 / 96 / 96 | [审计](results/qwen-b16-original-r35-rope-three-run-audit.json) |

两个 batch 的跨模型核对均确认推理源码、共享启动脚本、设备一致。[b32 核对](results/same-code-b32-original.json) · [b16 核对](results/same-code-b16-original.json)

## b8，原始请求序列

| 模型 | 原生三轮 Goodput | 原生均值 | SpecSLO Goodput | 倍率 | SpecSLO 达标请求 | 对照 |
|---|---|---:|---:|---:|---:|---|
| Llama | 31.90 / 31.54 / 31.97 | 31.80 | 125.06 | 3.932× | 463/463 | [审计](results/llama-b8-original-r35-rope-three-run-audit.json) |
| Qwen | 271.06 / 267.74 / 270.19 | 269.66 | 289.79 | 1.075× | 463/463 | [审计](results/qwen-b8-original-r35-rope-three-run-audit.json) |

Llama 的原生 Raw 三轮平均为 149.24 token/s，SpecSLO 为 125.06 token/s。原生 tight 三轮均为 0/271，SpecSLO 为 271/271。Qwen 的基线与候选均为 463/463 达标，Goodput 提升 7.47%。[b8 同代码核对](results/same-code-b8-original.json)

## b64，严格请求占比对照

各档固定原生三轮均值后验收 1.5×，记录每个档位实际运行的候选。单位为 token/s。

| tight 占比 | 模型 | 原生三轮 Goodput | 原生均值 | SpecSLO Goodput | 倍率 | tight / normal / loose 达标数 | 记录 |
|---:|---|---|---:|---:|---:|---|---|
| 40% | Llama | 168.46 / 168.35 / 168.26 | 168.36 | 355.30 | 2.110× | 134 / 112 / 139 | [审计](results/llama-b64-mix40-g5-r35-rope-three-run-audit.json) |
| 40% | Qwen | 363.79 / 358.97 / 357.47 | 360.08 | 638.42 | 1.773× | 142 / 138 / 139 | [审计](results/qwen-b64-mix40-g5-r35-rope-three-run-audit.json) |
| 50% | Llama | 140.74 / 143.19 / 142.87 | 142.27 | 349.74 | 2.458× | 182 / 96 / 116 | [审计](results/llama-b64-mix50-g5-r35-rope-three-run-audit.json) |
| 50% | Qwen | 311.35 / 306.93 / 314.84 | 311.04 | 633.44 | 2.037× | 178 / 115 / 116 | [审计](results/qwen-b64-mix50-g5-r35-rope-three-run-audit.json) |
| 60% | Llama | 119.40 / 121.13 / 120.83 | 120.45 | 345.38 | 2.867× | 240 / 77 / 93 | [审计](results/llama-b64-mix60-g5-r35-rope-three-run-audit.json) |
| 60% | Qwen | 348.44 / 347.00 / 350.91 | 348.78 | 686.21 | 1.967× | 243 / 92 / 93 | [审计](results/qwen-b64-mix60-g5-r35-rope-three-run-audit.json) |
| 70% | Llama | 94.80 / 95.12 / 95.11 | 95.01 | 242.75 | 2.555× | 246 / 58 / 70 | [审计](results/llama-b64-mix70-g5-r35-rope-three-run-audit.json) |
| 70% | Qwen | 355.80 / 359.65 / 357.49 | 357.65 | 682.00 | 1.907× | 270 / 69 / 70 | [审计](results/qwen-b64-mix70-g5-r35-rope-three-run-audit.json) |

各档位的生产源码、编译扩展、共享启动脚本与设备核对见 [40%](results/same-code-b64-40.json) · [50%](results/same-code-b64-50.json) · [60%](results/same-code-b64-60.json) · [70%](results/same-code-b64-70.json)。

## 运行方式

以下命令从本目录运行。宿主需要已有的 CANN 9.0、Python 3.11、原生 v0.21.0 检出、预编译 Ascend 扩展和模型文件。路径见 `run_shared_baseline.sh`、`run_llama_candidate.sh` 和 `run_qwen_candidate.sh`。实验机分配的四张物理卡为 1、2、6、7。Qwen 使用已测 MC2 配置，Llama 关闭 MC2，两侧配置分别与各自基线匹配。

```bash
export SPECSLO_REQUEST_MANIFEST="$PWD/manifests/mix-tight-40-gamma5.jsonl"
sha256sum "$SPECSLO_REQUEST_MANIFEST"
for i in 1 2 3; do
  bash run_shared_baseline.sh llama 64 "mix40-repro-r$i"
done

SPECSLO_BATCH_SIZE=64 SPECSLO_GAMMA=5 SPECSLO_MIN_GAMMA=5 \
SPECSLO_VERIFICATION_BUDGET=160 SPECSLO_MAX_TARGET_BATCH=20 \
SPECSLO_NUM_KVCACHE_BLOCKS=512 SPECSLO_ADMISSION_KV_GUARD_PAGES=511 \
SPECSLO_LOOSE_ACTIVE_CAP=4 SPECSLO_SLO_HOME_PARTITION=1 \
SPECSLO_EARLY_CURRENT_MIXED_TARGET_SUBMIT=1 \
bash run_llama_candidate.sh 40 llama-b64-mix40-r35-repro
```

使用同一清单将基线命令的 `llama` 换成 `qwen` 可测 Qwen TP4。Qwen 候选运行 `bash run_qwen_candidate.sh 40 qwen-b64-mix40-r35-repro`，实际固定 γ=4，清单允许的上限为 5。启动前两组模型都校验生产源码和共享脚本的哈希。重新运行时使用新的标签。

每轮官方输出目录有 `run.log` 和 `result.json`。先对每轮执行 `audit_baseline_graph_log.py --log <run.log> --batch 64 --output <同目录>/graph-audit.json`。随后运行 `freeze_mix_baseline.py`，以三次官方结果的算术平均冻结基线。候选生成 `mechanism-gate.json` 后，用 `audit_three_run_baseline.py --min-ratio 1.5` 对照同清单，并用 `audit_greedy_outputs.py` 比较输出 token。各工具的 `--help` 列出完整参数。发布记录中的绝对路径及哈希对应采样时的实验目录。

原始序列 b64 使用以下参数。给原生基线也导出同一清单，分别对两个模型各运行三次 `run_shared_baseline.sh`。这里显式传入清单路径，候选命令中的 `60` 仅是启动脚本的档位参数。

```bash
export SPECSLO_REQUEST_MANIFEST="$PWD/manifests/original.jsonl"
SPECSLO_BATCH_SIZE=64 SPECSLO_MAX_TARGET_BATCH=16 \
SPECSLO_TIGHT_ACTIVE_CAP=8 SPECSLO_NORMAL_ACTIVE_CAP=8 SPECSLO_NORMAL_ACTIVE_HARD_CAP=8 \
SPECSLO_LOOSE_ADMISSION_TIGHT_GATE=0 SPECSLO_LOOSE_ADMISSION_NORMAL_GATE=0 \
bash run_llama_candidate.sh 60 llama-b64-original-repro
SPECSLO_BATCH_SIZE=64 SPECSLO_MAX_TARGET_BATCH=32 \
bash run_qwen_candidate.sh 60 qwen-b64-original-repro
```

原始序列 b32、b16、b8 使用上面的 `SPECSLO_REQUEST_MANIFEST`，原生采用相应的 batch 上限，各运行三轮。

```bash
for batch in 32 16 8; do
  class_cap=$((batch / 4))
  target_cap=$((batch < 16 ? batch : 16))
  fallback_cap=4
  if [[ $batch -le 16 ]]; then fallback_cap=0; fi
  SPECSLO_BATCH_SIZE=$batch SPECSLO_MAX_TARGET_BATCH=$target_cap \
  SPECSLO_TIGHT_ACTIVE_CAP=$class_cap SPECSLO_NORMAL_ACTIVE_CAP=$class_cap \
  SPECSLO_NORMAL_ACTIVE_HARD_CAP=$class_cap SPECSLO_TARGET_FALLBACK_MAX_BATCH=$fallback_cap \
  SPECSLO_LOOSE_ADMISSION_TIGHT_GATE=0 SPECSLO_LOOSE_ADMISSION_NORMAL_GATE=0 \
  SPECSLO_WORKER_TIMEOUT_SECONDS=7200 SPECSLO_RUN_TIMEOUT_SECONDS=14400 \
  bash run_llama_candidate.sh 60 "llama-b${batch}-original-repro"

  SPECSLO_BATCH_SIZE=$batch SPECSLO_MAX_TARGET_BATCH=$batch \
  SPECSLO_GAMMA=4 SPECSLO_MIN_GAMMA=4 SPECSLO_VERIFICATION_BUDGET=128 \
  SPECSLO_WORKER_TIMEOUT_SECONDS=7200 SPECSLO_RUN_TIMEOUT_SECONDS=14400 \
  bash run_qwen_candidate.sh 60 "qwen-b${batch}-original-repro"
done
```

对 Qwen 原始序列 b8、b16，在 `audit_three_run_baseline.py` 中添加 `--saturated-slo-exception`，它会检查 SpecSLO 全部 463 个请求达标且 Goodput 高于冻结均值。其余原始序列对照使用 `--min-ratio 1.4`。

四个占比档在各自的同一份清单上验证原生和候选。复现 50%、60% 或 70% 时，在上面的 40% 命令中同时更换清单、位置参数和输出标签。例如 70% 使用以下命令，另外两个档位只需改变 `share`。Qwen 四档均固定 γ=4、B=128，Llama 四档均固定 γ=5、B=160。

```bash
share=70
export SPECSLO_REQUEST_MANIFEST="$PWD/manifests/mix-tight-${share}-gamma5.jsonl"
for model in llama qwen; do
  for round in 1 2 3; do
    bash run_shared_baseline.sh "$model" 64 "mix${share}-repro-r${round}"
  done
done
SPECSLO_BATCH_SIZE=64 SPECSLO_GAMMA=5 SPECSLO_MIN_GAMMA=5 \
SPECSLO_VERIFICATION_BUDGET=160 SPECSLO_MAX_TARGET_BATCH=20 \
SPECSLO_NUM_KVCACHE_BLOCKS=512 SPECSLO_ADMISSION_KV_GUARD_PAGES=511 \
SPECSLO_LOOSE_ACTIVE_CAP=4 SPECSLO_TIGHT_ACTIVE_CAP=8 SPECSLO_SLO_HOME_PARTITION=1 \
SPECSLO_EARLY_CURRENT_MIXED_TARGET_SUBMIT=1 \
bash run_llama_candidate.sh "$share" "llama-b64-mix${share}-r35-repro"
SPECSLO_BATCH_SIZE=64 SPECSLO_MAX_TARGET_BATCH=32 \
SPECSLO_GAMMA=4 SPECSLO_MIN_GAMMA=4 SPECSLO_VERIFICATION_BUDGET=128 \
bash run_qwen_candidate.sh "$share" "qwen-b64-mix${share}-r35-repro"
```
