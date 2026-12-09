# 同一推理源码的双模型 Goodput 复测

2026-12-09 的 r35 使用生产源码提交 `d8539a81`。Llama target 与 draft 的 Llama 3 缩放路径均读取检查点的 RoPE 基数 500000。该提交之前在同一 Transformers 环境中使用默认基数 10000 的 Llama 候选撤出验收。Qwen3-32B 和 0.6B 使用默认 RoPE 路径，修复前后基数均为 1000000。

## b64，40% tight

463 个请求中 tight、normal、loose 分别有 185、139、139 个，每请求生成 256 个 token。两边使用相同的到达时刻、提示和完整清单。逐请求按引擎内 paper TPOT 的 40/50/150 ms 判断达标，Goodput 为达标请求生成的 token 总数除以整轮秒数。原生基线为 vLLM-Ascend v0.21.0，target TP4。SpecSLO 为 draft TP1、target TP3，使用相同四张 910B2。

| 模型 | 官方三轮 Goodput | 基线均值 | r35 Goodput | 倍率 | tight / normal / loose 达标数 |
|---|---|---:|---:|---:|---|
| Llama 3.1 70B + 3.2 1B Instruct | 168.46 / 168.35 / 168.26 | 168.36 | 355.30 | 2.110× | 134 / 112 / 139 |
| Qwen3-32B + Qwen3-0.6B | 363.79 / 358.97 / 357.47 | 360.08 | 638.42 | 1.773× | 142 / 138 / 139 |

Llama 的 Raw 为 427.29 token/s，整轮 277.40 秒。三轮原生基线之间逐请求首 token 均有 463/463 个一致，SpecSLO 对各轮有 461/463 个一致。逐请求统计从首 token 起连续相同的长度，SpecSLO 对三轮基线的中位数分别为 201、192、186 个 token。r32 在相同清单下对三轮都是 355/463、中位数 10。[三轮基线和 Goodput 审计](results/llama-b64-mix40-g5-r35-rope-three-run-audit.json) · [生成 token 对照](results/llama-b64-mix40-g5-r35-rope-greedy-tokens.json)

Qwen 的 Raw 为 705.46 token/s，419/463 个请求达标，整轮 168.01 秒。对三轮原生基线首 token 均为 463/463 个一致，共同前缀中位数为 92、97、95 个 token。两组候选均以生产源码提交 `d8539a81` 运行，通过图固定点和零形状、容量回退检查。该数据对应 b64 的 40% tight 档。[Qwen 性能审计](results/qwen-b64-mix40-g5-r35-rope-three-run-audit.json) · [输出 token 对照](results/qwen-b64-mix40-g5-r35-rope-greedy-tokens.json) · [跨模型源码与设备核对](results/same-code-b64-40.json)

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
