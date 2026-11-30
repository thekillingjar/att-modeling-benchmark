# ATT 模型误差基准

面向 **Ascend 910B / 950、CANN 9.2.0** 的独立 API 基准仓库。
**75 个 API 现在均有具名 `.asc` 源文件**，位于 [`native/api/`](native/api/)，完整清单见
[`native/COVERAGE.md`](native/COVERAGE.md)。每个 API 50 个不同输入配置，共 3,750 例。

运行、编译、生成用例、golden 与报告均不依赖 Graph-autofusion checkout、模块或库。
必要的独立扩展头保存在 `native/vendor/`，只在开发时提取；运行时不下载或访问上游。
官方接口按 AscendC `v9.2.0` 标签核对，证据见 `native/source_provenance.json`。

## 当前完成范围

| 项目 | 状态 |
|---|---|
| 75 个 API 的 `.asc`、host 生命周期和输出导出 | 已实现并接线 |
| 全部 API 的 50 例、物理布局、CPU golden、多输出校验 | 已实现并完成本地验证 |
| 950 原生入口 | 75 个 |
| 910B 原生入口 | 74 个；NDDMA 的 MultiCopyParams 接口在 CANN 9.2.0 仅向 3510 开放 |
| ASC 编译、真实设备执行 | **尚未验证**；开发机无 CANN 编译器/NPU |
| 独立预测器 | 仍为 950 的 9 个 API；910B 的 8 个旧模型参数物理单位待确认 |
| 全部 75 个 API 的 MAE/MSE | **尚未完成**；新增执行入口不代表预测模型也已全部移植 |

本次补齐的是全部 API 的原生执行和正确性验证。不能将“源码齐备”理解为“已在两台设备编译/运行通过”，
也不能将“已采集性能”理解为“已经有对应的可信预测”。没有预测的点仍保存实测，MAE/MSE 留空。

## 设备上编译与运行

设备端需要 Linux、Ascend 驱动、CANN Toolkit **9.2.0**、ASC CMake 工具链、msprof、CMake、
Python 3.9+。Python 只用标准库。复制本仓库到两台机器，先加载对应 Toolkit 的 `set_env.sh`。

```bash
# 分别在两台机器上先检查全量编译，每个 API/dtype 独立构建，限制 -j 8
python3 tools/run_device.py results/910b-build --profile 910b --device 0 --build-only
python3 tools/run_device.py results/950-build --profile 950 --device 0 --build-only

# 编译 + 50 例/API + 每例 5 次采集 + golden 校验 + 报告
python3 tools/run_device.py results/910b-run --profile 910b --device 0
python3 tools/run_device.py results/950-run --profile 950 --device 0

# 也可先跑指定 API
python3 tools/run_device.py results/950-reduce --profile 950 --device 0 \
  --instructions ReduceSum ArgMaxMultiRPhase1 FlashSoftmax
```

不检查 CANN 版本，也不查找或调用 `npu-smi`。9.2.0 是代码的目标版本，不会被记录为已探测的实际版本。
仍检查实际 `aclrtGetSocName()`，`--device` 同时传给设备探测和执行程序。
910B 配置 `dav-2201`，950 配置 `dav-3510`；新批次必须使用新目录。
`build_status.json` 记录每个 API/dtype 的真实编译结果，失败不阻止其他 API 的编译。
编译成功后才进入该 API 的执行。全部批次退出码：0=完整，2=有不支持项/缺失预测/未完成测量，1=环境或输入错误。
`--build-only` 返回 1 表示有编译失败；910B 全量编译返回 2 时先查看是否仅为已注明的 NDDMA 排除。

手动编译单个 `.asc`（示例：950 的 float32 Add）：

```bash
cmake -S native -B build/950-Add-f32 \
  -DCMAKE_ASC_RUN_MODE=npu -DCMAKE_ASC_ARCHITECTURES=dav-3510 \
  -DBENCH_API=Add -DBENCH_INPUT_TYPE=float -DBENCH_OUTPUT_TYPE=float
cmake --build build/950-Add-f32 -j 8
```

产物为 `build/950-Add-f32/att_api_bench`，参数是 `input_directory output_directory device`。
输入目录中的 `request.bin`、`.bin` 输入与 golden 由 `--prepare-only` 生成。建议使用统一 runner，
它会按实际 dtype 自动选择编译参数、创建输出目录并执行输出校验。

## 无设备准备与本地验证

```bash
python3 bench.py check
python3 tools/build_suite.py       # 从仓内 catalog 重建全部样例
python3 tools/generate_native.py   # 重生成 65 个 vector API 源码；10 个 memory/cube 源码显式维护
python3 -m unittest discover -s tests -v

python3 tools/run_device.py results/910b-plan --profile 910b --prepare-only
python3 tools/run_device.py results/950-plan --profile 950 --prepare-only
```

离线准备会生成真实二进制输入和 CPU golden，不生成伪造性能值。
已准备的最新批次为 `results/910b-complete-source-plan/` 和 `results/950-complete-source-plan/`。
历史 `planned` 目录保留其原始 case 快照；新增输入契约以仓内 `cases/` 和新批次为准。

## 输入与校验契约

- fp16/fp32、整数、bool 分开处理，覆盖小尺寸、向量边界、尾块、不同规模；需要符号分支的 API 含负数和零。
- `ArgMax` 使用 float32/int32 输入及 int64 索引；Phase1 校验索引和值，Phase2 校验从候选索引映射回原始索引。
- `FlashSoftmax` 校验 `exp(x-rowmax)`、行和、行最大值三个输出，不能用归一化 Softmax 的 golden 替代。
- `DropOut` 的 bool 输入转换为 bit-packed mask，并固定调用 bit-mask 模式；Gather 索引转为字节 offset。
- NDDMA 按 GM stride 装填物理输入；RemovePad、Broadcast、Transpose 使用各自的布局参数。
- 910B Transpose 使用按二维 permutation 生成的 Gather offsets；950 使用独立保存的 TransposeExtend。
- 原生 host 检查文件长度、ACL 错误、缓冲区预算，输出先写入非零哨兵，GPU 输出落盘后由 Python 独立比较 golden。
- 所有输出都必须通过：整数/bool 精确比较；浮点使用明确的容差并拒绝不符合预期的 NaN/Inf。
- 向量缓冲区总预算 160 KiB，为运行时预留空间；每例 request 明确记录真实输入/输出字节数和 scratch 大小。

## 性能采集口径

Vector/Load/Store/NDDMA 运行单 block、一次被测操作，按对应的 VEC/MTE2/MTE3 计数读取周期。
均包含其 wrapper 在同一流水上的开销，没有把 kernel 总耗时替换成单条指令周期。

MatMul 与六种 Cube 搬运使用 **成对运行**：控制组目标阶段 1 次，样本组目标阶段 9 次，
其他准备、伴随搬运和验证步骤相同，按 `(sample_cycles - control_cycles) / 8` 估计目标阶段平均成本。
目标阶段分别为 DataCopy、LoadData(A)、LoadData(B)、Mmad、Fixpipe；循环内含必要同步。
每对运行都检查完整矩阵输出，差值非正时标记失败。
这是重复执行下的差分成本，不能直接当作冷启动单次延迟；相应预测模型接入前不自动比较。

`MoveL2ToL1` / `MoveL0cToL2` 使用 normal cache hint，GM 版本使用 cache bypass。
**cache hint 不能证明实际 L2 命中**，报告保留此限制；需要目标设备的 cache counter 才能进一步判定。

每例取 5 次有效测量的中位数。任意一次校验失败、必需 counter 缺失、多条目标 kernel 记录或非正周期，
该例均视为未完成。原始 profiling、命令、输出和校验记录全部保留；不跨历史批次读取数据。
910B/950 的实际 profiler 字段仍需上板确认，字段不符会明确报错，不通过猜测频率转换或字段替换掩盖。

## MAE/MSE 与两机对比

```bash
python3 bench.py report results/910b-run
python3 bench.py report results/950-run
python3 tools/compare_devices.py results/910b-run results/950-run \
  --output results/device-comparison.csv
```

两份结果必须使用相同逻辑输入；不检查或限制 CANN 版本，按设备分别统计，不合并两代硬件。
`summary.csv`、`points.csv`、`report.json`、`report.md` 显示“可比较 / 已测 / 计划”。
MAE=`mean(abs(predicted-measured))`；MSE=`mean((predicted-measured)^2)`；另输出 RMSE/Bias。
MAE 单位为 cycles 或 us，MSE 为其平方；空值不是零误差。

预测在实测前冻结，报告拒绝中途修改的预测文件。910B 旧表未明确物理单位，原始数值保存在
`prediction_details.json.raw_value`；在单位及 node/pipe 头开销口径确认前不计算误差。
其余未移植模型也显式记录 `model_not_ported`。本仓库没有针对 CANN 9.2.0 的新拟合结果。

## 来源

`native/vendor/manifest.json` 保留独立扩展头的来源及哈希；`native/source_provenance.json` 保留官方 9.2.0
接口证据；`models/provenance.json` 保留模型来源。只需本仓库和 CANN，原仓库和 asc-devkit checkout
都不是运行依赖。许可证与派生代码声明见 `LICENSE` 和 `NOTICE.md`。
