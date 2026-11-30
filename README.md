# ATT 模型误差基准

面向 **Ascend 910B / 950、CANN 9.2.0** 的独立 API 基准仓库。
**75 个 API 现在均有具名 `.asc` 源文件**，位于 [`native/api/`](native/api/)，完整清单见
[`native/COVERAGE.md`](native/COVERAGE.md)。每个 API **10 个**不同输入配置，共 **750 例**。

运行、编译、生成用例、golden 与报告均不依赖 Graph-autofusion checkout、模块或库。
必要的独立扩展头保存在 `native/vendor/`，只在开发时提取；运行时不下载或访问上游。
官方接口按 AscendC `v9.2.0` 标签核对，证据见 `native/source_provenance.json`。

## 当前完成范围

| 项目 | 状态 |
|---|---|
| 75 个 API 的 `.asc`、host 生命周期和输出导出 | 已实现并接线 |
| 全部 API 的 10 例、物理布局、CPU golden、多输出校验 | 已实现并完成本地验证 |
| 950 原生入口 | 75 个 |
| 910B 原生入口 | 74 个；NDDMA 的 MultiCopyParams 接口在 CANN 9.2.0 仅向 3510 开放 |
| ASC 编译、真实设备执行 | **尚未验证**；开发机无 CANN 编译器/NPU |
| 独立预测器 | 覆盖全部 API 的公式或明确排除判定；910B 580/750，950 610/750 个可比较预测 |
| 全部 75 个 API 的 MAE/MSE | 实测通过的可比较点自动计算；不匹配范围/缺少原始模型的点保留排除理由 |

每个 API 保留 10 例，每例实测 5 次取中位数。当前使用带 `.large.` 标记的新 case ID，避免与旧的小尺寸结果混用。

- MatMul 与 Cube 搬运：固定 `N=32`；`(M,K)` 为 `(64,64)、(80,64)、(96,64)、(112,64)、(128,64)、
  `(64,96)、(80,96)、(96,96)、(112,96)、(128,96)`，输入 fp16、输出 fp32。
- 逐元素/普通拷贝/Gather：每种 dtype 覆盖 4096、5120、6144、7168、8192 个元素；bool 逻辑第二组加 256 以保持样例不同。
- 归约/转置/RemovePad/NDDMA：主体为 64 行 × 64/80/96/112/128 列；bool 归约第二组宽度增加 80。
- Broadcast：输出同量级矩阵，输入保留广播维度 1；FlashSoftmax 使用 64×64 到 64×128 的对齐矩阵及中间行数。

Cube 最大 A 为 24 KiB，B 为 6 KiB，C 为 16 KiB；没有通过放大到超出 L0 容量来假装支持大矩阵。
所有输入的物理布局和 UB scratch 仍由离线准备检查；实际 ASC 编译/上板结果需要在设备验证。
原有结果目录保持原样；旧结果的重新评估继续使用其自己的 case 快照。

预测器是仓内原始参数表与公式的数值移植，不依赖 CANN 或 Graph-autofusion 库。
**910B 的 580 点中有 160 点是原 ATT 明确注册的 kUnitVector 常数占位模型**，已在报告中单列；
其余 420 点来自专用或基础 API 模型。950 的 610 点无这类常数占位预测。
没有用实测数据拟合或调整这些预测。

不能强行让全部 750 点都产生误差：原模型缺失、类型不支持、AR/RA 不同、MTE2/MAC 不同、
单次成本与差分成本不同都会排除。逐项原因见新批次的 `prediction_coverage.md`，不是笼统的 model_not_ported。
这也意味着全量运行可能以退出码 2 结束，但报告中的有效点仍可用于分析。

## 设备上编译与运行

设备端需要 Linux、Ascend 驱动、CANN Toolkit **9.2.0**、ASC CMake 工具链、msprof、CMake、
Python 3.9+。Python 只用标准库。复制本仓库到两台机器，先加载对应 Toolkit 的 `set_env.sh`。

```bash
# 分别在两台机器上先检查全量编译，每个 API/dtype 独立构建，限制 -j 8
python3 tools/run_device.py results/910b-build --profile 910b --device 0 --build-only
python3 tools/run_device.py results/950-build --profile 950 --device 0 --build-only

# 编译 + 10 例/API + 每例 5 次采集 + golden 校验 + 报告
python3 tools/run_device.py results/910b-run --profile 910b --device 0
python3 tools/run_device.py results/950-run --profile 950 --device 0

# 也可先跑指定 API
python3 tools/run_device.py results/950-reduce --profile 950 --device 0 \
  --instructions ReduceSum ArgMaxMultiRPhase1 FlashSoftmax
```

不检查 CANN 版本，也不查找或调用 `npu-smi`。9.2.0 是代码的目标版本，不会被记录为已探测的实际版本。
默认不启动独立 Python/ctypes 设备探测，`--build-only` 不初始化 ACL，也不需要 msprof。
实测时由原生 host 在 aclrtSetDevice 后调用 aclrtGetSocName 并校验编译目标；`--device` 传给该原生程序。
预测文件的 target 使用 `profile:950` / `profile:910b` 声明标签，不伪称已探测的型号；实际型号另存为
`device_identity.json` 和 manifest 的 observed_soc，同一批次所有有效测量必须来自相同实际 SoC。
初始化/清理阶段会在 execution.log 中输出 ATT_STAGE；如果仍超时，可据此定位 aclInit、aclrtSetDevice
或 finalize。取消预探测并不保证设备驱动初始化本身不会阻塞。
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
最新大尺寸输入和预测清单位于 `results/910b-large-plan/` 和 `results/950-large-plan/`；历史目录保持原样。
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

预测在实测前冻结，报告拒绝中途修改的预测 CSV 和预测明细。公式单位按原 ATT 的 pipe-cycle
契约解释：V1 的 CopyPerf、SoftmaxFlashV2、DropoutCompute 等明确计算 cycles，基础线性表的结果直接进入
同一 pipe 累加链，没有额外的 ns/us 转换。V1 标定环境及频率的原始元数据仍缺失，**不代表已核验历史标定环境**。
V2 的 MicroAPI 表明确使用 latency/throughput cycles；不进行猜测频率的换算。
图级 pipe startup 不擅自添加到单节点/单 API 预测；原公式中的近似、dtype fallback、缺项零贡献和占位模型
全部保留，并通过 model_kind/source/note 说明。本仓库没有新拟合结果。

## 离线预测检查与复用已有实测

无需设备、CANN 或 npu-smi 即可看到上板前的预测覆盖：

```bash
python3 tools/predict.py results/910b-predictions --profile 910b
python3 tools/predict.py results/950-predictions --profile 950
```

会生成 predictions.csv、raw_predictions.csv、prediction_details.json、prediction_summary.json、prediction_coverage.md。
`predictions.csv` 仅保存可比较预测；`raw_predictions.csv` 还展示已能计算但计时范围不匹配的原始估值。
MatMul 的原始 ATT 公式返回 MTE2 估值，会显示在 `raw_predicted`，而当前 kernel 的测量为 MAC，
因此对应的 MAE/MSE 仍为空。扩大 M/N/K 不会消除这种范围不匹配；不能把原始 MTE2 预测直接当作 MAC 预测。
`points.csv` 也包含 raw_predicted、raw_prediction_scope、prediction_reason，缺少 predicted 的原因可直接查看。
离线预测的 target 为 offline:<profile>，不当作真实设备身份。
run_device.py 也会在编译前打印预测数量，运行结束时分别打印可比较、已测、已预测数量。

已有的 50 样例实测无需重跑，可在**新目录**用当前模型重新分析：

```bash
python3 tools/predict.py results/910b-reevaluated --profile 910b \
  --from-run results/910b-run
```

此命令使用原运行的 case 快照（可能仍是 50 例/API），不拿新 10 例配置替换旧输入。
保留原 manifest、预测文件和原始结果；新结果明确标记 retrospective_no_refitting，不能冒称预测在实测前冻结。
原始 profiling 证据继续保存在原目录，新结果通过绝对路径索引它。转移分析结果时需要一起保留原运行目录。
对于超出已移植静态分支范围的旧用例会给出明确排除，而不是使用新样例的预测。

## 来源

`native/vendor/manifest.json` 保留独立扩展头的来源及哈希；`native/source_provenance.json` 保留官方 9.2.0
接口证据；`models/provenance.json` 保留模型来源。只需本仓库和 CANN，原仓库和 asc-devkit checkout
都不是运行依赖。许可证与派生代码声明见 `LICENSE` 和 `NOTICE.md`。

## 子进程退出清理

每次 native bench 都是独立短生命周期进程。结束时保留任务同步、显式 buffer/stream 释放和
aclFinalize，不调用 aclrtResetDevice；默认 Device/Context 资源交由进程退出回收。
日志标记为 `ATT_STAGE=device_cleanup_deferred_to_process_exit`。
这避免逐次显式 reset，但驱动退出回收及 aclFinalize 仍可能等待；不能保证消除所有退出耗时。
该方式仅针对本仓库的独立子进程，不应直接照搬到长期运行并重复切换设备的服务中。
依据：[CANN aclrtResetDevice 接口说明](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/920beta1/API/runtimeapi/aclcppdevg_03_0040.html)。
