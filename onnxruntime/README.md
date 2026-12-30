# onnxruntime

ONNX Runtime C API 的仓颉绑定库。运行时加载 ONNX Runtime 共享库，通过不透明的
`OrtApi` 函数指针表调用原生推理接口，为仓颉提供类型安全的张量、会话与推理 API。

## 安装（仓颉中心仓）

```toml
[dependencies]
onnxruntime = "0.20261230.1"
```

## 特性

- 运行时通过 `dlopen` 加载 ONNX Runtime 共享库，自动协商 C API 版本（17~32）
- 完整覆盖：环境生命周期、张量（数值/字节/字符串/序列/映射）、会话推理、会话选项、
  推理选项、I/O 绑定、模型元数据、日志回调、全局线程池、CUDA/TensorRT 等执行提供程序
- 按 `OrtApi` 函数指针表槽位解析函数（槽位序号与 `onnxruntime_c_api.h` 中
  `struct OrtApi` 的字段声明顺序一致），不依赖编译期 C 头文件
- 错误统一以 `OrtException` 抛出；所有句柄实现 `Resource` 接口，支持 `try` 自动关闭

## 环境要求

- 仓颉工具链 1.2.1（`cjc` / `cjpm` / `cjfmt`）
- macOS 上需要设置 `SDKROOT`（`export SDKROOT=$(xcrun --sdk macosx --show-sdk-path)`）
- ONNX Runtime 共享库（实测 1.32.0，要求 C API >= 17）
  - 可用环境变量 `ORT_LIB_PATH` 指定库文件或包含库的目录，
    或在 `initialize()` 前调用 `setSharedLibraryPath(path)`
  - 默认按平台库名搜索：macOS `libonnxruntime.dylib`，Linux `libonnxruntime.so`，
    Windows `onnxruntime.dll`

## 快速开始

```shell
export SDKROOT=$(xcrun --sdk macosx --show-sdk-path)
export ORT_LIB_PATH="/path/to/onnxruntime"   # 库文件或目录

# 在 workspace 根目录：
cjpm build
cjpm test                                     # 73 个单元测试
cjpm run --name onnxruntime_demo              # 基础推理演示（含 shutdown 验证）
cjpm run --name onnxruntime_demo -- --threadpool   # 全局共享线程池模式
cjpm run --name onnxruntime_demo -- --coreml       # 通过 CoreML EP 执行（Apple GPU/ANE）
cjpm run --name onnxruntime_demo -- --webgpu       # 通过 WebGPU EP 执行
```

## GPU 加速

ONNX Runtime 的官方发行包按平台区分加速方式：

- **macOS**（`onnxruntime-osx-arm64-*.tgz` 等）：内置 `CoreMLExecutionProvider`
  与 `WebGpuExecutionProvider`，前者由 CoreML 调度到 Apple GPU/神经引擎，
  后者走 WebGPU。**没有** CUDA/TensorRT 版本（macOS 无 NVIDIA 支持）。
  本机 1.32.0 arm64 库实测两者均可通过
  `SessionOptions.appendExecutionProvider("CoreML" | "WebGPU", opts)` 启用并推理。
- **Linux / Windows**：官方提供 CUDA/TensorRT 的 GPU 包，文件名形如
  `onnxruntime-linux-x64-gpu_cuda12-<ver>.tgz`、
  `onnxruntime-win-x64-gpu_cuda12-<ver>.zip`；Windows 另有 DirectML 包。
  对应绑定侧走 `appendExecutionProvider("CUDA", opts)` 或
  `appendExecutionProvider("TensorRT", opts)`（CUDA / TensorRT 的 V2 API），
  使用时还需确保 ORT 的 provider 动态库（如 `libonnxruntime_providers_cuda.so`）
  在库搜索路径中。

## 使用示例

```cangjie
import onnxruntime.*
import std.collection.HashMap

main(): Int64 {
    initialize()
    println(getVersion())                       // 例如 "1.32.0"

    let opts = newSessionOptions()
    opts.setIntraOpNumThreads(1)
    try (sess = newSession("model.onnx", Some(opts))) {   // 离开作用域自动 close
        let a = createTensor([2, 3], [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32])
        let b = createTensor([2, 3], [10.0f32, 20.0f32, 30.0f32, 40.0f32, 50.0f32, 60.0f32])
        let inputs = HashMap<String, Tensor>()
        inputs.add("A", a)
        inputs.add("B", b)

        let results = sess.run(inputs, Some(["C"]))   // outputNames 传 None 表示全部输出
        let out = results.get("C").getOrThrow()
        let data = tensorData<Float32>(out)           // 复制出的类型化数组
        println(data[0])                              // 11.0

        out.close()
        for ((_, t) in results) { t.close() }
        a.close()
        b.close()
    }
    opts.close()
    shutdown()
    return 0
}
```

## API 概览

**运行时环境**

- `initialize()` / `initializeWithGlobalThreadPools(cfg: ?GlobalThreadPoolConfig)`、`shutdown()`、`isInitialized()`
- `getVersion()`、`apiVersion()`、`setSharedLibraryPath(path)`
- `enableTelemetry()` / `disableTelemetry()`、`availableProviders(): Array<String>`

**张量**

- `createTensor<T>(shape, data)`（`T <: TensorElement & CType`）、`newTensorFromBytes(dtype, shape, data)`
- `createStringTensor(shape, data)`、`stringData(t)`、`t.bytes()`
- `tensorData<T>(t)` — 按元素类型读取为 `Array<T>`
- `t.shape()`、`t.dataType()`、`t.elementCount()`、`t.valueType()`
- `t.isTensor()` / `t.isSequence()` / `t.isMap()`、`t.sequenceLen()`、`t.sequenceAt(i)`
- `newSequence(elements: Array<Tensor>)`、`newMap(keys, values)`、`newMapFromMap(HashMap<Int64, V>)`
- `t.isClosed()` / `t.close()`

**会话**

- `newSession(path, opts)`、`newSessionFromBytes(model, opts)`
- `sess.inputs()` / `sess.outputs(): Array<IOInfo>`（`IOInfo { name, dataType, shape }`）
- `sess.run(inputs, outputNames)`、`sess.runWithOptions(opts, inputs, outputNames)`
- `sess.endProfiling()`、`sess.modelMetadata()`、`sess.close()`

**会话选项 `SessionOptions`**

- `newSessionOptions()`
- 线程与优化：`setIntraOpNumThreads` / `setInterOpNumThreads`、`setGraphOptimizationLevel`、
  `setExecutionMode` / `getExecutionMode`、`disablePerSessionThreads`
- 内存：`enableMemPattern` / `disableMemPattern`、`isMemPatternEnabled`、
  `enableCpuMemArena` / `disableCpuMemArena`
- 其他：`enableProfiling(prefix)` / `disableProfiling`、`addFreeDimensionOverride` /
  `addFreeDimensionOverrideByName`、`addConfigEntry` / `hasSessionConfigEntry` /
  `getSessionConfigEntry`、`addInitializer(name, tensor)`、`setOptimizedModelFilePath`、
  `registerCustomOpsLibrary`、`appendExecutionProvider(name, options)`、
  `setSessionLogID` / `setSessionLogSeverityLevel` / `setSessionLogVerbosityLevel`、
  `setUserLogger(fn: ?LoggerFunc)`、`clone()`、`close()`

**推理选项 `RunOptions`**

- `newRunOptions()`；`setLogVerbosityLevel` / `setLogSeverityLevel` / `setTag`、
  `setTerminate` / `unsetTerminate`、`addConfigEntry`、`close()`

**I/O 绑定与内存信息**

- `newIOBinding(sess)`；`bindInput(name, tensor)`、`bindOutput(name, tensor)`、
  `bindOutputToDevice(name, memInfo)`、`run(opts)`、`outputNames()`、`outputValues()`、
  `clearInputs()` / `clearOutputs()`、`close()`
- `newCPUMemoryInfo()`、`newMemoryInfo(name, allocatorType, id, memType)`

**模型元数据**

- `sess.modelMetadata()`；`producerName()`、`graphName()`、`domain()`、`description()`、
  `graphDescription()`、`version()`、`customMetadataKeys()`、`lookupCustomMetadata(key)`、`close()`

**日志与类型常量**

- `LoggerFunc = (LogLevel, String, String, String, String) -> Unit`、`LOG_LEVEL_*`
- 数据类型 `TENSOR_ELEMENT_DATA_TYPE_*`、优化级别 `GRAPH_OPTIMIZATION_LEVEL_*`、
  执行模式 `EXECUTION_MODE_*`、分配器 `ALLOCATOR_TYPE_*`、内存类型 `MEM_TYPE_*`、
  错误码 `ERROR_CODE_*`
- `TensorElement` 接口为内置数值类型提供元素类型分派，可通过扩展支持自定义类型

**面向对象入口**

核心类型同时提供类静态工厂与实例方法，可按面向对象风格调用（顶层 `newXxx`/`createXxx`
为等价的外观函数）：

- `Tensor.create(shape, data)` / `Tensor.fromBytes(dtype, shape, data)` / `Tensor.fromStrings(shape, data)`
- `t.tensorData<T>()` / `t.stringData()` / `t.bytes()` / `t.shape()` / `t.close()` 等实例方法
- `Tensor.sequence(elements)` / `Tensor.map(keys, values)` / `Tensor.mapFromMap(m)`
- `Session.open(path, opts)` / `Session.fromBytes(model, opts)`
- `SessionOptions.create()`、`RunOptions.create()`、`IOBinding.create(sess)`、
  `MemoryInfo.cpu()` / `MemoryInfo.create(name, allocatorType, id, memType)`

## 设计说明

1. **错误处理**：统一抛出 `OrtException`，其 `code: ErrorCode` 对应 C API 的
   `OrtErrorCode`（如 `ERROR_CODE_INVALID_ARGUMENT`、`ERROR_CODE_NO_SUCH_FILE`）；
   参数校验错误同样抛 `OrtException`。
2. **张量内存**：`createTensor` 将数据复制到由 `LibC.malloc` 分配、`Tensor` 持有的缓冲区，
   再经 `CreateTensorWithDataAsOrtValue` 交给 ORT（用户持有缓冲区语义，可用于
   `SessionOptions.addInitializer`）；空张量与字符串张量由 ORT 默认分配器分配。
   张量的数据生命周期由 `Tensor` 本身管理，不依赖调用方数组在张量存续期间的稳定性。
3. **资源管理**：所有句柄（`Tensor`、`Session`、`SessionOptions`、`RunOptions`、
   `IOBinding`、`MemoryInfo`、`ModelMetadata`）实现 `Resource` 接口
   （`close()` / `isClosed()`），既支持显式 `close()`（重复调用幂等），也可用
   `try (t = createTensor(...)) { ... }` 自动释放；未关闭的会话会阻止 `shutdown()`。
   推理输出张量会持有模型字节、初始化值与输入张量的引用，避免输出引用已释放的存储。
4. **并发**：`Session.run` 支持多线程并发调用；`Session.close()` 等待在途调用完成后
   释放原生句柄。`RunOptions` 使用读写锁，可在另一线程对同一选项调用 `setTerminate()`
   中止在途推理。环境初始化期间的运行时状态由读写锁保护，并发的张量创建/会话创建互不阻塞。
5. **推理取消**：调用 `RunOptions.setTerminate()` 请求终止（`unsetTerminate()` 清除）；
   也可在另一线程并发调用。
6. **命名与类型**：类型/接口采用大驼峰，函数与变量小驼峰，全局常量与不可变全局变量
   采用 UPPER_SNAKE_CASE；数据类型以 `type` 别名 + 常量实现（例如
   `type TensorElementDataType = Int32`），取值与 C 枚举一致。
7. **对象封装**：进程级环境状态封装在 `Runtime` 单例（`RUNTIME`）中，日志回调注册表封装在
   `LogRegistry` 单例（`LOG_REGISTRY`）中；各句柄类型（`Tensor`、`Session`、`SessionOptions`、
   `RunOptions`、`IOBinding`、`MemoryInfo`、`ModelMetadata`）拥有完整的行为方法与静态工厂，
   顶层 `newXxx` / `createXxx` / `tensorData` 等仅为薄外观函数。无状态 FFI 辅助与类型工具
   保持为包内私有模块函数。

## 项目结构

```
src/
  ffi.cj                       运行时 dlopen + OrtApi 函数指针表（122 个槽位，API 17~32）
  types.cj                     数据类型/优化级别/执行模式/日志级别等类型别名与常量
  tensor_element.cj            TensorElement 接口及内置数值类型的扩展实现
  ort_exception.cj             ErrorCode 常量、OrtException、checkStatus、wrapErr
  util.cj                      输出参数/字符串辅助函数
  env.cj                       Runtime 单例（环境生命周期与状态封装）、initialize/shutdown 等公开外观
  tensor.cj                    Tensor、createTensor、tensorData、bytes、序列/映射
  string_tensor.cj             createStringTensor / stringData
  session.cj                   Session、newSession、newSessionFromBytes、run
  session_options.cj           SessionOptions
  run_options.cj               RunOptions
  iobinding.cj                 MemoryInfo、IOBinding
  model_metadata.cj            ModelMetadata
  logging.cj                   LogRegistry 与日志回调 trampoline
  global_thread_pool_config.cj GlobalThreadPoolConfig 与全局线程池创建
  *_test.cj                    单元测试（73 个用例）
testdata/           测试用的最小 ONNX 模型（add_f32 / matmul_dynamic / kvconcat）
```

可运行演示程序为同级模块 `../demo`（包名 `onnxruntime_demo`，路径依赖本库，不发布）。

`ffi.cj` 的槽位编号与 `onnxruntime_c_api.h` 中 `struct OrtApi` 字段声明顺序（从 1 开始）
逐项核对过（122 个绑定，0 个不一致）；API 版本 >= 27 的两个槽位
（`GetMemPatternEnabled` / `GetSessionExecutionMode`）仅在协商版本足够时绑定。

## 测试

- `cjpm test`（在 workspace 根目录或本模块目录均可）需要 `ORT_LIB_PATH` 指向
  ONNX Runtime 动态库或其目录（未设置时测试会在 `initialize()` 失败）。
- 覆盖：初始化与版本协商、可用提供程序、全部数值类型张量往返、空/标量张量、
  字符串张量、序列/映射、`newTensorFromBytes`、会话元数据与推理（静态/动态形状/
  零长度维度/子集输出）、并发 `run`、会话选项、推理选项、I/O 绑定、内存信息、
  模型元数据、日志回调、错误路径（形状不匹配、关闭后使用、坏模型、缺失文件等）。
- 演示模块 `demo` 另行验证了进程级生命周期（`shutdown` 后再次 `initialize` 报
  `already shut down`）以及 `initializeWithGlobalThreadPools` + `disablePerSessionThreads`
  的全局共享线程池路径。
- 内存安全：全量测试与压力程序在 `MallocScribble=1 MallocGuardEdges=1 MallocErrorAbort=1`
  下运行通过（释放后填充/边界保护页可捕获释放后使用与越界）；macOS `leaks --atExit`
  检查压力程序后仅剩 Cangjie 运行时自身 3 处进程级分配，无绑定层泄漏。
  另覆盖重复关闭、关闭后误用（张量/选项/绑定/元数据/内存信息）、序列/映射含已关闭
  元素、形状溢出、不支持的 dtype 等边界用例。

## 代码规范

- 全部源码通过 `cjfmt` 格式化（`cjfmt -f` 后无差异）。
- 通过官方 `cjlint` 静态检查：**零告警**（要求级与建议级规则全部满足；对少量与
  FFI/运行时固有形态相关的点，如跨 `try/finally` 持有的句柄或进程级常量，使用
  `cjlint-ignore` 在同一行注明原因豁免）。
- 所有句柄类实现 `Resource` 接口，支持 `try (sess = newSession(...)) { ... }` 自动释放。
- 命名遵循仓颉规范：类型/接口大驼峰、函数/变量小驼峰、全局常量与不可变全局变量
  UPPER_SNAKE_CASE；源文件名与唯一对外可见顶层类型一致（全小写加下划线）。

## 许可

MIT（见 LICENSE）
