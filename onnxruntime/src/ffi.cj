package onnxruntime

import std.convert.Parsable

// ── 加载器与 libc 声明 ──────────────────────────────────────────
// 运行时 dlopen ONNX Runtime 共享库，
// 通过 OrtGetApiBase().GetApi(version) 取得只追加的 OrtApi 函数指针表，
// 再按槽位序号（与 onnxruntime_c_api.h 中声明顺序一致，从 1 开始）解析出各函数。

foreign func dlopen(path: CPointer<UInt8>, mode: Int32): CPointer<Unit>

foreign func dlsym(handle: CPointer<Unit>, sym: CPointer<UInt8>): CPointer<Unit>

foreign func dlclose(handle: CPointer<Unit>): Int32

foreign func dlerror(): CPointer<UInt8>

// ONNX Runtime 支持的 C API 版本范围。
const ORT_API_VERSION_MAX: Int64 = 32 // cjlint-ignore !G.VAR.02 FFI 常量，跨模块共享
const ORT_API_VERSION_MIN: Int64 = 17 // cjlint-ignore !G.VAR.02 FFI 常量，跨模块共享

// OrtAllocatorType / OrtMemType 枚举值。
const ORT_DEVICE_ALLOCATOR: Int32 = 0
const ORT_ARENA_ALLOCATOR: Int32 = 1
const ORT_MEM_TYPE_DEFAULT: Int32 = 0
const ORT_MEMORY_DEVICE_CPU: Int32 = 0 // cjlint-ignore !G.VAR.02 FFI 常量，跨模块共享
const ORT_LOGGING_LEVEL_WARNING: Int32 = 2 // cjlint-ignore !G.VAR.02 FFI 常量，跨模块共享

// ONNXType 的枚举值与 C API 一致。
const ONNX_TYPE_UNKNOWN: Int32 = 0
const ONNX_TYPE_TENSOR: Int32 = 1 // cjlint-ignore !G.VAR.02 FFI 常量，跨模块共享
const ONNX_TYPE_SEQUENCE: Int32 = 2 // cjlint-ignore !G.VAR.02 FFI 常量，跨模块共享
const ONNX_TYPE_MAP: Int32 = 3 // cjlint-ignore !G.VAR.02 FFI 常量，跨模块共享
const ONNX_TYPE_OPAQUE: Int32 = 4
const ONNX_TYPE_SPARSE_TENSOR: Int32 = 5
const ONNX_TYPE_OPTIONAL: Int32 = 6

// ── OrtApi 函数指针表 ──────────────────────────────────────────

// OrtApi 承载从 OrtApi 函数指针表解析出的全部函数，字段名对应 C 头文件中的函数名。
class OrtApi {
    var getErrorCode = CFunc<(CPointer<Unit>) -> Int32>(CPointer<Unit>())
    var getErrorMessage = CFunc<(CPointer<Unit>) -> CPointer<UInt8>>(CPointer<Unit>())
    var createEnv = CFunc<(Int32, CPointer<UInt8>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var enableTelemetryEvents = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var disableTelemetryEvents = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var createSession = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var createSessionFromArray = CFunc<(CPointer<Unit>, CPointer<Unit>, UIntNative, CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var run = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>, CPointer<CPointer<Unit>>, UIntNative,
            CPointer<CPointer<UInt8>>, UIntNative, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var createSessionOptions = CFunc<(CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var setOptimizedModelFilePath = CFunc<(CPointer<Unit>, CPointer<UInt8>) -> CPointer<Unit>>(CPointer<Unit>())
    var cloneSessionOptions = CFunc<(CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var setSessionExecutionMode = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(CPointer<Unit>())
    var enableProfiling = CFunc<(CPointer<Unit>, CPointer<UInt8>) -> CPointer<Unit>>(CPointer<Unit>())
    var disableProfiling = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var enableMemPattern = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var disableMemPattern = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var enableCpuMemArena = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var disableCpuMemArena = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var setSessionLogId = CFunc<(CPointer<Unit>, CPointer<UInt8>) -> CPointer<Unit>>(CPointer<Unit>())
    var setSessionLogVerbosityLevel = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(CPointer<Unit>())
    var setSessionLogSeverityLevel = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(CPointer<Unit>())
    var setSessionGraphOptimizationLevel = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(CPointer<Unit>())
    var setIntraOpNumThreads = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(CPointer<Unit>())
    var setInterOpNumThreads = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(CPointer<Unit>())
    var sessionGetInputCount = CFunc<(CPointer<Unit>, CPointer<UIntNative>) -> CPointer<Unit>>(CPointer<Unit>())
    var sessionGetOutputCount = CFunc<(CPointer<Unit>, CPointer<UIntNative>) -> CPointer<Unit>>(CPointer<Unit>())
    var sessionGetInputTypeInfo = CFunc<(CPointer<Unit>, UIntNative, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var sessionGetOutputTypeInfo = CFunc<(CPointer<Unit>, UIntNative, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var sessionGetInputName = CFunc<(CPointer<Unit>, UIntNative, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var sessionGetOutputName = CFunc<(CPointer<Unit>, UIntNative, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var createRunOptions = CFunc<(CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var runOptionsSetRunLogVerbosityLevel = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(CPointer<Unit>())
    var runOptionsSetRunLogSeverityLevel = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(CPointer<Unit>())
    var runOptionsSetRunTag = CFunc<(CPointer<Unit>, CPointer<UInt8>) -> CPointer<Unit>>(CPointer<Unit>())
    var runOptionsSetTerminate = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var runOptionsUnsetTerminate = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var createTensorAsOrtValue = CFunc<(CPointer<Unit>, CPointer<Int64>, UIntNative, Int32, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var createTensorWithDataAsOrtValue = CFunc<(CPointer<Unit>, CPointer<Unit>, UIntNative, CPointer<Int64>, UIntNative,
            Int32, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var isTensor = CFunc<(CPointer<Unit>, CPointer<Int32>) -> CPointer<Unit>>(CPointer<Unit>())
    var getTensorMutableData = CFunc<(CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var fillStringTensor = CFunc<(CPointer<Unit>, CPointer<CPointer<UInt8>>, UIntNative) -> CPointer<Unit>>(
        CPointer<Unit>())
    var getStringTensorDataLength = CFunc<(CPointer<Unit>, CPointer<UIntNative>) -> CPointer<Unit>>(CPointer<Unit>())
    var getStringTensorContent = CFunc<(CPointer<Unit>, CPointer<Unit>, UIntNative, CPointer<UIntNative>, UIntNative) -> CPointer<Unit>>(
        CPointer<Unit>())
    var castTypeInfoToTensorInfo = CFunc<(CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var getOnnxTypeFromTypeInfo = CFunc<(CPointer<Unit>, CPointer<Int32>) -> CPointer<Unit>>(CPointer<Unit>())
    var getTensorElementType = CFunc<(CPointer<Unit>, CPointer<Int32>) -> CPointer<Unit>>(CPointer<Unit>())
    var getDimensionsCount = CFunc<(CPointer<Unit>, CPointer<UIntNative>) -> CPointer<Unit>>(CPointer<Unit>())
    var getDimensions = CFunc<(CPointer<Unit>, CPointer<Int64>, UIntNative) -> CPointer<Unit>>(CPointer<Unit>())
    var getTensorShapeElementCount = CFunc<(CPointer<Unit>, CPointer<UIntNative>) -> CPointer<Unit>>(CPointer<Unit>())
    var getTensorTypeAndShape = CFunc<(CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var getValueType = CFunc<(CPointer<Unit>, CPointer<Int32>) -> CPointer<Unit>>(CPointer<Unit>())
    var createMemoryInfo = CFunc<(CPointer<UInt8>, Int32, Int32, Int32, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var createCpuMemoryInfo = CFunc<(Int32, Int32, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var allocatorFree = CFunc<(CPointer<Unit>, CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var getAllocatorWithDefaultOptions = CFunc<(CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var addFreeDimensionOverride = CFunc<(CPointer<Unit>, CPointer<UInt8>, Int64) -> CPointer<Unit>>(CPointer<Unit>())
    var getValue = CFunc<(CPointer<Unit>, Int32, CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var getValueCount = CFunc<(CPointer<Unit>, CPointer<UIntNative>) -> CPointer<Unit>>(CPointer<Unit>())
    var createValue = CFunc<(CPointer<CPointer<Unit>>, UIntNative, Int32, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var releaseEnv = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var releaseStatus = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var releaseMemoryInfo = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var releaseSession = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var releaseValue = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var releaseRunOptions = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var releaseTypeInfo = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var releaseTensorTypeAndShapeInfo = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var releaseSessionOptions = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var sessionEndProfiling = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var sessionGetModelMetadata = CFunc<(CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var modelMetadataGetProducerName = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var modelMetadataGetGraphName = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var modelMetadataGetDomain = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var modelMetadataGetDescription = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var modelMetadataLookupCustomMetadataMap = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<UInt8>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var modelMetadataGetVersion = CFunc<(CPointer<Unit>, CPointer<Int64>) -> CPointer<Unit>>(CPointer<Unit>())
    var releaseModelMetadata = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var createEnvWithGlobalThreadPools = CFunc<(Int32, CPointer<UInt8>, CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var disablePerSessionThreads = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var createThreadingOptions = CFunc<(CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var releaseThreadingOptions = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var modelMetadataGetCustomMetadataMapKeys = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<CPointer<UInt8>>>,
            CPointer<Int64>) -> CPointer<Unit>>(CPointer<Unit>())
    var addFreeDimensionOverrideByName = CFunc<(CPointer<Unit>, CPointer<UInt8>, Int64) -> CPointer<Unit>>(
        CPointer<Unit>())
    var getAvailableProviders = CFunc<(CPointer<CPointer<CPointer<UInt8>>>, CPointer<Int32>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var releaseAvailableProviders = CFunc<(CPointer<CPointer<UInt8>>, Int32) -> CPointer<Unit>>(CPointer<Unit>())
    var getStringTensorElementLength = CFunc<(CPointer<Unit>, UIntNative, CPointer<UIntNative>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var getStringTensorElement = CFunc<(CPointer<Unit>, UIntNative, UIntNative, CPointer<Unit>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var addSessionConfigEntry = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<UInt8>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var runWithBinding = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var createIoBinding = CFunc<(CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var releaseIoBinding = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var bindInput = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var bindOutput = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var bindOutputToDevice = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<Unit>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var getBoundOutputNames = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>, CPointer<CPointer<UIntNative>>,
            CPointer<UIntNative>) -> CPointer<Unit>>(CPointer<Unit>())
    var getBoundOutputValues = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<CPointer<Unit>>>, CPointer<UIntNative>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var clearBoundInputs = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var clearBoundOutputs = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var setGlobalIntraOpNumThreads = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(CPointer<Unit>())
    var setGlobalInterOpNumThreads = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(CPointer<Unit>())
    var setGlobalSpinControl = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(CPointer<Unit>())
    var addInitializer = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var modelMetadataGetGraphDescription = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var addRunConfigEntry = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<UInt8>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var sessionOptionsAppendExecutionProvider_TensorRT_V2 = CFunc<(CPointer<Unit>, CPointer<Unit>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var createTensorRTProviderOptions = CFunc<(CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var updateTensorRTProviderOptions = CFunc<(CPointer<Unit>, CPointer<CPointer<UInt8>>, CPointer<CPointer<UInt8>>,
            UIntNative) -> CPointer<Unit>>(CPointer<Unit>())
    var releaseTensorRTProviderOptions = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var getTensorMemoryInfo = CFunc<(CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var sessionOptionsAppendExecutionProvider_CUDA_V2 = CFunc<(CPointer<Unit>, CPointer<Unit>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var createCUDAProviderOptions = CFunc<(CPointer<CPointer<Unit>>) -> CPointer<Unit>>(CPointer<Unit>())
    var updateCUDAProviderOptions = CFunc<(CPointer<Unit>, CPointer<CPointer<UInt8>>, CPointer<CPointer<UInt8>>,
            UIntNative) -> CPointer<Unit>>(CPointer<Unit>())
    var releaseCUDAProviderOptions = CFunc<(CPointer<Unit>) -> Unit>(CPointer<Unit>())
    var sessionOptionsAppendExecutionProvider = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<CPointer<UInt8>>,
            CPointer<CPointer<UInt8>>, UIntNative) -> CPointer<Unit>>(CPointer<Unit>())
    var memoryInfoGetDeviceType = CFunc<(CPointer<Unit>, CPointer<Int32>) -> Unit>(CPointer<Unit>())
    var setGlobalIntraOpThreadAffinity = CFunc<(CPointer<Unit>, CPointer<UInt8>) -> CPointer<Unit>>(CPointer<Unit>())
    var registerCustomOpsLibraryV2 = CFunc<(CPointer<Unit>, CPointer<UInt8>) -> CPointer<Unit>>(CPointer<Unit>())
    var hasSessionConfigEntry = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<Int32>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var getSessionConfigEntry = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<UInt8>, CPointer<UIntNative>) -> CPointer<Unit>>(
        CPointer<Unit>())
    var setUserLoggingFunction = CFunc<(CPointer<Unit>, CFunc<(CPointer<Unit>, Int32, CPointer<UInt8>, CPointer<UInt8>,
                CPointer<UInt8>, CPointer<UInt8>) -> Unit>, CPointer<Unit>) -> CPointer<Unit>>(CPointer<Unit>())
    var getMemPatternEnabled = CFunc<(CPointer<Unit>, CPointer<Int32>) -> CPointer<Unit>>(CPointer<Unit>())
    var getSessionExecutionMode = CFunc<(CPointer<Unit>, CPointer<Int32>) -> CPointer<Unit>>(CPointer<Unit>())
}

// 读取槽位并检查非空。idx 为 C 头文件里 OrtApi 字段的声明序号（从 1 开始）。
// 失败时抛出 OrtException。
func apiSlot(table: CPointer<CPointer<Unit>>, idx: Int64, name: String): CPointer<Unit> {
    unsafe {
        let addr = table.read(idx - 1)
        if (addr.isNull()) {
            throw OrtException(ERROR_CODE_FAIL, "ort: init api: OrtApi " + idx.toString() + ": " + name + " is NULL")
        }
        return addr
    }
}

func bindOrtApi(table: CPointer<CPointer<Unit>>, version: Int64): OrtApi {
    let result = OrtApi()
    bindApiGroup1(result, table)
    bindApiGroup2(result, table)
    bindApiGroup3(result, table)
    bindApiGroup4(result, table)
    bindApiGroup5(result, table)
    bindApiGroup6(result, table)
    if (version >= 27) {
        result.getMemPatternEnabled = CFunc<(CPointer<Unit>, CPointer<Int32>) -> CPointer<Unit>>(
            apiSlot(table, 420, "GetMemPatternEnabled"))
        result.getSessionExecutionMode = CFunc<(CPointer<Unit>, CPointer<Int32>) -> CPointer<Unit>>(
            apiSlot(table, 421, "GetSessionExecutionMode"))
    }
    return result
}

// bindApiGroup1 绑定错误处理、环境及会话选项相关槽位。
// 失败时抛出 OrtException。
func bindApiGroup1(result: OrtApi, table: CPointer<CPointer<Unit>>): Unit {
    result.getErrorCode = CFunc<(CPointer<Unit>) -> Int32>(apiSlot(table, 2, "GetErrorCode"))
    result.getErrorMessage = CFunc<(CPointer<Unit>) -> CPointer<UInt8>>(apiSlot(table, 3, "GetErrorMessage"))
    result.createEnv = CFunc<(Int32, CPointer<UInt8>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 4, "CreateEnv"))
    result.enableTelemetryEvents = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(apiSlot(table, 6, "EnableTelemetryEvents"))
    result.disableTelemetryEvents = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(apiSlot(table, 7, "DisableTelemetryEvents"))
    result.createSession = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 8, "CreateSession"))
    result.createSessionFromArray = CFunc<(CPointer<Unit>, CPointer<Unit>, UIntNative, CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 9, "CreateSessionFromArray"))
    result.run = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>, CPointer<CPointer<Unit>>, UIntNative,
            CPointer<CPointer<UInt8>>, UIntNative, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(apiSlot(table, 10, "Run"))
    result.createSessionOptions = CFunc<(CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 11, "CreateSessionOptions"))
    result.setOptimizedModelFilePath = CFunc<(CPointer<Unit>, CPointer<UInt8>) -> CPointer<Unit>>(
        apiSlot(table, 12, "SetOptimizedModelFilePath"))
    result.cloneSessionOptions = CFunc<(CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 13, "CloneSessionOptions"))
    result.setSessionExecutionMode = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(
        apiSlot(table, 14, "SetSessionExecutionMode"))
    result.enableProfiling = CFunc<(CPointer<Unit>, CPointer<UInt8>) -> CPointer<Unit>>(
        apiSlot(table, 15, "EnableProfiling"))
    result.disableProfiling = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(apiSlot(table, 16, "DisableProfiling"))
    result.enableMemPattern = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(apiSlot(table, 17, "EnableMemPattern"))
    result.disableMemPattern = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(apiSlot(table, 18, "DisableMemPattern"))
    result.enableCpuMemArena = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(apiSlot(table, 19, "EnableCpuMemArena"))
    result.disableCpuMemArena = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(apiSlot(table, 20, "DisableCpuMemArena"))
    result.setSessionLogId = CFunc<(CPointer<Unit>, CPointer<UInt8>) -> CPointer<Unit>>(
        apiSlot(table, 21, "SetSessionLogId"))
    result.setSessionLogVerbosityLevel = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(
        apiSlot(table, 22, "SetSessionLogVerbosityLevel"))
    result.setSessionLogSeverityLevel = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(
        apiSlot(table, 23, "SetSessionLogSeverityLevel"))
    result.setSessionGraphOptimizationLevel = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(
        apiSlot(table, 24, "SetSessionGraphOptimizationLevel"))
    result.setIntraOpNumThreads = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(
        apiSlot(table, 25, "SetIntraOpNumThreads"))
    result.setInterOpNumThreads = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(
        apiSlot(table, 26, "SetInterOpNumThreads"))
}

// bindApiGroup2 绑定会话输入输出、推理选项与张量相关槽位。
// 失败时抛出 OrtException。
func bindApiGroup2(result: OrtApi, table: CPointer<CPointer<Unit>>): Unit {
    result.sessionGetInputCount = CFunc<(CPointer<Unit>, CPointer<UIntNative>) -> CPointer<Unit>>(
        apiSlot(table, 31, "SessionGetInputCount"))
    result.sessionGetOutputCount = CFunc<(CPointer<Unit>, CPointer<UIntNative>) -> CPointer<Unit>>(
        apiSlot(table, 32, "SessionGetOutputCount"))
    result.sessionGetInputTypeInfo = CFunc<(CPointer<Unit>, UIntNative, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 34, "SessionGetInputTypeInfo"))
    result.sessionGetOutputTypeInfo = CFunc<(CPointer<Unit>, UIntNative, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 35, "SessionGetOutputTypeInfo"))
    result.sessionGetInputName = CFunc<(CPointer<Unit>, UIntNative, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        apiSlot(table, 37, "SessionGetInputName"))
    result.sessionGetOutputName = CFunc<(CPointer<Unit>, UIntNative, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        apiSlot(table, 38, "SessionGetOutputName"))
    result.createRunOptions = CFunc<(CPointer<CPointer<Unit>>) -> CPointer<Unit>>(apiSlot(table, 40, "CreateRunOptions"))
    result.runOptionsSetRunLogVerbosityLevel = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(
        apiSlot(table, 41, "RunOptionsSetRunLogVerbosityLevel"))
    result.runOptionsSetRunLogSeverityLevel = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(
        apiSlot(table, 42, "RunOptionsSetRunLogSeverityLevel"))
    result.runOptionsSetRunTag = CFunc<(CPointer<Unit>, CPointer<UInt8>) -> CPointer<Unit>>(
        apiSlot(table, 43, "RunOptionsSetRunTag"))
    result.runOptionsSetTerminate = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(
        apiSlot(table, 47, "RunOptionsSetTerminate"))
    result.runOptionsUnsetTerminate = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(
        apiSlot(table, 48, "RunOptionsUnsetTerminate"))
    result.createTensorAsOrtValue = CFunc<(CPointer<Unit>, CPointer<Int64>, UIntNative, Int32, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 49, "CreateTensorAsOrtValue"))
    result.createTensorWithDataAsOrtValue = CFunc<(CPointer<Unit>, CPointer<Unit>, UIntNative, CPointer<Int64>,
            UIntNative, Int32, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 50, "CreateTensorWithDataAsOrtValue"))
    result.isTensor = CFunc<(CPointer<Unit>, CPointer<Int32>) -> CPointer<Unit>>(apiSlot(table, 51, "IsTensor"))
    result.getTensorMutableData = CFunc<(CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 52, "GetTensorMutableData"))
    result.fillStringTensor = CFunc<(CPointer<Unit>, CPointer<CPointer<UInt8>>, UIntNative) -> CPointer<Unit>>(
        apiSlot(table, 53, "FillStringTensor"))
    result.getStringTensorDataLength = CFunc<(CPointer<Unit>, CPointer<UIntNative>) -> CPointer<Unit>>(
        apiSlot(table, 54, "GetStringTensorDataLength"))
    result.getStringTensorContent = CFunc<(CPointer<Unit>, CPointer<Unit>, UIntNative, CPointer<UIntNative>, UIntNative) -> CPointer<Unit>>(
        apiSlot(table, 55, "GetStringTensorContent"))
    result.castTypeInfoToTensorInfo = CFunc<(CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 56, "CastTypeInfoToTensorInfo"))
}

// bindApiGroup3 绑定类型信息、内存、值及会话生命周期相关槽位。
// 失败时抛出 OrtException。
func bindApiGroup3(result: OrtApi, table: CPointer<CPointer<Unit>>): Unit {
    result.getOnnxTypeFromTypeInfo = CFunc<(CPointer<Unit>, CPointer<Int32>) -> CPointer<Unit>>(
        apiSlot(table, 57, "GetOnnxTypeFromTypeInfo"))
    result.getTensorElementType = CFunc<(CPointer<Unit>, CPointer<Int32>) -> CPointer<Unit>>(
        apiSlot(table, 61, "GetTensorElementType"))
    result.getDimensionsCount = CFunc<(CPointer<Unit>, CPointer<UIntNative>) -> CPointer<Unit>>(
        apiSlot(table, 62, "GetDimensionsCount"))
    result.getDimensions = CFunc<(CPointer<Unit>, CPointer<Int64>, UIntNative) -> CPointer<Unit>>(
        apiSlot(table, 63, "GetDimensions"))
    result.getTensorShapeElementCount = CFunc<(CPointer<Unit>, CPointer<UIntNative>) -> CPointer<Unit>>(
        apiSlot(table, 65, "GetTensorShapeElementCount"))
    result.getTensorTypeAndShape = CFunc<(CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 66, "GetTensorTypeAndShape"))
    result.getValueType = CFunc<(CPointer<Unit>, CPointer<Int32>) -> CPointer<Unit>>(apiSlot(table, 68, "GetValueType"))
    result.createMemoryInfo = CFunc<(CPointer<UInt8>, Int32, Int32, Int32, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 69, "CreateMemoryInfo"))
    result.createCpuMemoryInfo = CFunc<(Int32, Int32, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 70, "CreateCpuMemoryInfo"))
    result.allocatorFree = CFunc<(CPointer<Unit>, CPointer<Unit>) -> CPointer<Unit>>(apiSlot(table, 77, "AllocatorFree"))
    result.getAllocatorWithDefaultOptions = CFunc<(CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 79, "GetAllocatorWithDefaultOptions"))
    result.addFreeDimensionOverride = CFunc<(CPointer<Unit>, CPointer<UInt8>, Int64) -> CPointer<Unit>>(
        apiSlot(table, 80, "AddFreeDimensionOverride"))
    result.getValue = CFunc<(CPointer<Unit>, Int32, CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 81, "GetValue"))
    result.getValueCount = CFunc<(CPointer<Unit>, CPointer<UIntNative>) -> CPointer<Unit>>(
        apiSlot(table, 82, "GetValueCount"))
    result.createValue = CFunc<(CPointer<CPointer<Unit>>, UIntNative, Int32, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 83, "CreateValue"))
    result.releaseEnv = CFunc<(CPointer<Unit>) -> Unit>(apiSlot(table, 93, "ReleaseEnv"))
    result.releaseStatus = CFunc<(CPointer<Unit>) -> Unit>(apiSlot(table, 94, "ReleaseStatus"))
    result.releaseMemoryInfo = CFunc<(CPointer<Unit>) -> Unit>(apiSlot(table, 95, "ReleaseMemoryInfo"))
    result.releaseSession = CFunc<(CPointer<Unit>) -> Unit>(apiSlot(table, 96, "ReleaseSession"))
    result.releaseValue = CFunc<(CPointer<Unit>) -> Unit>(apiSlot(table, 97, "ReleaseValue"))
    result.releaseRunOptions = CFunc<(CPointer<Unit>) -> Unit>(apiSlot(table, 98, "ReleaseRunOptions"))
    result.releaseTypeInfo = CFunc<(CPointer<Unit>) -> Unit>(apiSlot(table, 99, "ReleaseTypeInfo"))
    result.releaseTensorTypeAndShapeInfo = CFunc<(CPointer<Unit>) -> Unit>(
        apiSlot(table, 100, "ReleaseTensorTypeAndShapeInfo"))
    result.releaseSessionOptions = CFunc<(CPointer<Unit>) -> Unit>(apiSlot(table, 101, "ReleaseSessionOptions"))
    result.sessionEndProfiling = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        apiSlot(table, 111, "SessionEndProfiling"))
}

// bindApiGroup4 绑定模型元数据、线程与执行提供程序相关槽位。
// 失败时抛出 OrtException。
func bindApiGroup4(result: OrtApi, table: CPointer<CPointer<Unit>>): Unit {
    result.sessionGetModelMetadata = CFunc<(CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 112, "SessionGetModelMetadata"))
    result.modelMetadataGetProducerName = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        apiSlot(table, 113, "ModelMetadataGetProducerName"))
    result.modelMetadataGetGraphName = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        apiSlot(table, 114, "ModelMetadataGetGraphName"))
    result.modelMetadataGetDomain = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        apiSlot(table, 115, "ModelMetadataGetDomain"))
    result.modelMetadataGetDescription = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        apiSlot(table, 116, "ModelMetadataGetDescription"))
    result.modelMetadataLookupCustomMetadataMap = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<UInt8>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        apiSlot(table, 117, "ModelMetadataLookupCustomMetadataMap"))
    result.modelMetadataGetVersion = CFunc<(CPointer<Unit>, CPointer<Int64>) -> CPointer<Unit>>(
        apiSlot(table, 118, "ModelMetadataGetVersion"))
    result.releaseModelMetadata = CFunc<(CPointer<Unit>) -> Unit>(apiSlot(table, 119, "ReleaseModelMetadata"))
    result.createEnvWithGlobalThreadPools = CFunc<(Int32, CPointer<UInt8>, CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 120, "CreateEnvWithGlobalThreadPools"))
    result.disablePerSessionThreads = CFunc<(CPointer<Unit>) -> CPointer<Unit>>(
        apiSlot(table, 121, "DisablePerSessionThreads"))
    result.createThreadingOptions = CFunc<(CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 122, "CreateThreadingOptions"))
    result.releaseThreadingOptions = CFunc<(CPointer<Unit>) -> Unit>(apiSlot(table, 123, "ReleaseThreadingOptions"))
    result.modelMetadataGetCustomMetadataMapKeys = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<CPointer<UInt8>>>,
            CPointer<Int64>) -> CPointer<Unit>>(apiSlot(table, 124, "ModelMetadataGetCustomMetadataMapKeys"))
    result.addFreeDimensionOverrideByName = CFunc<(CPointer<Unit>, CPointer<UInt8>, Int64) -> CPointer<Unit>>(
        apiSlot(table, 125, "AddFreeDimensionOverrideByName"))
    result.getAvailableProviders = CFunc<(CPointer<CPointer<CPointer<UInt8>>>, CPointer<Int32>) -> CPointer<Unit>>(
        apiSlot(table, 126, "GetAvailableProviders"))
    result.releaseAvailableProviders = CFunc<(CPointer<CPointer<UInt8>>, Int32) -> CPointer<Unit>>(
        apiSlot(table, 127, "ReleaseAvailableProviders"))
    result.getStringTensorElementLength = CFunc<(CPointer<Unit>, UIntNative, CPointer<UIntNative>) -> CPointer<Unit>>(
        apiSlot(table, 128, "GetStringTensorElementLength"))
    result.getStringTensorElement = CFunc<(CPointer<Unit>, UIntNative, UIntNative, CPointer<Unit>) -> CPointer<Unit>>(
        apiSlot(table, 129, "GetStringTensorElement"))
    result.addSessionConfigEntry = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<UInt8>) -> CPointer<Unit>>(
        apiSlot(table, 131, "AddSessionConfigEntry"))
    result.runWithBinding = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<Unit>) -> CPointer<Unit>>(
        apiSlot(table, 134, "RunWithBinding"))
    result.createIoBinding = CFunc<(CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 135, "CreateIoBinding"))
}

// bindApiGroup5 绑定I/O 绑定、全局线程、初始化值与执行提供程序相关槽位。
// 失败时抛出 OrtException。
func bindApiGroup5(result: OrtApi, table: CPointer<CPointer<Unit>>): Unit {
    result.releaseIoBinding = CFunc<(CPointer<Unit>) -> Unit>(apiSlot(table, 136, "ReleaseIoBinding"))
    result.bindInput = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<Unit>) -> CPointer<Unit>>(
        apiSlot(table, 137, "BindInput"))
    result.bindOutput = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<Unit>) -> CPointer<Unit>>(
        apiSlot(table, 138, "BindOutput"))
    result.bindOutputToDevice = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<Unit>) -> CPointer<Unit>>(
        apiSlot(table, 139, "BindOutputToDevice"))
    result.getBoundOutputNames = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>, CPointer<CPointer<UIntNative>>,
            CPointer<UIntNative>) -> CPointer<Unit>>(apiSlot(table, 140, "GetBoundOutputNames"))
    result.getBoundOutputValues = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<CPointer<Unit>>>, CPointer<UIntNative>) -> CPointer<Unit>>(
        apiSlot(table, 141, "GetBoundOutputValues"))
    result.clearBoundInputs = CFunc<(CPointer<Unit>) -> Unit>(apiSlot(table, 142, "ClearBoundInputs"))
    result.clearBoundOutputs = CFunc<(CPointer<Unit>) -> Unit>(apiSlot(table, 143, "ClearBoundOutputs"))
    result.setGlobalIntraOpNumThreads = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(
        apiSlot(table, 148, "SetGlobalIntraOpNumThreads"))
    result.setGlobalInterOpNumThreads = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(
        apiSlot(table, 149, "SetGlobalInterOpNumThreads"))
    result.setGlobalSpinControl = CFunc<(CPointer<Unit>, Int32) -> CPointer<Unit>>(
        apiSlot(table, 150, "SetGlobalSpinControl"))
    result.addInitializer = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<Unit>) -> CPointer<Unit>>(
        apiSlot(table, 151, "AddInitializer"))
    result.modelMetadataGetGraphDescription = CFunc<(CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>>(
        apiSlot(table, 159, "ModelMetadataGetGraphDescription"))
    result.addRunConfigEntry = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<UInt8>) -> CPointer<Unit>>(
        apiSlot(table, 166, "AddRunConfigEntry"))
    result.sessionOptionsAppendExecutionProvider_TensorRT_V2 = CFunc<(CPointer<Unit>, CPointer<Unit>) -> CPointer<Unit>>(
        apiSlot(table, 171, "SessionOptionsAppendExecutionProvider_TensorRT_V2"))
    result.createTensorRTProviderOptions = CFunc<(CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 172, "CreateTensorRTProviderOptions"))
    result.updateTensorRTProviderOptions = CFunc<(CPointer<Unit>, CPointer<CPointer<UInt8>>, CPointer<CPointer<UInt8>>,
            UIntNative) -> CPointer<Unit>>(apiSlot(table, 173, "UpdateTensorRTProviderOptions"))
    result.releaseTensorRTProviderOptions = CFunc<(CPointer<Unit>) -> Unit>(
        apiSlot(table, 175, "ReleaseTensorRTProviderOptions"))
    result.getTensorMemoryInfo = CFunc<(CPointer<Unit>, CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 195, "GetTensorMemoryInfo"))
    result.sessionOptionsAppendExecutionProvider_CUDA_V2 = CFunc<(CPointer<Unit>, CPointer<Unit>) -> CPointer<Unit>>(
        apiSlot(table, 205, "SessionOptionsAppendExecutionProvider_CUDA_V2"))
    result.createCUDAProviderOptions = CFunc<(CPointer<CPointer<Unit>>) -> CPointer<Unit>>(
        apiSlot(table, 206, "CreateCUDAProviderOptions"))
}

// bindApiGroup6 绑定执行提供程序选项、配置与日志回调相关槽位。
// 失败时抛出 OrtException。
func bindApiGroup6(result: OrtApi, table: CPointer<CPointer<Unit>>): Unit {
    result.updateCUDAProviderOptions = CFunc<(CPointer<Unit>, CPointer<CPointer<UInt8>>, CPointer<CPointer<UInt8>>,
            UIntNative) -> CPointer<Unit>>(apiSlot(table, 207, "UpdateCUDAProviderOptions"))
    result.releaseCUDAProviderOptions = CFunc<(CPointer<Unit>) -> Unit>(apiSlot(table, 209, "ReleaseCUDAProviderOptions"))
    result.sessionOptionsAppendExecutionProvider = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<CPointer<UInt8>>,
            CPointer<CPointer<UInt8>>, UIntNative) -> CPointer<Unit>>(
        apiSlot(table, 217, "SessionOptionsAppendExecutionProvider"))
    result.memoryInfoGetDeviceType = CFunc<(CPointer<Unit>, CPointer<Int32>) -> Unit>(
        apiSlot(table, 226, "MemoryInfoGetDeviceType"))
    result.setGlobalIntraOpThreadAffinity = CFunc<(CPointer<Unit>, CPointer<UInt8>) -> CPointer<Unit>>(
        apiSlot(table, 228, "SetGlobalIntraOpThreadAffinity"))
    result.registerCustomOpsLibraryV2 = CFunc<(CPointer<Unit>, CPointer<UInt8>) -> CPointer<Unit>>(
        apiSlot(table, 229, "RegisterCustomOpsLibrary_V2"))
    result.hasSessionConfigEntry = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<Int32>) -> CPointer<Unit>>(
        apiSlot(table, 238, "HasSessionConfigEntry"))
    result.getSessionConfigEntry = CFunc<(CPointer<Unit>, CPointer<UInt8>, CPointer<UInt8>, CPointer<UIntNative>) -> CPointer<Unit>>(
        apiSlot(table, 239, "GetSessionConfigEntry"))
    result.setUserLoggingFunction = CFunc<(CPointer<Unit>, CFunc<(CPointer<Unit>, Int32, CPointer<UInt8>, CPointer<UInt8>,
                CPointer<UInt8>, CPointer<UInt8>) -> Unit>, CPointer<Unit>) -> CPointer<Unit>>(
        apiSlot(table, 267, "SetUserLoggingFunction"))
}

// resolveApi 从 OrtGetApiBase 地址协商并解析 API 表。
// 返回解析结果、协商出的 API 版本与库版本字符串。
// 失败时抛出 OrtException。
func resolveApi(getApiBaseAddr: CPointer<Unit>): (OrtApi, Int64, String) {
    unsafe {
        let getApiBase = CFunc<() -> CPointer<CPointer<Unit>>>(getApiBaseAddr)
        let base = getApiBase()
        if (base.isNull()) {
            throw OrtException(ERROR_CODE_FAIL, "ort: init api: OrtGetApiBase returned NULL")
        }
        // OrtApiBase 按顺序包含 GetApi 和 GetVersionString 两个函数指针。
        let getApiPtr = base.read(0)
        let getVersionStringPtr = base.read(1)
        if (getApiPtr.isNull() || getVersionStringPtr.isNull()) {
            throw OrtException(ERROR_CODE_FAIL, "ort: init api: OrtApiBase contains a null function pointer")
        }
        let getVersionString = CFunc<() -> CPointer<UInt8>>(getVersionStringPtr)
        let libVersion = cStringToSj(getVersionString())

        var maxVersion: Int64 = ORT_API_VERSION_MAX
        // 官方 1.x 发行包的次版本号对应 C API 版本。以此为协商上限，避免向旧运行时请求更高版本。
        let parts = libVersion.split(".")
        if (parts.size >= 2 && parts[0] == "1") {
            if (let Some(minor) <- Int64.tryParse(parts[1])) {
                if (maxVersion > minor) {
                    maxVersion = minor
                }
            }
        }
        var version = maxVersion
        while (version >= ORT_API_VERSION_MIN) {
            let table = CFunc<(UInt32) -> CPointer<CPointer<Unit>>>(getApiPtr)(UInt32(version)) // cjlint-ignore !G.VAR.02 需先判空再绑定
            if (!table.isNull()) {
                let resolved = bindOrtApi(table, version)
                return (resolved, version, libVersion)
            }
            version--
        }
        throw OrtException(ERROR_CODE_FAIL,
            "ort: init api: GetApi failed for ORT " + libVersion + " (need API >= " + ORT_API_VERSION_MIN.toString() +
                ")")
    }
}

// loadLibrary 从指定路径加载共享库并解析 OrtGetApiBase。返回库句柄与符号地址。
// 失败时抛出 OrtException。
func loadLibrary(path: String): (CPointer<Unit>, CPointer<Unit>) {
    rejectNUL(path, "shared library path")
    unsafe {
        let cpath = LibC.mallocCString(path)
        let handle = dlopen(cpath.getChars(), 0x2 | 0x4)
        LibC.free(cpath)
        if (handle.isNull()) {
            let errPtr = dlerror()
            let msg = if (errPtr.isNull()) {
                ""
            } else {
                cStringToSj(errPtr)
            }
            throw OrtException(ERROR_CODE_FAIL, "ort: load library: dlopen " + path + ": " + msg)
        }
        let csym = LibC.mallocCString("OrtGetApiBase")
        let sym = dlsym(handle, csym.getChars())
        LibC.free(csym)
        if (sym.isNull()) {
            let errPtr = dlerror()
            let msg = if (errPtr.isNull()) {
                ""
            } else {
                cStringToSj(errPtr)
            }
            dlclose(handle)
            throw OrtException(ERROR_CODE_FAIL, "ort: load library: dlsym OrtGetApiBase: " + path + ": " + msg)
        }
        return (handle, sym)
    }
}

// closeLibrary 卸载 loadLibrary 加载的共享库。
func closeLibrary(handle: CPointer<Unit>): Unit {
    if (!handle.isNull()) {
        unsafe { dlclose(handle) }
    }
}

// cStringToSj 把 C 字符串（NUL 结尾）读成仓颉 String。
func cStringToSj(p: CPointer<UInt8>): String {
    if (p.isNull()) {
        return ""
    }
    unsafe {
        return CString(p).toString()
    }
}
