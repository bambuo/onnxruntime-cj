package onnxruntime

import std.sync.Mutex
import std.collection.{ArrayList, HashMap}

const USE_MODEL_BYTES_DIRECTLY = "session.use_ort_model_bytes_directly" // cjlint-ignore !G.VAR.02 会话配置键常量

// SessionOptions 保存创建 Session 时使用的配置。
public class SessionOptions <: Resource {
    let mu = Mutex()
    var handle: CPointer<Unit>
    var initializers: Array<Tensor> = []
    var useModelBytes: Bool = false

    init(handle: CPointer<Unit>) {
        this.handle = handle
    }

    // 失败时抛出 OrtException。
    func lockUsable(op: String): Unit {
        mu.lock()
        if (handle.isNull()) {
            mu.unlock()
            throw OrtException(ERROR_CODE_FAIL, "ort: " + op + ": session options are nil or closed")
        }
    }

    func unlock(): Unit {
        mu.unlock()
    }

    // setIntraOpNumThreads 设置单个算子内部使用的线程数，0 表示采用默认值。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public func setIntraOpNumThreads(n: Int64): Unit {
        if (n < 0) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: set intra op threads: thread count must be non-negative, got " + n.toString())
        }
        if (n > Int64(Int32.Max)) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: set intra op threads: " + n.toString() + " does not fit in C int")
        }
        lockUsable("set intra op threads")
        try {
            try {
                checkStatus(unsafe { RUNTIME.api.setIntraOpNumThreads(handle, Int32(n)) })
            } catch (e: Exception) {
                throw wrapErr("set intra op threads", e)
            }
        } finally {
            unlock()
        }
    }

    // setInterOpNumThreads 设置并行执行独立算子时的线程数，0 表示采用默认值。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public func setInterOpNumThreads(n: Int64): Unit {
        if (n < 0) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: set inter op threads: thread count must be non-negative, got " + n.toString())
        }
        if (n > Int64(Int32.Max)) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: set inter op threads: " + n.toString() + " does not fit in C int")
        }
        lockUsable("set inter op threads")
        try {
            try {
                checkStatus(unsafe { RUNTIME.api.setInterOpNumThreads(handle, Int32(n)) })
            } catch (e: Exception) {
                throw wrapErr("set inter op threads", e)
            }
        } finally {
            unlock()
        }
    }

    // setGraphOptimizationLevel 设置计算图优化级别。
    // 可能经 wrapErr 抛出 OrtException。
    public func setGraphOptimizationLevel(level: GraphOptimizationLevel): Unit {
        lockUsable("set graph optimization level")
        try {
            try {
                checkStatus(unsafe { RUNTIME.api.setSessionGraphOptimizationLevel(handle, level) })
            } catch (e: Exception) {
                throw wrapErr("set graph optimization level", e)
            }
        } finally {
            unlock()
        }
    }

    // addConfigEntry 设置指定的会话配置键值对。
    // 可能经 wrapErr 抛出 OrtException。
    public func addConfigEntry(key: String, value: String): Unit {
        rejectNUL(key, "session config key")
        rejectNUL(value, "session config value")
        lockUsable("add config entry")
        try {
            try {
                checkStatus(withCString(key, {
                    cKey => withCString(value, {
                        cVal => unsafe { RUNTIME.api.addSessionConfigEntry(handle, cKey, cVal) }
                    })
                }))
            } catch (e: Exception) {
                throw wrapErr("add config entry", e)
            }
            if (key == USE_MODEL_BYTES_DIRECTLY) {
                useModelBytes = value == "1"
            }
        } finally {
            unlock()
        }
    }

    // appendExecutionProvider 添加执行提供程序。CUDA 和 TensorRT 使用各自的 V2 API，
    // 其余提供程序使用通用的字符串键值对 API。
    public func appendExecutionProvider(name: String, options: HashMap<String, String>): Unit {
        rejectNUL(name, "execution provider name")
        validateStringMap(options, "execution provider option")
        lockUsable("append execution provider")
        try {
            if (name == "CUDA" || name == "CUDAExecutionProvider") {
                appendCUDA(options)
            } else if (name == "TensorRT" || name == "TensorrtExecutionProvider") {
                appendTensorRT(options)
            } else {
                appendGenericProvider(name, options)
            }
        } finally {
            unlock()
        }
    }

    // clone 创建会话选项的副本。
    // 可能经 wrapErr 抛出 OrtException。
    public func clone(): SessionOptions {
        lockUsable("clone session options")
        try {
            let out = try {
                callOutHandle({p => unsafe { RUNTIME.api.cloneSessionOptions(handle, p) }})
            } catch (e: Exception) {
                throw wrapErr("clone session options", e)
            }
            let copy = SessionOptions(out)
            copy.initializers = initializers.clone()
            copy.useModelBytes = useModelBytes
            return copy
        } finally {
            unlock()
        }
    }

    // disableMemPattern 关闭内存模式优化。
    // 可能经 wrapErr 抛出 OrtException。
    public func disableMemPattern(): Unit {
        lockUsable("disable mem pattern")
        try {
            try {
                checkStatus(unsafe { RUNTIME.api.disableMemPattern(handle) })
            } catch (e: Exception) {
                throw wrapErr("disable mem pattern", e)
            }
        } finally {
            unlock()
        }
    }

    // enableMemPattern 开启内存模式优化，默认已开启。
    // 可能经 wrapErr 抛出 OrtException。
    public func enableMemPattern(): Unit {
        lockUsable("enable mem pattern")
        try {
            try {
                checkStatus(unsafe { RUNTIME.api.enableMemPattern(handle) })
            } catch (e: Exception) {
                throw wrapErr("enable mem pattern", e)
            }
        } finally {
            unlock()
        }
    }

    // enableCpuMemArena 启用 CPU 内存池。
    // 可能经 wrapErr 抛出 OrtException。
    public func enableCpuMemArena(): Unit {
        lockUsable("enable cpu mem arena")
        try {
            try {
                checkStatus(unsafe { RUNTIME.api.enableCpuMemArena(handle) })
            } catch (e: Exception) {
                throw wrapErr("enable cpu mem arena", e)
            }
        } finally {
            unlock()
        }
    }

    // disableCpuMemArena 停用 CPU 内存池。
    // 可能经 wrapErr 抛出 OrtException。
    public func disableCpuMemArena(): Unit {
        lockUsable("disable cpu mem arena")
        try {
            try {
                checkStatus(unsafe { RUNTIME.api.disableCpuMemArena(handle) })
            } catch (e: Exception) {
                throw wrapErr("disable cpu mem arena", e)
            }
        } finally {
            unlock()
        }
    }

    // enableProfiling 开启性能分析，并设置分析文件的路径前缀。
    // 可能经 wrapErr 抛出 OrtException。
    public func enableProfiling(profileFilePrefix: String): Unit {
        rejectNUL(profileFilePrefix, "path")
        lockUsable("enable profiling")
        try {
            try {
                checkStatus(withCString(profileFilePrefix, {
                    cPrefix => unsafe { RUNTIME.api.enableProfiling(handle, cPrefix) }
                }))
            } catch (e: Exception) {
                throw wrapErr("enable profiling", e)
            }
        } finally {
            unlock()
        }
    }

    // disableProfiling 关闭性能分析。
    // 可能经 wrapErr 抛出 OrtException。
    public func disableProfiling(): Unit {
        lockUsable("disable profiling")
        try {
            try {
                checkStatus(unsafe { RUNTIME.api.disableProfiling(handle) })
            } catch (e: Exception) {
                throw wrapErr("disable profiling", e)
            }
        } finally {
            unlock()
        }
    }

    // addFreeDimensionOverride 按维度的语义标记固定动态维度的值。
    // 可能经 wrapErr 抛出 OrtException。
    public func addFreeDimensionOverride(dimDenotation: String, dimValue: Int64): Unit {
        rejectNUL(dimDenotation, "dimension denotation")
        lockUsable("add free dimension override")
        try {
            try {
                checkStatus(withCString(dimDenotation, {
                    cDim => unsafe { RUNTIME.api.addFreeDimensionOverride(handle, cDim, dimValue) }
                }))
            } catch (e: Exception) {
                throw wrapErr("add free dimension override", e)
            }
        } finally {
            unlock()
        }
    }

    // addFreeDimensionOverrideByName 按名称固定动态维度的值。
    // 可能经 wrapErr 抛出 OrtException。
    public func addFreeDimensionOverrideByName(dimName: String, dimValue: Int64): Unit {
        rejectNUL(dimName, "dimension name")
        lockUsable("add free dimension override by name")
        try {
            try {
                checkStatus(withCString(dimName, {
                    cDim => unsafe { RUNTIME.api.addFreeDimensionOverrideByName(handle, cDim, dimValue) }
                }))
            } catch (e: Exception) {
                throw wrapErr("add free dimension override by name", e)
            }
        } finally {
            unlock()
        }
    }

    // setExecutionMode 设置顺序或并行执行模式。
    // 可能经 wrapErr 抛出 OrtException。
    public func setExecutionMode(mode: ExecutionMode): Unit {
        lockUsable("set execution mode")
        try {
            try {
                checkStatus(unsafe { RUNTIME.api.setSessionExecutionMode(handle, mode) })
            } catch (e: Exception) {
                throw wrapErr("set execution mode", e)
            }
        } finally {
            unlock()
        }
    }

    // setSessionLogID 设置会话日志的标识，出现在该会话的日志输出中。
    // 可能经 wrapErr 抛出 OrtException。
    public func setSessionLogID(id: String): Unit {
        rejectNUL(id, "session log id")
        lockUsable("set session log id")
        try {
            try {
                checkStatus(withCString(id, {
                    cID => unsafe { RUNTIME.api.setSessionLogId(handle, cID) }
                }))
            } catch (e: Exception) {
                throw wrapErr("set session log id", e)
            }
        } finally {
            unlock()
        }
    }

    // setSessionLogSeverityLevel 设置会话日志的严重级别阈值，取 LogLevel 的值。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public func setSessionLogSeverityLevel(level: Int64): Unit {
        if (level < Int64(Int32.Min) || level > Int64(Int32.Max)) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: set session log severity level: " + level.toString() + " does not fit in C int")
        }
        lockUsable("set session log severity level")
        try {
            try {
                checkStatus(unsafe { RUNTIME.api.setSessionLogSeverityLevel(handle, Int32(level)) })
            } catch (e: Exception) {
                throw wrapErr("set session log severity level", e)
            }
        } finally {
            unlock()
        }
    }

    // setSessionLogVerbosityLevel 设置会话日志的详细级别（VLOG 级别），非负值。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public func setSessionLogVerbosityLevel(level: Int64): Unit {
        if (level < Int64(Int32.Min) || level > Int64(Int32.Max)) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: set session log verbosity level: " + level.toString() + " does not fit in C int")
        }
        lockUsable("set session log verbosity level")
        try {
            try {
                checkStatus(unsafe { RUNTIME.api.setSessionLogVerbosityLevel(handle, Int32(level)) })
            } catch (e: Exception) {
                throw wrapErr("set session log verbosity level", e)
            }
        } finally {
            unlock()
        }
    }

    // disablePerSessionThreads 停用会话私有线程池，改用 initializeWithGlobalThreadPools
    // 创建的全局共享线程池。环境以普通 initialize 创建时不要开启此选项。
    // 可能经 wrapErr 抛出 OrtException。
    public func disablePerSessionThreads(): Unit {
        lockUsable("disable per session threads")
        try {
            try {
                checkStatus(unsafe { RUNTIME.api.disablePerSessionThreads(handle) })
            } catch (e: Exception) {
                throw wrapErr("disable per session threads", e)
            }
        } finally {
            unlock()
        }
    }

    // getExecutionMode 返回当前执行模式，要求 ORT 1.27 或更高版本。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public func getExecutionMode(): ExecutionMode {
        lockUsable("get execution mode")
        try {
            if (RUNTIME.negotiatedApiVersion < 27) {
                throw OrtException(ERROR_CODE_FAIL,
                    "ort: GetExecutionMode requires ORT >= 1.27 (have API version " +
                        RUNTIME.negotiatedApiVersion.toString() + ")")
            }
            try {
                return callOutInt32({p => unsafe { RUNTIME.api.getSessionExecutionMode(handle, p) }})
            } catch (e: Exception) {
                throw wrapErr("get execution mode", e)
            }
        } finally {
            unlock()
        }
    }

    // isMemPatternEnabled 报告内存模式优化是否开启，要求 ORT 1.27 或更高版本。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public func isMemPatternEnabled(): Bool {
        lockUsable("get mem pattern enabled")
        try {
            if (RUNTIME.negotiatedApiVersion < 27) {
                throw OrtException(ERROR_CODE_FAIL,
                    "ort: IsMemPatternEnabled requires ORT >= 1.27 (have API version " +
                        RUNTIME.negotiatedApiVersion.toString() + ")")
            }
            try {
                return callOutInt32({p => unsafe { RUNTIME.api.getMemPatternEnabled(handle, p) }}) != 0
            } catch (e: Exception) {
                throw wrapErr("get mem pattern enabled", e)
            }
        } finally {
            unlock()
        }
    }

    // addInitializer 用给定张量覆盖模型的初始化值。
    // 在这些选项、选项副本或由它们创建的会话仍在使用期间，调用方须保持张量打开。
    // 可能经 wrapErr 抛出 OrtException。
    public func addInitializer(name: String, value: Tensor): Unit {
        rejectNUL(name, "initializer name")
        lockUsable("add initializer")
        try {
            value.checkUsable("add initializer")
            try {
                checkStatus(withCString(name, {
                    cName => unsafe { RUNTIME.api.addInitializer(handle, cName, value.value) }
                }))
            } catch (e: Exception) {
                throw wrapErr("add initializer", e)
            }
            initializers = initializers.concat([value])
        } finally {
            unlock()
        }
    }

    // setOptimizedModelFilePath 设置优化后模型的保存路径。
    // 可能经 wrapErr 抛出 OrtException。
    public func setOptimizedModelFilePath(path: String): Unit {
        rejectNUL(path, "path")
        lockUsable("set optimized model path")
        try {
            try {
                checkStatus(withCString(path, {
                    cPath => unsafe { RUNTIME.api.setOptimizedModelFilePath(handle, cPath) }
                }))
            } catch (e: Exception) {
                throw wrapErr("set optimized model path", e)
            }
        } finally {
            unlock()
        }
    }

    // registerCustomOpsLibrary 加载包含自定义算子的共享库。
    // 可能经 wrapErr 抛出 OrtException。
    public func registerCustomOpsLibrary(libraryPath: String): Unit {
        rejectNUL(libraryPath, "path")
        lockUsable("register custom ops library")
        try {
            try {
                checkStatus(withCString(libraryPath, {
                    cPath => unsafe { RUNTIME.api.registerCustomOpsLibraryV2(handle, cPath) }
                }))
            } catch (e: Exception) {
                throw wrapErr("register custom ops library", e)
            }
        } finally {
            unlock()
        }
    }

    // hasSessionConfigEntry 报告会话配置中是否存在指定键。
    // 可能经 wrapErr 抛出 OrtException。
    public func hasSessionConfigEntry(key: String): Bool {
        rejectNUL(key, "session config key")
        lockUsable("has session config entry")
        try {
            try {
                return withCString(key, {
                    cKey => callOutInt32({p => unsafe { RUNTIME.api.hasSessionConfigEntry(handle, cKey, p) }}) != 0
                })
            } catch (e: Exception) {
                throw wrapErr("has session config entry", e)
            }
        } finally {
            unlock()
        }
    }

    // getSessionConfigEntry 返回指定会话配置键的值。
    // 可能经 wrapErr 抛出 OrtException。
    public func getSessionConfigEntry(key: String): String {
        rejectNUL(key, "session config key")
        lockUsable("get session config entry")
        try {
            let size = try {
                withCString(key, {
                    cKey => callOutSizeT({
                        p => unsafe { RUNTIME.api.getSessionConfigEntry(handle, cKey, CPointer<UInt8>(), p) }
                    })
                })
            } catch (e: Exception) {
                throw wrapErr("get session config entry size", e)
            }
            if (size == 0) {
                return ""
            }
            let buf = Array<UInt8>(Int64(size), repeat: 0)
            try {
                withCString(key, {
                    cKey => unsafe {
                        let bh = acquireArrayRawData(buf)
                        var sizeBox = Array<UIntNative>(1, repeat: size)
                        let sh = acquireArrayRawData(sizeBox)
                        var status: CPointer<Unit> = CPointer<Unit>()
                        try {
                            status = RUNTIME.api.getSessionConfigEntry(handle, cKey, bh.pointer, sh.pointer)
                        } finally {
                            releaseArrayRawData(bh)
                            releaseArrayRawData(sh)
                        }
                        checkStatus(status)
                    }
                })
            } catch (e: Exception) {
                throw wrapErr("get session config entry", e)
            }
            return bytesToCString(buf)
        } finally {
            unlock()
        }
    }

    // close 释放会话选项，可重复调用。
    // isClosed 报告会话选项是否已关闭。
    public func isClosed(): Bool {
        return handle.isNull()
    }

    public func close(): Unit {
        mu.lock()
        try {
            if (!handle.isNull()) {
                unsafe { RUNTIME.api.releaseSessionOptions(handle) }
                handle = CPointer<Unit>()
                initializers = []
            }
        } finally {
            mu.unlock()
        }
    }

    // 可能经 wrapErr 抛出 OrtException。
    func appendCUDA(options: HashMap<String, String>): Unit {
        let cudaOpts = try { // cjlint-ignore !G.VAR.02 跨 try/finally 持有选项句柄以便释放
            callOutHandle({p => unsafe { RUNTIME.api.createCUDAProviderOptions(p) }})
        } catch (e: Exception) {
            throw wrapErr("create cuda options", e)
        }
        try {
            if (options.size > 0) {
                updateCudaOptions(cudaOpts, options)
            }
            checkStatusWrapped(unsafe { RUNTIME.api.sessionOptionsAppendExecutionProvider_CUDA_V2(handle, cudaOpts) },
                "append cuda provider")
        } finally {
            unsafe { RUNTIME.api.releaseCUDAProviderOptions(cudaOpts) }
        }
    }

    // updateCudaOptions 用键值对更新 CUDA 提供程序选项。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func updateCudaOptions(cudaOpts: CPointer<Unit>, options: HashMap<String, String>): Unit {
        let kv = KVBundles(options) // cjlint-ignore !G.VAR.02 跨 try/finally 持有字符串数组以便释放
        try {
            unsafe {
                let kh = acquireArrayRawData(kv.keys)
                let vh = acquireArrayRawData(kv.vals)
                try {
                    checkStatusWrapped(
                        RUNTIME.api.updateCUDAProviderOptions(cudaOpts, kh.pointer, vh.pointer, UIntNative(options.size)),
                        "update cuda options")
                } finally {
                    releaseArrayRawData(kh)
                    releaseArrayRawData(vh)
                }
            }
        } finally {
            kv.free()
        }
    }

    // 可能经 wrapErr 抛出 OrtException。
    func appendTensorRT(options: HashMap<String, String>): Unit {
        let trtOpts = try { // cjlint-ignore !G.VAR.02 跨 try/finally 持有选项句柄以便释放
            callOutHandle({p => unsafe { RUNTIME.api.createTensorRTProviderOptions(p) }})
        } catch (e: Exception) {
            throw wrapErr("create tensorrt options", e)
        }
        try {
            if (options.size > 0) {
                updateTensorRTOptions(trtOpts, options)
            }
            checkStatusWrapped(unsafe { RUNTIME.api.sessionOptionsAppendExecutionProvider_TensorRT_V2(handle, trtOpts) },
                "append tensorrt provider")
        } finally {
            unsafe { RUNTIME.api.releaseTensorRTProviderOptions(trtOpts) }
        }
    }

    // updateTensorRTOptions 用键值对更新 TensorRT 提供程序选项。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func updateTensorRTOptions(trtOpts: CPointer<Unit>, options: HashMap<String, String>): Unit {
        let kv = KVBundles(options) // cjlint-ignore !G.VAR.02 跨 try/finally 持有字符串数组以便释放
        try {
            unsafe {
                let kh = acquireArrayRawData(kv.keys)
                let vh = acquireArrayRawData(kv.vals)
                try {
                    checkStatusWrapped(
                        RUNTIME
                            .api
                            .updateTensorRTProviderOptions(trtOpts, kh.pointer, vh.pointer, UIntNative(options.size)),
                        "update tensorrt options")
                } finally {
                    releaseArrayRawData(kh)
                    releaseArrayRawData(vh)
                }
            }
        } finally {
            kv.free()
        }
    }

    // 可能经 wrapErr 抛出 OrtException。
    func appendGenericProvider(name: String, options: HashMap<String, String>): Unit {
        try {
            checkStatus(withCString(name, {
                cName => unsafe {
                    if (options.size == 0) {
                        RUNTIME
                            .api
                            .sessionOptionsAppendExecutionProvider(handle, cName, CPointer<CPointer<UInt8>>(),
                                CPointer<CPointer<UInt8>>(), 0)
                    } else {
                        appendProviderWithOptions(cName, options)
                    }
                }
            }))
        } catch (e: Exception) {
            throw wrapErr("append provider", e)
        }
    }

    // appendProviderWithOptions 带着键值对选项追加执行提供程序。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func appendProviderWithOptions(cName: CPointer<UInt8>, options: HashMap<String, String>): CPointer<Unit> {
        let kv = KVBundles(options) // cjlint-ignore !G.VAR.02 跨 try/finally 持有字符串数组以便释放
        try {
            unsafe {
                let kh = acquireArrayRawData(kv.keys)
                let vh = acquireArrayRawData(kv.vals)
                try {
                    return RUNTIME
                        .api
                        .sessionOptionsAppendExecutionProvider(handle, cName, kh.pointer, vh.pointer,
                            UIntNative(options.size))
                } finally {
                    releaseArrayRawData(kh)
                    releaseArrayRawData(vh)
                }
            }
        } finally {
            kv.free()
        }
    }

    // setUserLogger 为由这些选项创建的会话设置自定义日志回调，替代默认日志输出。
    // fn 为 None 时恢复默认日志。回调可能从 ONNX Runtime 的内部线程并发调用，
    // 因此回调须并发安全且不得抛出未捕获异常。
    //
    // 通过选项创建的每个会话在存续期间都可能发出日志，注册的条目无法撤销，
    // 请避免以高频变化的闭包反复调用，以免注册表持续增长。
    // 可能经 wrapErr 抛出 OrtException。
    public func setUserLogger(fn: ?LoggerFunc): Unit {
        lockUsable("set user logger")
        try {
            if (let Some(cb) <- fn) {
                let tokenPtr = unsafe { LibC.malloc<Int64>(count: 1) }
                unsafe { tokenPtr.write(0, LOG_REGISTRY.register(cb)) }
                checkStatusWrapped(unsafe {
                    RUNTIME.api.setUserLoggingFunction(handle, logTrampoline, CPointer<Unit>(tokenPtr)) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
                }, "set user logger")
            } else {
                checkStatusWrapped(unsafe {
                    RUNTIME
                        .api
                        .setUserLoggingFunction(handle,
                            CFunc<(CPointer<Unit>, Int32, CPointer<UInt8>, CPointer<UInt8>, CPointer<UInt8>, CPointer<UInt8>) -> Unit>(
                                CPointer<Unit>()), CPointer<Unit>())
                }, "set user logger")
            }
        } finally {
            unlock()
        }
    }

    // create 使用默认值创建会话选项。
    // 可能经 wrapErr 抛出 OrtException。
    public static func create(): SessionOptions {
        RUNTIME.checkInit()
        let handle = try {
            callOutHandle({p => unsafe { RUNTIME.api.createSessionOptions(p) }})
        } catch (e: Exception) {
            throw wrapErr("create session options", e)
        }
        return SessionOptions(handle)
    }
}

// newSessionOptions 使用默认值创建会话选项。
// 可能经 wrapErr 抛出 OrtException。
public func newSessionOptions(): SessionOptions {
    return SessionOptions.create()
}

// KVBundles 保存 map 转换出的 C 字符串键值数组及其内存所有权。
class KVBundles {
    let keys: Array<CPointer<UInt8>>
    let vals: Array<CPointer<UInt8>>
    let hold: ArrayList<CString>

    init(options: HashMap<String, String>) {
        let keyList = ArrayList<CPointer<UInt8>>()
        let valList = ArrayList<CPointer<UInt8>>()
        hold = ArrayList<CString>()
        for ((k, v) in options) {
            let ck = unsafe { LibC.mallocCString(k) }
            let cv = unsafe { LibC.mallocCString(v) }
            hold.add(ck)
            hold.add(cv)
            keyList.add(ck.getChars())
            valList.add(cv.getChars())
        }
        keys = keyList.toArray()
        vals = valList.toArray()
    }

    // free 释放持有的 C 字符串。
    func free(): Unit {
        freeTokens(hold)
    }
}

func freeTokens(hold: ArrayList<CString>): Unit {
    for (i in 0..hold.size) {
        unsafe { LibC.free(hold[i]) }
    }
}

func validateStringMap(values: HashMap<String, String>, context: String): Unit {
    for ((k, v) in values) {
        rejectNUL(k, context + " key")
        rejectNUL(v, context + " value")
    }
}
