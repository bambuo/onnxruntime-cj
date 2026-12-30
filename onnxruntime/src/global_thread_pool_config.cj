package onnxruntime

// GlobalThreadPoolConfig 描述 initializeWithGlobalThreadPools 创建的全局共享线程池。
// 各字段零值表示采用 ONNX Runtime 默认配置；配置仅在环境创建期间读取一次。
public class GlobalThreadPoolConfig {
    // intraOpNumThreads 是单个算子内部使用的线程数，0 表示默认。
    public var intraOpNumThreads: Int64 = 0
    // interOpNumThreads 是并行执行独立算子使用的线程数，0 表示默认。
    public var interOpNumThreads: Int64 = 0
    // spinAllowSpinning 报告空闲线程是否自旋等待。
    public var spinAllowSpinning: Bool = false
    // intraOpThreadAffinity 设置 intra-op 线程的 CPU 亲和性，如 "1-8;8-16"。
    // 空字符串表示不设置。
    public var intraOpThreadAffinity: String = ""

    public init() {
    }
}

// ThreadingOptionsHandle 持有 OrtThreadingOptions 句柄，在环境创建后释放。
class ThreadingOptionsHandle {
    let handle: CPointer<Unit>
    private var released: Bool = false

    init(handle: CPointer<Unit>) {
        this.handle = handle
    }

    func release(): Unit {
        if (!released) {
            released = true
            unsafe { RUNTIME.api.releaseThreadingOptions(handle) }
        }
    }
}

// createGlobalThreadPool 按配置创建线程池选项。出错时已在内部释放句柄。
// 失败时抛出 OrtException（或经 wrapErr 包装）。
func createGlobalThreadPool(cfg: GlobalThreadPoolConfig): ThreadingOptionsHandle {
    let handle = try {
        callOutHandle({p => unsafe { RUNTIME.api.createThreadingOptions(p) }})
    } catch (e: Exception) {
        throw wrapErr("create threading options", e)
    }
    let holder = ThreadingOptionsHandle(handle)
    try {
        applyThreadPoolConfig(handle, cfg)
    } catch (e: Exception) {
        holder.release()
        throw e
    }
    return holder
}

// validateThreadCount 校验线程数能否放入 C int。
// 失败时抛出 OrtException。
func validateThreadCount(n: Int64, label: String): Unit {
    if (n < 0) {
        throw OrtException(ERROR_CODE_FAIL,
            "ort: global thread pools: " + label + " thread count must be non-negative, got " + n.toString())
    }
    if (n > Int64(Int32.Max)) {
        throw OrtException(ERROR_CODE_FAIL,
            "ort: global thread pools: " + label + " thread count " + n.toString() + " does not fit in C int")
    }
}

// applyThreadPoolConfig 把线程池配置写入 OrtThreadingOptions 句柄。
// 失败时抛出 OrtException（或经 wrapErr 包装）。
func applyThreadPoolConfig(handle: CPointer<Unit>, cfg: GlobalThreadPoolConfig): Unit {
    validateThreadCount(cfg.intraOpNumThreads, "intra op")
    if (cfg.intraOpNumThreads != 0) {
        try {
            checkStatus(unsafe { RUNTIME.api.setGlobalIntraOpNumThreads(handle, Int32(cfg.intraOpNumThreads)) })
        } catch (e: Exception) {
            throw wrapErr("set global intra op threads", e)
        }
    }
    validateThreadCount(cfg.interOpNumThreads, "inter op")
    if (cfg.interOpNumThreads != 0) {
        try {
            checkStatus(unsafe { RUNTIME.api.setGlobalInterOpNumThreads(handle, Int32(cfg.interOpNumThreads)) })
        } catch (e: Exception) {
            throw wrapErr("set global inter op threads", e)
        }
    }
    try {
        checkStatus(unsafe { RUNTIME.api.setGlobalSpinControl(handle, if (cfg.spinAllowSpinning) {
            1
        } else {
            0
        }) })
    } catch (e: Exception) {
        throw wrapErr("set global spin control", e)
    }
    if (cfg.intraOpThreadAffinity != "") {
        applyThreadAffinity(handle, cfg.intraOpThreadAffinity)
    }
}

// applyThreadAffinity 设置 intra-op 线程的 CPU 亲和性。
// 失败时抛出 OrtException（或经 wrapErr 包装）。
func applyThreadAffinity(handle: CPointer<Unit>, affinity: String): Unit {
    rejectNUL(affinity, "thread affinity string")
    try {
        checkStatus(withCString(affinity, {
            p => unsafe { RUNTIME.api.setGlobalIntraOpThreadAffinity(handle, p) }
        }))
    } catch (e: Exception) {
        throw wrapErr("set global intra op thread affinity", e)
    }
}
