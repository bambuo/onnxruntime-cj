package onnxruntime

import std.sync.{AtomicInt64, ReadWriteLock}
import std.env.getVariable
import std.collection.ArrayList

// ── 平台库名（纯函数） ──────────────────────────────────────

@When[os == "macOS"]
func platformLibraryName(): String {
    return "libonnxruntime.dylib"
}

@When[os == "Linux"]
func platformLibraryName(): String {
    return "libonnxruntime.so"
}

@When[os == "Windows"]
func platformLibraryName(): String {
    return "onnxruntime.dll"
}

// resolveDir 当路径为目录时拼上平台库名，否则视为库文件本身返回。
func resolveDir(path: String): String {
    if (path.endsWith(".dylib") || path.endsWith(".so") || path.endsWith(".dll")) {
        return path
    }
    if (path.endsWith("/")) {
        return path + platformLibraryName()
    }
    return path + "/" + platformLibraryName()
}

// ── 运行时环境对象 ──────────────────────────────────────────
//
// Runtime 封装 ONNX Runtime 进程级环境：共享库句柄、C API 函数表、环境与 CPU
// 内存信息以及生命周期状态。进程内通过唯一的 RUNTIME 实例访问；初始化成功后
// api 表只读，其他线程可无锁访问。其余可变状态由 rw 读写锁保护。

class Runtime {
    let rw = ReadWriteLock()
    let sessionCount = AtomicInt64(0)
    var configuredLibPath: ?String = None
    var libHandle: CPointer<Unit> = CPointer<Unit>()
    var initialized: Bool = false
    var shutdownFlag: Bool = false
    var negotiatedApiVersion: Int64 = 0
    var ortLibVersion: String = ""
    var envHandle: CPointer<Unit> = CPointer<Unit>()
    var cpuMemInfoHandle: CPointer<Unit> = CPointer<Unit>()

    // api 为解析出的 ONNX Runtime C API 函数指针表。
    var api: OrtApi = OrtApi()

    init() {
    }

    // resolveLibPath 按优先级确定共享库路径：显式设置 > ORT_LIB_PATH 环境变量 > 平台默认库名。
    func resolveLibPath(): String {
        if (let Some(p) <- configuredLibPath) {
            return resolveDir(p)
        }
        if (let Some(ep) <- getVariable("ORT_LIB_PATH")) {
            if (ep.size > 0) {
                return resolveDir(ep)
            }
        }
        return platformLibraryName()
    }

    // checkInit 在未初始化或已关闭时抛出异常。
    // 失败时抛出 OrtException。
    func checkInit(): Unit {
        if (!initialized) {
            if (shutdownFlag) {
                throw OrtException(ERROR_CODE_FAIL, "ort: already shut down")
            }
            throw OrtException(ERROR_CODE_FAIL, "ort: not initialized; call initialize() first")
        }
    }

    // withRuntime 在持有运行时读锁并确认已初始化后执行 f。
    func withRuntime<T>(f: () -> T): T {
        rw.readLock.lock()
        try {
            checkInit()
            return f()
        } finally {
            rw.readLock.unlock()
        }
    }

    // setSharedLibraryPath 设置 ONNX Runtime 共享库路径。
    // 须在 initialize 前调用，initialize 成功后设置将被忽略。
    func configureLibraryPath(path: String): Unit {
        rw.writeLock.lock()
        try {
            if (!initialized) {
                configuredLibPath = path
            }
        } finally {
            rw.writeLock.unlock()
        }
    }

    // initialize 初始化 ONNX Runtime 环境并在加载模型前关闭平台遥测。
    // 初始化失败时可重试，成功后可重复调用。
    func initRuntime(): Unit {
        initializeEnv(None)
    }

    // initializeWithGlobalThreadPools 初始化带全局共享线程池的 ONNX Runtime 环境，并关闭平台遥测。
    func initWithGlobalThreadPools(cfg: ?GlobalThreadPoolConfig): Unit {
        initializeEnv(cfg)
    }

    // initializeEnv 创建进程级环境。threadingCfg 非 None 时创建带全局共享线程池的环境。
    // ORT 仅在环境创建期间读取线程池配置，句柄在环境创建后立即释放。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func initializeEnv(threadingCfg: ?GlobalThreadPoolConfig): Unit {
        rw.writeLock.lock()
        try {
            if (shutdownFlag) {
                throw OrtException(ERROR_CODE_FAIL, "ort: already shut down")
            }
            if (initialized) {
                return
            }
            let loaded = try {
                loadLibrary(resolveLibPath())
            } catch (e: Exception) {
                throw wrapErr("load library", e)
            }
            try {
                let resolved = try {
                    resolveApi(loaded[1])
                } catch (e: Exception) {
                    throw wrapErr("init api", e)
                }
                api = resolved[0]
                negotiatedApiVersion = resolved[1]
                ortLibVersion = resolved[2]
                initializeWithOptionalThreadPool(loaded[0], threadingCfg)
            } catch (e: Exception) {
                api = OrtApi()
                closeLibrary(loaded[0])
                throw e
            }
        } finally {
            rw.writeLock.unlock()
        }
    }

    // initializeWithOptionalThreadPool 在 API 表就绪后创建环境、关闭平台遥测并记录 CPU 内存信息。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func initializeWithOptionalThreadPool(handle: CPointer<Unit>, threadingCfg: ?GlobalThreadPoolConfig): Unit {
        var holder: ?ThreadingOptionsHandle = None
        if (let Some(cfg) <- threadingCfg) {
            holder = createGlobalThreadPool(cfg)
        }
        try {
            let nativeEnv = createRuntimeEnv(holder)
            var envCreated = true
            try {
                try {
                    checkStatus(unsafe { api.disableTelemetryEvents(nativeEnv) })
                } catch (e: Exception) {
                    throw wrapErr("disable telemetry", e)
                }
                let memInfo = try {
                    callOutHandle(
                        {p => unsafe { api.createCpuMemoryInfo(ORT_DEVICE_ALLOCATOR, ORT_MEM_TYPE_DEFAULT, p) }})
                } catch (e: Exception) {
                    throw wrapErr("create cpu memory info", e)
                }
                envHandle = nativeEnv
                cpuMemInfoHandle = memInfo
                libHandle = handle
                initialized = true
                envCreated = false
            } catch (e: Exception) {
                if (envCreated) {
                    unsafe { api.releaseEnv(nativeEnv) }
                }
                throw e
            }
        } finally {
            if (let Some(th) <- holder) {
                th.release()
            }
        }
    }

    // createRuntimeEnv 创建 OrtEnv；holder 非空时使用全局共享线程池创建。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func createRuntimeEnv(holder: ?ThreadingOptionsHandle): CPointer<Unit> {
        let created = try {
            unsafe {
                let logId = LibC.mallocCString("onnxruntime-cj")
                try {
                    if (let Some(th) <- holder) {
                        callOutHandle({
                            p => unsafe {
                                api.createEnvWithGlobalThreadPools(ORT_LOGGING_LEVEL_WARNING, logId.getChars(),
                                    th.handle, p)
                            }
                        })
                    } else {
                        callOutHandle({p => unsafe { api.createEnv(ORT_LOGGING_LEVEL_WARNING, logId.getChars(), p) }})
                    }
                } finally {
                    LibC.free(logId)
                }
            }
        } catch (e: Exception) {
            throw wrapErr("create env", e)
        }
        return created
    }

    // getVersion 返回 ORT 共享库的版本字符串，例如 "1.27.0"。须在 initialize 成功后调用。
    // 失败时抛出 OrtException。
    func libraryVersion(): String {
        rw.readLock.lock()
        try {
            if (!initialized) {
                throw OrtException(ERROR_CODE_FAIL, "ort: not initialized; call initialize() first")
            }
            return ortLibVersion
        } finally {
            rw.readLock.unlock()
        }
    }

    // apiVersion 返回 initialize 时协商出的 ORT API 版本。
    func currentApiVersion(): Int64 {
        rw.readLock.lock()
        try {
            return negotiatedApiVersion
        } finally {
            rw.readLock.unlock()
        }
    }

    // isInitialized 报告 initialize 是否已成功完成。
    func isReady(): Bool {
        rw.readLock.lock()
        try {
            return initialized
        } finally {
            rw.readLock.unlock()
        }
    }

    // shutdown 释放 ONNX Runtime 环境。仍有未关闭或被 I/O 绑定持有的会话时抛出异常。
    // shutdown 成功后无法再次调用 initialize。共享库继续保留，供仍可独立关闭的句柄释放资源。
    // 失败时抛出 OrtException。
    func shutdownRuntime(): Unit {
        rw.writeLock.lock()
        try {
            if (shutdownFlag) {
                return
            }
            if (!initialized) {
                shutdownFlag = true
                return
            }
            let n = sessionCount.load()
            if (n > 0) {
                throw OrtException(ERROR_CODE_FAIL, "ort: cannot shut down: " + n.toString() + " session(s) still open")
            }
            shutdownFlag = true
            initialized = false
            unsafe {
                api.releaseMemoryInfo(cpuMemInfoHandle)
                cpuMemInfoHandle = CPointer<Unit>()
                api.releaseEnv(envHandle)
                envHandle = CPointer<Unit>()
            }
        } finally {
            rw.writeLock.unlock()
        }
    }

    // enableTelemetry 开启平台遥测。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func enableTelemetryEvents(): Unit {
        rw.writeLock.lock()
        try {
            if (!initialized) {
                throw OrtException(ERROR_CODE_FAIL, "ort: not initialized; call initialize() first")
            }
            try {
                checkStatus(unsafe { api.enableTelemetryEvents(envHandle) })
            } catch (e: Exception) {
                throw wrapErr("enable telemetry", e)
            }
        } finally {
            rw.writeLock.unlock()
        }
    }

    // disableTelemetry 关闭平台遥测。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func disableTelemetryEvents(): Unit {
        rw.writeLock.lock()
        try {
            if (!initialized) {
                throw OrtException(ERROR_CODE_FAIL, "ort: not initialized; call initialize() first")
            }
            try {
                checkStatus(unsafe { api.disableTelemetryEvents(envHandle) })
            } catch (e: Exception) {
                throw wrapErr("disable telemetry", e)
            }
        } finally {
            rw.writeLock.unlock()
        }
    }

    // availableProviders 返回已加载 ORT 共享库中的可用执行提供程序。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func collectProviders(): Array<String> {
        rw.readLock.lock()
        try {
            checkInit()
        } finally {
            rw.readLock.unlock()
        }
        let (providersPtr, count) = queryAvailableProviders()
        return parseProviders(providersPtr, count)
    }

    // queryAvailableProviders 调用 C API 获取提供程序数组与数量。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func queryAvailableProviders(): (CPointer<CPointer<UInt8>>, Int32) {
        let outPtr = Array<CPointer<CPointer<UInt8>>>(1, repeat: CPointer<CPointer<UInt8>>())
        let outCount = Array<Int32>(1, repeat: 0)
        unsafe {
            let h1 = acquireArrayRawData(outPtr)
            let h2 = acquireArrayRawData(outCount)
            var status: CPointer<Unit> = CPointer<Unit>()
            try {
                status = api.getAvailableProviders(h1.pointer, h2.pointer)
            } finally {
                releaseArrayRawData(h1)
                releaseArrayRawData(h2)
            }
            try {
                checkStatus(status)
            } catch (e: Exception) {
                throw wrapErr("get available providers", e)
            }
        }
        return (outPtr[0], outCount[0])
    }

    // parseProviders 把 C 提供程序字符串数组转为仓颉数组并释放原生数组。
    // 失败时抛出 OrtException。
    func parseProviders(providersPtr: CPointer<CPointer<UInt8>>, count: Int32): Array<String> {
        if (count < 0) {
            throw OrtException(ERROR_CODE_FAIL,
                "ort: get available providers: count " + count.toString() + " exceeds addressable range")
        }
        let n = Int64(count)
        if (n == 0) {
            unsafe { freeProviders(providersPtr, count) }
            return []
        }
        if (providersPtr.isNull()) {
            throw OrtException(ERROR_CODE_FAIL,
                "ort: get available providers: ORT returned nil providers for count " + n.toString())
        }
        let list = ArrayList<String>()
        unsafe {
            for (i in 0..n) {
                list.add(cStringToSj(providersPtr.read(i)))
            }
        }
        unsafe { freeProviders(providersPtr, count) }
        return list.toArray()
    }

    // addSession 记录一个活动会话（会话创建成功后调用）。
    func addSession(): Unit {
        sessionCount.fetchAdd(1)
    }

    // removeSession 记录一个会话已释放（原生会话句柄释放后调用）。
    func removeSession(): Unit {
        sessionCount.fetchSub(1)
    }
}

// RUNTIME 是进程级 ONNX Runtime 环境的唯一实例。
let RUNTIME = Runtime()

// ── 公开外观函数 ────────────────────────────────────────────

// setSharedLibraryPath 设置 ONNX Runtime 共享库路径。
// 须在 initialize 前调用，initialize 成功后设置将被忽略。
public func setSharedLibraryPath(path: String): Unit {
    RUNTIME.configureLibraryPath(path)
}

// initialize 初始化 ONNX Runtime 环境并在加载模型前关闭平台遥测。
// 初始化失败时可重试，成功后可重复调用。
public func initialize(): Unit {
    RUNTIME.initRuntime()
}

// initializeWithGlobalThreadPools 初始化带全局共享线程池的 ONNX Runtime 环境，并关闭平台遥测。
// 环境为进程级单例，须在 initialize 之前调用；两者谁先成功执行，谁决定环境的线程池模式，
// 已初始化时调用不改变现有环境。cfg 为 None 时使用默认线程池配置。
public func initializeWithGlobalThreadPools(cfg: ?GlobalThreadPoolConfig): Unit {
    RUNTIME.initWithGlobalThreadPools(cfg)
}

// getVersion 返回 ORT 共享库的版本字符串，例如 "1.27.0"。须在 initialize 成功后调用。
// 失败时抛出 OrtException。
public func getVersion(): String {
    return RUNTIME.libraryVersion()
}

// apiVersion 返回 initialize 时协商出的 ORT API 版本。
public func apiVersion(): Int64 {
    return RUNTIME.currentApiVersion()
}

// isInitialized 报告 initialize 是否已成功完成。
public func isInitialized(): Bool {
    return RUNTIME.isReady()
}

// shutdown 释放 ONNX Runtime 环境。仍有未关闭或被 I/O 绑定持有的会话时抛出异常。
// shutdown 成功后无法再次调用 initialize。共享库继续保留，供仍可独立关闭的句柄释放资源。
// 失败时抛出 OrtException。
public func shutdown(): Unit {
    RUNTIME.shutdownRuntime()
}

// enableTelemetry 开启平台遥测。
// 失败时抛出 OrtException（或经 wrapErr 包装）。
public func enableTelemetry(): Unit {
    RUNTIME.enableTelemetryEvents()
}

// disableTelemetry 关闭平台遥测。
// 失败时抛出 OrtException（或经 wrapErr 包装）。
public func disableTelemetry(): Unit {
    RUNTIME.disableTelemetryEvents()
}

// availableProviders 返回已加载 ORT 共享库中的可用执行提供程序。
// 失败时抛出 OrtException（或经 wrapErr 包装）。
public func availableProviders(): Array<String> {
    return RUNTIME.collectProviders()
}
