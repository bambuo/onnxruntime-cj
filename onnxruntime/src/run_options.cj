package onnxruntime

import std.sync.{Mutex, ReadWriteLock}

// RunOptions 保存单次推理的选项。
//
// setTerminate/unsetTerminate 可在另一线程与正在执行的 run 并发调用，
// 用于中止在途推理；close 使用写锁，等待所有使用中的调用结束后才释放句柄。
public class RunOptions <: Resource {
    let rw = ReadWriteLock()
    let terminateMu = Mutex()
    var handle: CPointer<Unit>
    var terminateRequested: Bool = false

    init(handle: CPointer<Unit>) {
        this.handle = handle
    }

    // lockUsable 持有共享读锁并检查句柄可用，防止 close 释放正在使用的句柄。
    // 读锁可被多个线程同时持有，因此推理进行期间其他线程仍可调用 setTerminate。
    // 失败时抛出 OrtException。
    func lockUsable(op: String): Unit {
        rw.readLock.lock()
        if (handle.isNull()) {
            rw.readLock.unlock()
            throw OrtException(ERROR_CODE_FAIL, "ort: " + op + ": run options are nil or closed")
        }
    }

    func unlock(): Unit {
        rw.readLock.unlock()
    }

    // setLogVerbosityLevel 设置推理日志的详细级别（VLOG 级别）。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public func setLogVerbosityLevel(level: Int64): Unit {
        if (level < Int64(Int32.Min) || level > Int64(Int32.Max)) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: set run log verbosity level: " + level.toString() + " does not fit in C int")
        }
        lockUsable("set run log verbosity level")
        try {
            try {
                checkStatus(unsafe { RUNTIME.api.runOptionsSetRunLogVerbosityLevel(handle, Int32(level)) })
            } catch (e: Exception) {
                throw wrapErr("set run log verbosity level", e)
            }
        } finally {
            unlock()
        }
    }

    // setLogSeverityLevel 设置推理日志的严重级别阈值。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public func setLogSeverityLevel(level: Int64): Unit {
        if (level < Int64(Int32.Min) || level > Int64(Int32.Max)) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: set run log severity level: " + level.toString() + " does not fit in C int")
        }
        lockUsable("set run log severity level")
        try {
            try {
                checkStatus(unsafe { RUNTIME.api.runOptionsSetRunLogSeverityLevel(handle, Int32(level)) })
            } catch (e: Exception) {
                throw wrapErr("set run log severity level", e)
            }
        } finally {
            unlock()
        }
    }

    // setTag 设置本次推理的日志标识。
    // 可能经 wrapErr 抛出 OrtException。
    public func setTag(tag: String): Unit {
        rejectNUL(tag, "run tag")
        lockUsable("set run tag")
        try {
            try {
                checkStatus(withCString(tag, {
                    cTag => unsafe { RUNTIME.api.runOptionsSetRunTag(handle, cTag) }
                }))
            } catch (e: Exception) {
                throw wrapErr("set run tag", e)
            }
        } finally {
            unlock()
        }
    }

    // setTerminate 请求终止正在执行的推理。可从另一线程在 run 执行期间调用。
    // 可能经 wrapErr 抛出 OrtException。
    public func setTerminate(): Unit {
        lockUsable("set terminate")
        try {
            terminateMu.lock()
            try {
                try {
                    checkStatus(unsafe { RUNTIME.api.runOptionsSetTerminate(handle) })
                } catch (e: Exception) {
                    throw wrapErr("set terminate", e)
                }
                terminateRequested = true
            } finally {
                terminateMu.unlock()
            }
        } finally {
            unlock()
        }
    }

    // unsetTerminate 清除终止请求。
    // 可能经 wrapErr 抛出 OrtException。
    public func unsetTerminate(): Unit {
        lockUsable("unset terminate")
        try {
            terminateMu.lock()
            try {
                try {
                    checkStatus(unsafe { RUNTIME.api.runOptionsUnsetTerminate(handle) })
                } catch (e: Exception) {
                    throw wrapErr("unset terminate", e)
                }
                terminateRequested = false
            } finally {
                terminateMu.unlock()
            }
        } finally {
            unlock()
        }
    }

    // addConfigEntry 设置推理配置键值对。
    // 可能经 wrapErr 抛出 OrtException。
    public func addConfigEntry(key: String, value: String): Unit {
        rejectNUL(key, "run config key")
        rejectNUL(value, "run config value")
        lockUsable("add run config entry")
        try {
            try {
                checkStatus(withCString(key, {
                    cKey => withCString(value, {
                        cVal => unsafe { RUNTIME.api.addRunConfigEntry(handle, cKey, cVal) }
                    })
                }))
            } catch (e: Exception) {
                throw wrapErr("add run config entry", e)
            }
        } finally {
            unlock()
        }
    }

    // close 释放推理选项，可重复调用。等待所有使用中的调用结束后才释放句柄。
    // isClosed 报告推理选项是否已关闭。
    public func isClosed(): Bool {
        return handle.isNull()
    }

    public func close(): Unit {
        rw.writeLock.lock()
        try {
            if (!handle.isNull()) {
                unsafe { RUNTIME.api.releaseRunOptions(handle) }
                handle = CPointer<Unit>()
            }
        } finally {
            rw.writeLock.unlock()
        }
    }

    // create 创建默认的推理选项。
    // 可能经 wrapErr 抛出 OrtException。
    public static func create(): RunOptions {
        RUNTIME.checkInit()
        let handle = try {
            callOutHandle({p => unsafe { RUNTIME.api.createRunOptions(p) }})
        } catch (e: Exception) {
            throw wrapErr("create run options", e)
        }
        return RunOptions(handle)
    }
}

// newRunOptions 创建默认的推理选项。
// 可能经 wrapErr 抛出 OrtException。
public func newRunOptions(): RunOptions {
    return RunOptions.create()
}
