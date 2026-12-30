package onnxruntime

import std.sync.Mutex
import std.collection.HashMap

// LoggerFunc 接收 ONNX Runtime 的日志事件。
// category 如 "onnxruntime"；logID 为环境或会话的日志标识；
// codeLocation 为产生日志的 C++ 源位置，可能为空。
public type LoggerFunc = (LogLevel, String, String, String, String) -> Unit

// LogRegistry 保存已注册的日志回调，键为传给 ORT 的令牌值。
// 条目一经注册即不撤销：ORT 无法撤销回调，原生侧随时可能携带回调进入跳板。
class LogRegistry {
    let mu = Mutex()
    let entries = HashMap<Int64, LoggerFunc>()
    var nextToken: Int64 = 1

    // register 登记回调并返回不重复的令牌值。
    func register(fn: LoggerFunc): Int64 {
        mu.lock()
        try {
            let id = nextToken
            nextToken++
            entries.add(id, fn)
            return id
        } finally {
            mu.unlock()
        }
    }

    // get 按令牌查找回调；不存在时返回 None。
    func get(token: Int64): ?LoggerFunc {
        mu.lock()
        try {
            return entries.get(token)
        } finally {
            mu.unlock()
        }
    }
}

// 日志回调注册表的全局实例。
let LOG_REGISTRY = LogRegistry()

// logTrampoline 是传给 ORT 的 C 日志回调，由 @C 修饰的仓颉函数提供。
// 它可能从 ONNX Runtime 的内部线程并发调用。
@C
func logTrampoline(param: CPointer<Unit>, severity: Int32, category: CPointer<UInt8>, logId: CPointer<UInt8>, // cjlint-ignore !G.FUN.01 C 回调签名固定 6 个参数
    codeLocation: CPointer<UInt8>, message: CPointer<UInt8>): Unit {
    if (param.isNull()) {
        return
    }
    if (let Some(fn) <- LOG_REGISTRY.get(unsafe { CPointer<Int64>(param).read(0) })) { // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
        let sev: LogLevel = severity
        let cat = cStringToSj(category)
        let lid = cStringToSj(logId)
        let loc = cStringToSj(codeLocation)
        let msg = cStringToSj(message)
        fn(sev, cat, lid, loc, msg)
    }
}
