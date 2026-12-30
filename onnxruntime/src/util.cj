package onnxruntime

// 输出参数辅助函数：用栈上数组承接 C API 的 out 参数，返回读取的值。
// 所有函数在 C API 返回错误状态时抛出 OrtException。

// callOutHandle 调用带单个 OrtXxx** 输出参数的 C 函数，返回句柄。
func callOutHandle(f: (CPointer<CPointer<Unit>>) -> CPointer<Unit>): CPointer<Unit> {
    let out = Array<CPointer<Unit>>(1, repeat: CPointer<Unit>())
    unsafe {
        let h = acquireArrayRawData(out)
        try {
            checkStatus(f(h.pointer))
        } finally {
            releaseArrayRawData(h)
        }
    }
    return out[0]
}

// callOutSizeT 调用带单个 size_t* 输出参数的 C 函数。
func callOutSizeT(f: (CPointer<UIntNative>) -> CPointer<Unit>): UIntNative {
    let out = Array<UIntNative>(1, repeat: 0)
    unsafe {
        let h = acquireArrayRawData(out)
        try {
            checkStatus(f(h.pointer))
        } finally {
            releaseArrayRawData(h)
        }
    }
    return out[0]
}

// callOutInt32 调用带单个 int* 输出参数的 C 函数。
func callOutInt32(f: (CPointer<Int32>) -> CPointer<Unit>): Int32 {
    let out = Array<Int32>(1, repeat: 0)
    unsafe {
        let h = acquireArrayRawData(out)
        try {
            checkStatus(f(h.pointer))
        } finally {
            releaseArrayRawData(h)
        }
    }
    return out[0]
}

// callOutInt64 调用带单个 int64_t* 输出参数的 C 函数。
func callOutInt64(f: (CPointer<Int64>) -> CPointer<Unit>): Int64 {
    let out = Array<Int64>(1, repeat: 0)
    unsafe {
        let h = acquireArrayRawData(out)
        try {
            checkStatus(f(h.pointer))
        } finally {
            releaseArrayRawData(h)
        }
    }
    return out[0]
}

// callOutCString 调用带单个 char** 输出参数的 C 函数，返回 C 字符串指针。
func callOutCString(f: (CPointer<CPointer<UInt8>>) -> CPointer<Unit>): CPointer<UInt8> {
    let out = Array<CPointer<UInt8>>(1, repeat: CPointer<UInt8>())
    unsafe {
        let h = acquireArrayRawData(out)
        try {
            checkStatus(f(h.pointer))
        } finally {
            releaseArrayRawData(h)
        }
    }
    return out[0]
}

// withCString 在 C 调用期间持有 NUL 结尾的字符串参数，调用后释放。
// f 内部若调用 foreign 函数或 CFunc，须自行位于 unsafe 上下文中。
func withCString<T>(s: String, f: (CPointer<UInt8>) -> T): T {
    unsafe {
        let cs = LibC.mallocCString(s)
        try {
            return f(cs.getChars())
        } finally {
            LibC.free(cs)
        }
    }
}

// checkStatusWrapped 校验状态并在失败时以上下文包装异常。
// 失败时抛出 OrtException（或经 wrapErr 包装）。
func checkStatusWrapped(status: CPointer<Unit>, context: String): Unit {
    try {
        checkStatus(status)
    } catch (e: Exception) {
        throw wrapErr(context, e)
    }
}

// defaultAllocator 返回 ORT 的默认分配器。
func defaultAllocator(): CPointer<Unit> {
    return callOutHandle({p => unsafe { RUNTIME.api.getAllocatorWithDefaultOptions(p) }})
}

// releaseValueIfNotNull 释放非空 OrtValue 句柄。
func releaseValueIfNotNull(value: CPointer<Unit>): Unit {
    if (!value.isNull()) {
        unsafe { RUNTIME.api.releaseValue(value) }
    }
}

// releaseStatusIfNotNull 释放非空 OrtStatus，忽略其错误码。
func releaseStatusIfNotNull(st: CPointer<Unit>): Unit {
    if (!st.isNull()) {
        unsafe { RUNTIME.api.releaseStatus(st) }
    }
}

// freeAllocated 释放 ORT 分配器返回的内存。分配器释放返回错误时负责释放状态对象。
func freeAllocated(alloc: CPointer<Unit>, p: CPointer<Unit>): Unit {
    unsafe { releaseStatusIfNotNull(RUNTIME.api.allocatorFree(alloc, p)) }
}

// freeProviders 释放 GetAvailableProviders 返回的数组。
func freeProviders(p: CPointer<CPointer<UInt8>>, count: Int32): Unit {
    unsafe { releaseStatusIfNotNull(RUNTIME.api.releaseAvailableProviders(p, count)) }
}

// bytesToCString 按 NUL 截断字节数组并转为 String。
func bytesToCString(buf: Array<UInt8>): String {
    var n = 0
    while (n < buf.size && buf[n] != 0) {
        n++
    }
    let seg = Array<UInt8>(n, repeat: 0)
    for (i in 0..n) {
        seg[i] = buf[i]
    }
    return String.fromUtf8(seg)
}
