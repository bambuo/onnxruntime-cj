package onnxruntime

import std.sync.Mutex

// ModelMetadata 封装模型的元数据句柄。
public class ModelMetadata <: Resource {
    let mu = Mutex()
    var handle: CPointer<Unit>

    init(handle: CPointer<Unit>) {
        this.handle = handle
    }

    // 失败时抛出 OrtException。
    func checkUsable(): Unit {
        if (handle.isNull()) {
            throw OrtException(ERROR_CODE_FAIL, "ort: metadata: nil or closed")
        }
    }

    public func producerName(): String {
        return getString("producer name", {
            h, a, p => unsafe { RUNTIME.api.modelMetadataGetProducerName(h, a, p) }
        })
    }

    public func graphName(): String {
        return getString("graph name", {
            h, a, p => unsafe { RUNTIME.api.modelMetadataGetGraphName(h, a, p) }
        })
    }

    public func domain(): String {
        return getString("domain", {
            h, a, p => unsafe { RUNTIME.api.modelMetadataGetDomain(h, a, p) }
        })
    }

    public func description(): String {
        return getString("description", {
            h, a, p => unsafe { RUNTIME.api.modelMetadataGetDescription(h, a, p) }
        })
    }

    public func graphDescription(): String {
        return getString("graph description", {
            h, a, p => unsafe { RUNTIME.api.modelMetadataGetGraphDescription(h, a, p) }
        })
    }

    // 可能经 wrapErr 抛出 OrtException。
    public func version(): Int64 {
        mu.lock()
        try {
            checkUsable()
            try {
                return callOutInt64({p => unsafe { RUNTIME.api.modelMetadataGetVersion(handle, p) }})
            } catch (e: Exception) {
                throw wrapErr("metadata version", e)
            }
        } finally {
            mu.unlock()
        }
    }

    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public func customMetadataKeys(): Array<String> {
        mu.lock()
        try {
            checkUsable()
            let allocator = try {
                defaultAllocator()
            } catch (e: Exception) {
                throw wrapErr("metadata custom keys", e)
            }
            let (cKeys, count) = queryCustomMetadataKeys(allocator)
            return decodeCustomMetadataKeys(allocator, cKeys, count)
        } finally {
            mu.unlock()
        }
    }

    // queryCustomMetadataKeys 调用 C API 获取自定义元数据键数组。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func queryCustomMetadataKeys(allocator: CPointer<Unit>): (CPointer<CPointer<UInt8>>, Int64) {
        let keysBox = Array<CPointer<CPointer<UInt8>>>(1, repeat: CPointer<CPointer<UInt8>>())
        let countBox = Array<Int64>(1, repeat: 0)
        unsafe {
            let kh = acquireArrayRawData(keysBox)
            let ch = acquireArrayRawData(countBox)
            var status: CPointer<Unit> = CPointer<Unit>()
            try {
                status = RUNTIME.api.modelMetadataGetCustomMetadataMapKeys(handle, allocator, kh.pointer, ch.pointer)
            } finally {
                releaseArrayRawData(kh)
                releaseArrayRawData(ch)
            }
            try {
                checkStatus(status)
            } catch (e: Exception) {
                throw wrapErr("metadata custom keys", e)
            }
        }
        return (keysBox[0], countBox[0])
    }

    // decodeCustomMetadataKeys 把 C 字符串键数组转为仓颉数组并释放原生内存。
    // 失败时抛出 OrtException。
    func decodeCustomMetadataKeys(allocator: CPointer<Unit>, cKeys: CPointer<CPointer<UInt8>>, count: Int64): Array<String> {
        if (count <= 0) {
            if (!cKeys.isNull()) {
                freeAllocated(allocator, CPointer<Unit>(cKeys)) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
            }
            return []
        }
        if (cKeys.isNull()) {
            throw OrtException(ERROR_CODE_FAIL,
                "ort: metadata custom keys: ORT returned a nil key array for " + count.toString() + " keys")
        }
        let n = count
        let keys = Array<String>(n, repeat: "")
        unsafe {
            try {
                for (i in 0..n) {
                    let ptr = cKeys.read(i)
                    keys[i] = cStringToSj(ptr)
                    freeAllocated(allocator, CPointer<Unit>(ptr)) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
                }
            } finally {
                freeAllocated(allocator, CPointer<Unit>(cKeys)) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
            }
        }
        return keys
    }

    // 可能经 wrapErr 抛出 OrtException。
    public func lookupCustomMetadata(key: String): String {
        rejectNUL(key, "metadata key")
        mu.lock()
        try {
            checkUsable()
            let allocator = try {
                defaultAllocator()
            } catch (e: Exception) {
                throw wrapErr("metadata lookup", e)
            }
            let cVal = try {
                withCString(key, {
                    cKey => callOutCString(
                        {p => unsafe { RUNTIME.api.modelMetadataLookupCustomMetadataMap(handle, allocator, cKey, p) }})
                })
            } catch (e: Exception) {
                throw wrapErr("metadata lookup", e)
            }
            if (cVal.isNull()) {
                return ""
            }
            let val = cStringToSj(cVal)
            freeAllocated(allocator, CPointer<Unit>(cVal)) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
            return val
        } finally {
            mu.unlock()
        }
    }

    // close 释放元数据句柄，可重复调用。
    // isClosed 报告元数据句柄是否已关闭。
    public func isClosed(): Bool {
        return handle.isNull()
    }

    public func close(): Unit {
        mu.lock()
        try {
            if (!handle.isNull()) {
                unsafe { RUNTIME.api.releaseModelMetadata(handle) }
                handle = CPointer<Unit>()
            }
        } finally {
            mu.unlock()
        }
    }

    // 可能经 wrapErr 抛出 OrtException。
    func getString(context: String, f: (CPointer<Unit>, CPointer<Unit>, CPointer<CPointer<UInt8>>) -> CPointer<Unit>): String {
        mu.lock()
        try {
            checkUsable()
            let allocator = try {
                defaultAllocator()
            } catch (e: Exception) {
                throw wrapErr("metadata " + context, e)
            }
            let cStrBox = Array<CPointer<UInt8>>(1, repeat: CPointer<UInt8>())
            unsafe {
                let bh = acquireArrayRawData(cStrBox)
                var status: CPointer<Unit> = CPointer<Unit>()
                try {
                    status = f(handle, allocator, bh.pointer)
                } finally {
                    releaseArrayRawData(bh)
                }
                try {
                    checkStatus(status)
                } catch (e: Exception) {
                    throw wrapErr("metadata " + context, e)
                }
            }
            let cStr = cStrBox[0]
            if (cStr.isNull()) {
                return ""
            }
            let str = cStringToSj(cStr)
            freeAllocated(allocator, CPointer<Unit>(cStr)) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
            return str
        } finally {
            mu.unlock()
        }
    }
}
