package onnxruntime

import std.sync.Mutex
import std.collection.{ArrayList, HashMap}

// MemoryInfo 封装 OrtMemoryInfo。
public class MemoryInfo <: Resource {
    let mu = Mutex()
    var handle: CPointer<Unit>

    init(handle: CPointer<Unit>) {
        this.handle = handle
    }

    // 失败时抛出 OrtException。
    func lockUsable(): Unit {
        mu.lock()
        if (handle.isNull()) {
            mu.unlock()
            throw OrtException(ERROR_CODE_FAIL, "ort: memory info is nil or closed")
        }
    }

    func unlock(): Unit {
        mu.unlock()
    }

    // isClosed 报告内存信息是否已关闭。
    public func isClosed(): Bool {
        return handle.isNull()
    }

    // close 释放内存信息，可重复调用。
    public func close(): Unit {
        mu.lock()
        try {
            if (!handle.isNull()) {
                unsafe { RUNTIME.api.releaseMemoryInfo(handle) }
                handle = CPointer<Unit>()
            }
        } finally {
            mu.unlock()
        }
    }

    // cpu 创建 CPU 默认内存信息。
    // 可能经 wrapErr 抛出 OrtException。
    public static func cpu(): MemoryInfo {
        RUNTIME.checkInit()
        let info = try {
            callOutHandle(
                {p => unsafe { RUNTIME.api.createCpuMemoryInfo(ORT_DEVICE_ALLOCATOR, ORT_MEM_TYPE_DEFAULT, p) }})
        } catch (e: Exception) {
            throw wrapErr("create cpu memory info", e)
        }
        return MemoryInfo(info)
    }

    // create 创建指定名称与类型的内存信息。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public static func create(name: String, allocatorType: AllocatorType, id: Int64, memType: MemType): MemoryInfo {
        RUNTIME.checkInit()
        if (id < Int64(Int32.Min) || id > Int64(Int32.Max)) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: create memory info: device id " + id.toString() + " does not fit in C int")
        }
        rejectNUL(name, "memory info name")
        let info = try {
            withCString(name, {
                cName => callOutHandle({
                    p => unsafe {
                        RUNTIME.api.createMemoryInfo(cName, allocatorType, Int32(id), memType, p)
                    }
                })
            })
        } catch (e: Exception) {
            throw wrapErr("create memory info", e)
        }
        return MemoryInfo(info)
    }
}

// newCPUMemoryInfo 创建 CPU 默认内存信息。
// 可能经 wrapErr 抛出 OrtException。
public func newCPUMemoryInfo(): MemoryInfo {
    return MemoryInfo.cpu()
}

// newMemoryInfo 创建指定名称与类型的内存信息。
// 失败时抛出 OrtException（或经 wrapErr 包装）。
public func newMemoryInfo(name: String, allocatorType: AllocatorType, id: Int64, memType: MemType): MemoryInfo {
    return MemoryInfo.create(name, allocatorType, id, memType)
}

// IOBinding 绑定会话的输入输出张量，支持在设备上直接执行推理。
public class IOBinding <: Resource {
    let mu = Mutex()
    var handle: CPointer<Unit>
    var session: ?Session
    var inputs: HashMap<String, Array<Tensor>>
    var outputs: HashMap<String, Array<Tensor>>

    init(handle: CPointer<Unit>, session: Session) {
        this.handle = handle
        this.session = Some(session)
        this.inputs = HashMap<String, Array<Tensor>>()
        this.outputs = HashMap<String, Array<Tensor>>()
    }

    // create 为给定会话创建 I/O 绑定；对外入口为 newIOBinding。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public static func create(session: Session): IOBinding {
        RUNTIME.checkInit()
        session.rw.writeLock.lock()
        try {
            if (session.closed || session.handle.isNull()) {
                throw OrtException(ERROR_CODE_FAIL, "ort: create io binding: session is closed")
            }
            let binding = try {
                callOutHandle({p => unsafe { RUNTIME.api.createIoBinding(session.handle, p) }})
            } catch (e: Exception) {
                throw wrapErr("create io binding", e)
            }
            session.bindings++
            return IOBinding(binding, session)
        } finally {
            session.rw.writeLock.unlock()
        }
    }

    // lockSession 持有绑定锁和会话读锁，并检查两者是否仍可用。
    // 通过绑定发起 C 调用期间须保持加锁，防止 Session.close 并发关闭会话。
    // 失败时抛出 OrtException。
    func lockSession(op: String): Session {
        mu.lock()
        if (handle.isNull()) {
            mu.unlock()
            throw OrtException(ERROR_CODE_FAIL, "ort: " + op + ": io binding is closed")
        }
        if (let Some(s) <- session) {
            s.rw.readLock.lock()
            if (s.closed || s.handle.isNull()) {
                s.rw.readLock.unlock()
                mu.unlock()
                throw OrtException(ERROR_CODE_FAIL, "ort: " + op + ": session is closed")
            }
            return s
        }
        mu.unlock()
        throw OrtException(ERROR_CODE_FAIL, "ort: " + op + ": io binding is closed")
    }

    func unlockSession(s: Session): Unit {
        s.rw.readLock.unlock()
        mu.unlock()
    }

    func tryLockSession(op: String): ?Session {
        try {
            return Some(lockSession(op))
        } catch (e: Exception) {
            return None
        }
    }

    // withLockedSession 持有绑定锁和会话读锁执行 f，结束后释放。
    func withLockedSession<T>(op: String, f: (Session) -> T): T {
        let locked = lockSession(op)
        try {
            return f(locked)
        } finally {
            unlockSession(locked)
        }
    }

    // bindInput 将指定输入名绑定到张量。
    // 可能经 wrapErr 抛出 OrtException。
    public func bindInput(name: String, value: Tensor): Unit {
        rejectNUL(name, "binding input name")
        withLockedSession(
            "bind input",
            {
                _ =>
                    value.checkUsable("bind input")
                    try {
                        checkStatus(withCString(name, {
                            cName => unsafe { RUNTIME.api.bindInput(handle, cName, value.value) }
                        }))
                    } catch (e: Exception) {
                        throw wrapErr("bind input", e)
                    }
                    inputs.add(name, [value])
            }
        )
    }

    // bindOutput 将指定输出名绑定到张量。
    // 可能经 wrapErr 抛出 OrtException。
    public func bindOutput(name: String, value: Tensor): Unit {
        rejectNUL(name, "binding output name")
        withLockedSession(
            "bind output",
            {
                _ =>
                    value.checkUsable("bind output")
                    try {
                        checkStatus(withCString(name, {
                            cName => unsafe { RUNTIME.api.bindOutput(handle, cName, value.value) }
                        }))
                    } catch (e: Exception) {
                        throw wrapErr("bind output", e)
                    }
                    outputs.add(name, [value])
            }
        )
    }

    // bindOutputToDevice 将指定输出名绑定到设备内存。
    // 可能经 wrapErr 抛出 OrtException。
    public func bindOutputToDevice(name: String, memInfo: MemoryInfo): Unit {
        rejectNUL(name, "binding output name")
        withLockedSession(
            "bind output to device",
            {
                _ =>
                    memInfo.lockUsable()
                    try {
                        try {
                            checkStatus(withCString(name, {
                                cName => unsafe { RUNTIME.api.bindOutputToDevice(handle, cName, memInfo.handle) }
                            }))
                        } catch (e: Exception) {
                            throw wrapErr("bind output to device", e)
                        }
                    } finally {
                        memInfo.unlock()
                    }
                    let _ = outputs.remove(name)
            }
        )
    }

    // run 使用绑定执行推理。
    // 可能经 wrapErr 抛出 OrtException。
    public func run(opts: ?RunOptions): Unit {
        withLockedSession("run with binding", {
            s => if (let Some(o) <- opts) {
                o.lockUsable("run with binding")
                try {
                    runWithHandle(s, o.handle)
                } finally {
                    o.unlock()
                }
            } else {
                runWithHandle(s, CPointer<Unit>())
            }
        })
    }

    // runWithHandle 使用给定推理选项句柄执行绑定推理。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func runWithHandle(s: Session, runOptsHandle: CPointer<Unit>): Unit {
        try {
            checkStatus(unsafe { RUNTIME.api.runWithBinding(s.handle, runOptsHandle, handle) })
        } catch (e: Exception) {
            throw wrapErr("run with binding", e)
        }
    }

    // outputNames 返回已绑定输出的名称。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public func outputNames(): Array<String> {
        withLockedSession(
            "get bound output names",
            {
                _ =>
                    let allocator = try {
                        defaultAllocator()
                    } catch (e: Exception) {
                        throw wrapErr("get allocator", e)
                    }
                    let (buffer, lengthsPtr, count) = queryBoundOutputNames(allocator)
                    try {
                        return decodeBoundOutputNames(buffer, lengthsPtr, count)
                    } finally {
                        freeBoundNames(allocator, buffer, lengthsPtr)
                    }
            }
        )
    }

    // queryBoundOutputNames 调用 C API 获取绑定输出的名称缓冲区、长度数组与数量。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func queryBoundOutputNames(allocator: CPointer<Unit>): (CPointer<UInt8>, CPointer<UIntNative>, UIntNative) {
        let bufferBox = Array<CPointer<UInt8>>(1, repeat: CPointer<UInt8>())
        let lengthsBox = Array<CPointer<UIntNative>>(1, repeat: CPointer<UIntNative>())
        let countBox = Array<UIntNative>(1, repeat: 0)
        unsafe {
            let bh = acquireArrayRawData(bufferBox)
            let lh = acquireArrayRawData(lengthsBox)
            let ch = acquireArrayRawData(countBox)
            var status: CPointer<Unit> = CPointer<Unit>()
            try {
                status = RUNTIME.api.getBoundOutputNames(handle, allocator, bh.pointer, lh.pointer, ch.pointer)
            } finally {
                releaseArrayRawData(bh)
                releaseArrayRawData(lh)
                releaseArrayRawData(ch)
            }
            try {
                checkStatus(status)
            } catch (e: Exception) {
                throw wrapErr("get bound output names", e)
            }
        }
        return (bufferBox[0], lengthsBox[0], countBox[0])
    }

    // decodeBoundOutputNames 按长度数组切分名称缓冲区。
    // 失败时抛出 OrtException。
    func decodeBoundOutputNames(buffer: CPointer<UInt8>, lengthsPtr: CPointer<UIntNative>, count: UIntNative): Array<String> {
        let n = Int64(count)
        if (n == 0) {
            return []
        }
        if (lengthsPtr.isNull()) {
            throw OrtException(ERROR_CODE_FAIL,
                "ort: get bound output names: ORT returned nil lengths for " + n.toString() + " names")
        }
        var totalLen: Int64 = 0
        for (i in 0..n) {
            totalLen += Int64(unsafe { lengthsPtr.read(i) })
        }
        if (totalLen > 0 && buffer.isNull()) {
            throw OrtException(ERROR_CODE_FAIL,
                "ort: get bound output names: ORT returned a nil buffer for " + totalLen.toString() + " bytes")
        }
        let names = Array<String>(n, repeat: "")
        for (i in 0..n) {
            let l = Int64(unsafe { lengthsPtr.read(i) })
            let start = startOffset(lengthsPtr, i) // cjlint-ignore !G.VAR.02 内层循环复用当前段起始偏移
            let seg = Array<UInt8>(l, repeat: 0)
            for (j in 0..l) {
                seg[j] = unsafe { buffer.read(start + j) }
            }
            names[i] = String.fromUtf8(seg)
        }
        return names
    }

    // startOffset 计算第 index 个名称在缓冲区中的起始偏移。
    func startOffset(lengthsPtr: CPointer<UIntNative>, index: Int64): Int64 {
        var total: Int64 = 0
        for (k in 0..index) {
            total += Int64(unsafe { lengthsPtr.read(k) })
        }
        return total
    }

    // freeBoundNames 释放 getBoundOutputNames 返回的原生缓冲区。
    func freeBoundNames(allocator: CPointer<Unit>, buffer: CPointer<UInt8>, lengthsPtr: CPointer<UIntNative>): Unit {
        if (!buffer.isNull()) {
            freeAllocated(allocator, CPointer<Unit>(buffer)) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
        }
        if (!lengthsPtr.isNull()) {
            freeAllocated(allocator, CPointer<Unit>(lengthsPtr)) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
        }
    }

    // outputValues 返回已绑定的输出值。调用方须关闭返回的张量。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public func outputValues(): Array<Tensor> {
        withLockedSession(
            "get bound output values",
            {
                s =>
                    let allocator = try {
                        defaultAllocator()
                    } catch (e: Exception) {
                        throw wrapErr("get allocator", e)
                    }
                    let (valuesPtr, count) = queryBoundOutputValues(allocator)
                    try {
                        return wrapBoundOutputs(s, valuesPtr, count)
                    } finally {
                        if (!valuesPtr.isNull()) {
                            freeAllocated(allocator, CPointer<Unit>(valuesPtr)) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
                        }
                    }
            }
        )
    }

    // queryBoundOutputValues 调用 C API 获取绑定输出值的数组与数量。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func queryBoundOutputValues(allocator: CPointer<Unit>): (CPointer<CPointer<Unit>>, UIntNative) {
        let valuesBox = Array<CPointer<CPointer<Unit>>>(1, repeat: CPointer<CPointer<Unit>>())
        let countBox = Array<UIntNative>(1, repeat: 0)
        unsafe {
            let vh = acquireArrayRawData(valuesBox)
            let ch = acquireArrayRawData(countBox)
            var status: CPointer<Unit> = CPointer<Unit>()
            try {
                status = RUNTIME
                    .api
                    .getBoundOutputValues(handle, allocator, CPointer<CPointer<CPointer<Unit>>>(vh.pointer), ch.pointer)
            } finally {
                releaseArrayRawData(vh)
                releaseArrayRawData(ch)
            }
            try {
                checkStatus(status)
            } catch (e: Exception) {
                throw wrapErr("get bound output values", e)
            }
        }
        return (valuesBox[0], countBox[0])
    }

    // wrapBoundOutputs 把原生 OrtValue 数组包装为 Tensor 数组并保留相关引用。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func wrapBoundOutputs(s: Session, valuesPtr: CPointer<CPointer<Unit>>, count: UIntNative): Array<Tensor> {
        let n = Int64(count)
        if (n == 0) {
            return []
        }
        if (valuesPtr.isNull()) {
            throw OrtException(ERROR_CODE_FAIL,
                "ort: get bound output values: ORT returned nil values for count " + n.toString())
        }
        let tensors = ArrayList<Tensor>()
        for (i in 0..n) {
            try {
                let t = Tensor.wrap(unsafe { valuesPtr.read(i) })
                retainOutputBuffers(s, t)
                tensors.add(t)
            } catch (e: Exception) {
                for (j in 0..tensors.size) {
                    tensors[j].close()
                }
                for (j in i..n) {
                    releaseValueIfNotNull(unsafe { valuesPtr.read(j) })
                }
                throw wrapErr("wrap bound output", e)
            }
        }
        return tensors.toArray()
    }

    // retainOutputBuffers 让输出张量持有模型字节、初始化值及已绑定张量的引用。
    func retainOutputBuffers(s: Session, t: Tensor): Unit {
        if (let Some(mb) <- s.modelBytes) {
            t.keepAliveBytes = Some(mb)
        }
        let keepTensors = ArrayList<Tensor>()
        for (it in s.initializers) {
            keepTensors.add(it)
        }
        for ((_, arr) in inputs) {
            for (it in arr) {
                keepTensors.add(it)
            }
        }
        for ((_, arr) in outputs) {
            for (it in arr) {
                keepTensors.add(it)
            }
        }
        t.keepAliveTensors = keepTensors.toArray()
    }

    // clearInputs 解除所有输入绑定。绑定或会话已关闭时直接返回。
    public func clearInputs(): Unit {
        if (let Some(s) <- tryLockSession("clear bound inputs")) {
            try {
                unsafe { RUNTIME.api.clearBoundInputs(handle) }
                inputs = HashMap<String, Array<Tensor>>()
            } finally {
                unlockSession(s)
            }
        }
    }

    // clearOutputs 解除所有输出绑定。绑定或会话已关闭时直接返回。
    public func clearOutputs(): Unit {
        if (let Some(s) <- tryLockSession("clear bound outputs")) {
            try {
                unsafe { RUNTIME.api.clearBoundOutputs(handle) }
                outputs = HashMap<String, Array<Tensor>>()
            } finally {
                unlockSession(s)
            }
        }
    }

    // close 释放 I/O 绑定及其持有的会话引用，可重复调用。
    // isClosed 报告绑定是否已关闭。
    public func isClosed(): Bool {
        return handle.isNull()
    }

    public func close(): Unit {
        mu.lock()
        let alreadyClosed = handle.isNull()
        if (!alreadyClosed) {
            unsafe { RUNTIME.api.releaseIoBinding(handle) }
            handle = CPointer<Unit>()
            inputs = HashMap<String, Array<Tensor>>()
            outputs = HashMap<String, Array<Tensor>>()
        }
        mu.unlock()
        if (!alreadyClosed) {
            releaseSessionReference()
        }
    }

    // releaseSessionReference 释放绑定持有的会话引用并尝试释放会话句柄。
    func releaseSessionReference(): Unit {
        if (let Some(s) <- session) {
            s.rw.writeLock.lock()
            try {
                session = None
                s.bindings--
                s.releaseIfUnused()
            } finally {
                s.rw.writeLock.unlock()
            }
        }
    }
}

// newIOBinding 为给定会话创建 I/O 绑定。
public func newIOBinding(session: Session): IOBinding {
    return IOBinding.create(session)
}
