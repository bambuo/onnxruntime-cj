package onnxruntime

import std.sync.ReadWriteLock
import std.collection.{ArrayList, HashMap}

// IOInfo 描述模型的一个输入或输出。
public class IOInfo {
    public let name: String
    public let dataType: TensorElementDataType
    public let shape: Array<Int64> // 动态维度用 -1 表示

    init(name: String, dataType: TensorElementDataType, shape: Array<Int64>) {
        this.name = name
        this.dataType = dataType
        this.shape = shape
    }
}

// RunCall 保存一次推理调用所需的原生指针数组。
class RunCall {
    let inputNames: Array<CPointer<UInt8>>
    let inputValues: Array<CPointer<Unit>>
    let outputNames: Array<CPointer<UInt8>>
    let outputValues: Array<CPointer<Unit>>

    init(nInputs: Int64, nOutputs: Int64) {
        inputNames = Array<CPointer<UInt8>>(nInputs, repeat: CPointer<UInt8>())
        inputValues = Array<CPointer<Unit>>(nInputs, repeat: CPointer<Unit>())
        outputNames = Array<CPointer<UInt8>>(nOutputs, repeat: CPointer<UInt8>())
        outputValues = Array<CPointer<Unit>>(nOutputs, repeat: CPointer<Unit>())
    }
}

// Session 封装一个 ORT 推理会话，支持多个线程并发调用 run。
public class Session <: Resource {
    let rw = ReadWriteLock()
    var handle: CPointer<Unit>
    var inputsInfo: Array<IOInfo>
    var outputsInfo: Array<IOInfo>
    var bindings: Int64 = 0
    var initializers: Array<Tensor>
    var modelBytes: ?Array<UInt8>
    var closed: Bool = false

    init(handle: CPointer<Unit>, inputsInfo: Array<IOInfo>, outputsInfo: Array<IOInfo>, initializers: Array<Tensor>,
        modelBytes: ?Array<UInt8>) {
        this.handle = handle
        this.inputsInfo = inputsInfo
        this.outputsInfo = outputsInfo
        this.initializers = initializers
        this.modelBytes = modelBytes
    }

    // ── 工厂方法 ──────────────────────────────────────────────

    // open 从 ONNX 模型文件创建会话。opts 为 None 时使用默认选项。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public static func open(modelPath: String, opts: ?SessionOptions): Session {
        RUNTIME.rw.readLock.lock()
        try {
            RUNTIME.checkInit()
            return withOptions(
                opts,
                {
                    options =>
                        let (handle, inits) = createHandle(modelPath, options)
                        return finalize(handle, inits, None)
                }
            )
        } finally {
            RUNTIME.rw.readLock.unlock()
        }
    }

    // fromBytes 从内存中的模型数据创建会话。opts 为 None 时使用默认选项。
    // 启用直接访问模型字节（session.use_ort_model_bytes_directly=1）后，
    // 模型数据由会话持有引用，直至会话及其绑定全部关闭。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public static func fromBytes(model: Array<UInt8>, opts: ?SessionOptions): Session {
        RUNTIME.rw.readLock.lock()
        try {
            RUNTIME.checkInit()
            if (model.size == 0) {
                throw OrtException(ERROR_CODE_INVALID_ARGUMENT, "ort: create session: empty model data")
            }
            return withOptions(
                opts,
                {
                    options =>
                        let (handle, inits, useDirect) = createHandleFromBytes(model, options)
                        let keep: ?Array<UInt8> = if (useDirect) {
                            Some(model)
                        } else {
                            None
                        }
                        return finalize(handle, inits, keep)
                }
            )
        } finally {
            RUNTIME.rw.readLock.unlock()
        }
    }

    // withOptions 在给定或新建的默认选项上执行 f；若选项由本函数创建，结束后关闭。
    static func withOptions<T>(opts: ?SessionOptions, f: (SessionOptions) -> T): T {
        if (let Some(o) <- opts) {
            return f(o)
        }
        let options = newSessionOptions()
        try {
            return f(options)
        } finally {
            options.close()
        }
    }

    // createHandle 从模型文件创建原生会话并返回句柄与选项中的初始化值引用。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    static func createHandle(modelPath: String, options: SessionOptions): (CPointer<Unit>, Array<Tensor>) {
        rejectNUL(modelPath, "path")
        options.lockUsable("create session")
        try {
            let handle = unsafe {
                let out = Array<CPointer<Unit>>(1, repeat: CPointer<Unit>())
                let cs = LibC.mallocCString(modelPath)
                let oh = acquireArrayRawData(out)
                var status: CPointer<Unit> = CPointer<Unit>()
                try {
                    status = RUNTIME.api.createSession(RUNTIME.envHandle, cs.getChars(), options.handle, oh.pointer)
                } finally {
                    LibC.free(cs)
                    releaseArrayRawData(oh)
                }
                try {
                    checkStatus(status)
                } catch (e: Exception) {
                    throw wrapErr("create session", e)
                }
                out[0]
            }
            return (handle, options.initializers.clone())
        } finally {
            options.unlock()
        }
    }

    // createHandleFromBytes 从内存模型创建原生会话，返回句柄、初始化值引用及是否直接引用模型字节。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    static func createHandleFromBytes(model: Array<UInt8>, options: SessionOptions): (CPointer<Unit>, Array<Tensor>, 
        Bool) {
        options.lockUsable("create session from bytes")
        try {
            let handle = unsafe {
                let out = Array<CPointer<Unit>>(1, repeat: CPointer<Unit>())
                let oh = acquireArrayRawData(out)
                let mh = acquireArrayRawData(model)
                var status: CPointer<Unit> = CPointer<Unit>()
                try {
                    status = RUNTIME
                        .api
                        .createSessionFromArray(RUNTIME.envHandle, CPointer<Unit>(mh.pointer), // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
                            UIntNative(model.size),
                            options.handle, oh.pointer)
                } finally {
                    releaseArrayRawData(oh)
                    releaseArrayRawData(mh)
                }
                try {
                    checkStatus(status)
                } catch (e: Exception) {
                    throw wrapErr("create session from bytes", e)
                }
                out[0]
            }
            return (handle, options.initializers.clone(), options.useModelBytes)
        } finally {
            options.unlock()
        }
    }

    // finalize 读取模型输入输出元数据并构造 Session。
    // Session 接管资源前若读取元数据失败，先释放原生句柄。
    static func finalize(handle: CPointer<Unit>, initializers: Array<Tensor>, modelBytes: ?Array<UInt8>): Session {
        var ins: Array<IOInfo> = []
        var outs: Array<IOInfo> = []
        try {
            ins = introspectIO(handle, true)
            outs = introspectIO(handle, false)
        } catch (e: Exception) {
            unsafe { RUNTIME.api.releaseSession(handle) }
            throw e
        }
        RUNTIME.addSession()
        return Session(handle, ins, outs, initializers, modelBytes)
    }

    // introspectIO 读取会话输入或输出的名称、元素类型与形状。
    // 可能经 wrapErr 抛出 OrtException。
    static func introspectIO(handle: CPointer<Unit>, isInput: Bool): Array<IOInfo> {
        let n = Int64(ioCount(handle, isInput))
        let list = ArrayList<IOInfo>()
        for (i in 0..n) {
            let allocator = try {
                defaultAllocator()
            } catch (e: Exception) {
                throw wrapErr("get allocator", e)
            }
            let name = readIOName(handle, i, allocator, isInput)
            let (dtype, shape) = readIOTypeMeta(handle, i, isInput)
            list.add(IOInfo(name, dtype, shape))
        }
        return list.toArray()
    }

    // ioCount 返回会话输入或输出的数量。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    static func ioCount(handle: CPointer<Unit>, isInput: Bool): UIntNative {
        try {
            if (isInput) {
                return callOutSizeT({p => unsafe { RUNTIME.api.sessionGetInputCount(handle, p) }})
            }
            return callOutSizeT({p => unsafe { RUNTIME.api.sessionGetOutputCount(handle, p) }})
        } catch (e: Exception) {
            throw wrapErr("get io count", e)
        }
    }

    // readIOName 读取第 index 个输入或输出的名称。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    static func readIOName(handle: CPointer<Unit>, index: Int64, allocator: CPointer<Unit>, isInput: Bool): String {
        try {
            let cName = if (isInput) {
                callOutCString({p => unsafe { RUNTIME.api.sessionGetInputName(handle, UIntNative(index), allocator, p) }})
            } else {
                callOutCString({p => unsafe { RUNTIME.api.sessionGetOutputName(handle, UIntNative(index), allocator, p) }})
            }
            let name = cStringToSj(cName)
            freeAllocated(allocator, CPointer<Unit>(cName)) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
            return name
        } catch (e: Exception) {
            throw wrapErr("get io name", e)
        }
    }

    // readIOTypeMeta 读取第 index 个输入或输出的元素类型与形状；非张量类型返回 Undefined 与空形状。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    static func readIOTypeMeta(handle: CPointer<Unit>, index: Int64, isInput: Bool): (TensorElementDataType, Array<Int64>) {
        let typeInfo = try {
            if (isInput) {
                callOutHandle({p => unsafe { RUNTIME.api.sessionGetInputTypeInfo(handle, UIntNative(index), p) }})
            } else {
                callOutHandle({p => unsafe { RUNTIME.api.sessionGetOutputTypeInfo(handle, UIntNative(index), p) }})
            }
        } catch (e: Exception) {
            throw wrapErr("get io type info", e)
        }
        try {
            let onnxType = try {
                callOutInt32({p => unsafe { RUNTIME.api.getOnnxTypeFromTypeInfo(typeInfo, p) }})
            } catch (e: Exception) {
                throw wrapErr("get onnx type", e)
            }
            if (onnxType == ONNX_TYPE_TENSOR) {
                let tensorInfo = try {
                    callOutHandle({p => unsafe { RUNTIME.api.castTypeInfoToTensorInfo(typeInfo, p) }})
                } catch (e: Exception) {
                    throw wrapErr("cast to tensor info", e)
                }
                // tensorInfo 由 typeInfo 持有，不单独释放。
                return Tensor.readTypeAndShape(tensorInfo)
            }
            return (TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, [])
        } finally {
            unsafe { RUNTIME.api.releaseTypeInfo(typeInfo) }
        }
    }

    // copyIOInfo 复制输入输出元数据（形状数组做深拷贝）。
    static func copyIOInfo(infos: Array<IOInfo>): Array<IOInfo> {
        return Array<IOInfo>(infos.size, {i => IOInfo(infos[i].name, infos[i].dataType, copyShape(infos[i].shape))})
    }

    // ── 公开查询与推理 ──────────────────────────────────────

    // inputs 返回模型所有输入的元数据。
    public func inputs(): Array<IOInfo> {
        return Session.copyIOInfo(inputsInfo)
    }

    // outputs 返回模型所有输出的元数据。
    public func outputs(): Array<IOInfo> {
        return Session.copyIOInfo(outputsInfo)
    }

    // run 执行推理。inputs 将输入名映射到张量，outputNames 指定要获取的输出；
    // None 时返回全部输出张量。调用方须关闭返回的张量。
    //
    // 同一个会话支持并发调用 run。
    public func run(inputs: HashMap<String, Tensor>): HashMap<String, Tensor> {
        return run(inputs, None)
    }

    // run 执行推理，显式指定输出名列表。
    // 失败时抛出 OrtException。
    public func run(inputs: HashMap<String, Tensor>, outputNames: ?Array<String>): HashMap<String, Tensor> {
        rw.readLock.lock()
        try {
            if (closed || handle.isNull()) {
                throw OrtException(ERROR_CODE_FAIL, "ort: run: session is closed")
            }
            return runInner(inputs, outputNames, None)
        } finally {
            rw.readLock.unlock()
        }
    }

    // runWithOptions 使用调用方提供的推理选项执行推理。
    public func runWithOptions(opts: RunOptions, inputs: HashMap<String, Tensor>): HashMap<String, Tensor> {
        return runWithOptions(opts, inputs, None)
    }

    // runWithOptions 使用调用方提供的推理选项执行推理，显式指定输出名列表。
    // 失败时抛出 OrtException。
    public func runWithOptions(opts: RunOptions, inputs: HashMap<String, Tensor>, outputNames: ?Array<String>): HashMap<String,
        Tensor> {
        rw.readLock.lock()
        try {
            if (closed || handle.isNull()) {
                throw OrtException(ERROR_CODE_FAIL, "ort: run: session is closed")
            }
            return runInner(inputs, outputNames, Some(opts))
        } finally {
            rw.readLock.unlock()
        }
    }

    // resolveOutputNames 解析本次推理的输出名列表；None 表示使用模型全部输出。
    func resolveOutputNames(outputNamesArg: ?Array<String>): Array<String> {
        if (let Some(names) <- outputNamesArg) {
            return names.clone()
        }
        let arr = Array<String>(outputsInfo.size, repeat: "")
        for (i in 0..outputsInfo.size) {
            arr[i] = outputsInfo[i].name
        }
        return arr
    }

    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func runInner(inputs: HashMap<String, Tensor>, outputNamesArg: ?Array<String>, opts: ?RunOptions): HashMap<String,
        Tensor> {
        let outputNames = resolveOutputNames(outputNamesArg)
        if (outputNames.size == 0) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT, "ort: run: no output names specified")
        }
        let inTokens = ArrayList<CString>()
        let outTokens = ArrayList<CString>()
        var optsLocked = false
        try {
            let call = RunCall(inputs.size, outputNames.size)
            prepareRunInputs(inputs, call, inTokens)
            prepareRunOutputs(outputNames, call, outTokens)
            if (let Some(o) <- opts) {
                o.lockUsable("run")
                optsLocked = true
                checkRunStatus(invokeRun(o.handle, call), call.outputValues)
            } else {
                checkRunStatus(invokeRun(CPointer<Unit>(), call), call.outputValues)
            }
            return wrapRunOutputs(outputNames, call.outputValues, inputs)
        } finally {
            freeTokens(inTokens)
            freeTokens(outTokens)
            if (optsLocked) {
                if (let Some(o) <- opts) {
                    o.unlock()
                }
            }
        }
    }

    // prepareRunInputs 校验输入张量并把输入名/值填入 C 数组。
    // 失败时抛出 OrtException。
    func prepareRunInputs(inputs: HashMap<String, Tensor>, call: RunCall, inTokens: ArrayList<CString>): Unit {
        for ((name, tensor) in inputs) {
            rejectNUL(name, "run input name")
            if (tensor.value.isNull() || tensor.closed) {
                throw OrtException(ERROR_CODE_FAIL, "ort: run: input " + name + ": tensor is nil or closed")
            }
            let cs = unsafe { LibC.mallocCString(name) }
            inTokens.add(cs)
            call.inputNames[inTokens.size - 1] = cs.getChars()
            call.inputValues[inTokens.size - 1] = tensor.value
        }
    }

    // prepareRunOutputs 校验输出名并把输出名填入 C 数组。
    // 失败时抛出 OrtException。
    func prepareRunOutputs(outputNames: Array<String>, call: RunCall, outTokens: ArrayList<CString>): Unit {
        for (i in 0..outputNames.size) {
            let name = outputNames[i]
            rejectNUL(name, "run output name")
            for (j in 0..i) {
                if (outputNames[j] == name) {
                    throw OrtException(ERROR_CODE_INVALID_ARGUMENT, "ort: run: duplicate output name " + name)
                }
            }
            let cs = unsafe { LibC.mallocCString(name) }
            outTokens.add(cs)
            call.outputNames[i] = cs.getChars()
        }
    }

    // invokeRun 调用 OrtApi.Run 并返回状态对象。
    func invokeRun(runOptsHandle: CPointer<Unit>, call: RunCall): CPointer<Unit> {
        unsafe {
            let outNamesH = acquireArrayRawData(call.outputNames)
            let outValsH = acquireArrayRawData(call.outputValues)
            try {
                if (call.inputNames.size > 0) {
                    let inNamesH = acquireArrayRawData(call.inputNames)
                    let inValsH = acquireArrayRawData(call.inputValues)
                    try {
                        return RUNTIME
                            .api
                            .run(handle, runOptsHandle, inNamesH.pointer, inValsH.pointer,
                                UIntNative(call.inputNames.size), outNamesH.pointer, UIntNative(call.outputNames.size),
                                outValsH.pointer)
                    } finally {
                        releaseArrayRawData(inNamesH)
                        releaseArrayRawData(inValsH)
                    }
                }
                return RUNTIME
                    .api
                    .run(handle, runOptsHandle, CPointer<CPointer<UInt8>>(), CPointer<CPointer<Unit>>(), 0,
                        outNamesH.pointer, UIntNative(call.outputNames.size), outValsH.pointer)
            } finally {
                releaseArrayRawData(outNamesH)
                releaseArrayRawData(outValsH)
            }
        }
    }

    // releaseOutputValues 释放 OrtApi.Run 失败时留下的非空输出值。
    func releaseOutputValues(values: Array<CPointer<Unit>>): Unit {
        for (i in 0..values.size) {
            if (!values[i].isNull()) {
                unsafe { RUNTIME.api.releaseValue(values[i]) }
            }
        }
    }

    // checkRunStatus 校验 OrtApi.Run 返回状态；失败时释放输出值并包装错误。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func checkRunStatus(status: CPointer<Unit>, outputValues: Array<CPointer<Unit>>): Unit {
        try {
            checkStatus(status)
        } catch (e: Exception) {
            releaseOutputValues(outputValues)
            throw wrapErr("run", e)
        }
    }

    // wrapRunOutputs 把推理输出包装为 Tensor 映射，并保留模型/初始化值/输入引用。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    func wrapRunOutputs(outputNames: Array<String>, outputValuesC: Array<CPointer<Unit>>, inputs: HashMap<String, Tensor>): HashMap<String,
        Tensor> {
        let keepTensors = ArrayList<Tensor>()
        for (t0 in initializers) {
            keepTensors.add(t0)
        }
        for ((_, inTensor) in inputs) {
            keepTensors.add(inTensor)
        }
        let result = HashMap<String, Tensor>()
        for (i in 0..outputNames.size) {
            let name = outputNames[i]
            let t = try {
                Tensor.wrap(outputValuesC[i])
            } catch (e: Exception) {
                releaseOutputValues(outputValuesC)
                for ((_, existing) in result) {
                    existing.close()
                }
                throw wrapErr("wrap output " + name, e)
            }
            if (let Some(mb) <- modelBytes) {
                t.keepAliveBytes = Some(mb)
            }
            t.keepAliveTensors = keepTensors.toArray()
            result.add(name, t)
        }
        return result
    }

    // endProfiling 结束性能分析并返回分析文件的路径。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public func endProfiling(): String {
        rw.readLock.lock()
        try {
            if (closed || handle.isNull()) {
                throw OrtException(ERROR_CODE_FAIL, "ort: end profiling: session is closed")
            }
            let allocator = try {
                defaultAllocator()
            } catch (e: Exception) {
                throw wrapErr("get allocator", e)
            }
            let cPath = try {
                callOutCString({p => unsafe { RUNTIME.api.sessionEndProfiling(handle, allocator, p) }})
            } catch (e: Exception) {
                throw wrapErr("end profiling", e)
            }
            let path = cStringToSj(cPath)
            freeAllocated(allocator, CPointer<Unit>(cPath)) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
            return path
        } finally {
            rw.readLock.unlock()
        }
    }

    // isClosed 报告会话是否已关闭。
    public func isClosed(): Bool {
        return closed || handle.isNull()
    }

    // close 关闭会话并等待正在执行的 run 调用结束，可重复调用。
    public func close(): Unit {
        rw.writeLock.lock()
        try {
            if (closed || handle.isNull()) {
                return
            }
            closed = true
            releaseIfUnused()
        } finally {
            rw.writeLock.unlock()
        }
    }

    // releaseIfUnused 须持有写锁。会话关闭后即停止接受新调用，
    // 仍存活的 I/O 绑定会保留原生会话句柄，以便完成清理。
    func releaseIfUnused(): Unit {
        if (closed && bindings == 0 && !handle.isNull()) {
            unsafe { RUNTIME.api.releaseSession(handle) }
            handle = CPointer<Unit>()
            initializers = []
            modelBytes = None
            RUNTIME.removeSession()
        }
    }

    // modelMetadata 返回会话的模型元数据。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public func modelMetadata(): ModelMetadata {
        rw.readLock.lock()
        try {
            if (closed || handle.isNull()) {
                throw OrtException(ERROR_CODE_FAIL, "ort: model metadata: session is closed")
            }
            let meta = try {
                callOutHandle({p => unsafe { RUNTIME.api.sessionGetModelMetadata(handle, p) }})
            } catch (e: Exception) {
                throw wrapErr("model metadata", e)
            }
            return ModelMetadata(meta)
        } finally {
            rw.readLock.unlock()
        }
    }
}

// newSession 从 ONNX 模型文件创建会话。opts 为 None 时使用默认选项。
// 可能经 wrapErr 抛出 OrtException。
public func newSession(modelPath: String, opts: ?SessionOptions): Session {
    return Session.open(modelPath, opts)
}

// newSessionFromBytes 从内存中的模型数据创建会话。opts 为 None 时使用默认选项。
// 启用直接访问模型字节（session.use_ort_model_bytes_directly=1）后，
// 模型数据由会话持有引用，直至会话及其绑定全部关闭。
// 失败时抛出 OrtException（或经 wrapErr 包装）。
public func newSessionFromBytes(model: Array<UInt8>, opts: ?SessionOptions): Session {
    return Session.fromBytes(model, opts)
}
