package onnxruntime

import std.collection.{ArrayList, HashMap}

// Tensor 封装持有张量数据的 OrtValue。
// 数值张量创建时把数据复制到由 LibC.malloc 分配、Tensor 持有的缓冲区，
// 并登记为"用户缓冲区"（createTensorWithDataAsOrtValue），因此不要求调用方在
// 张量存续期间保持输入数组不变，也满足 addInitializer 对用户持有缓冲区的要求。
public class Tensor <: Resource {
    let value: CPointer<Unit>
    let dtype: TensorElementDataType
    let shapeData: Array<Int64>
    // ownedBuffer 是本对象持有并在 close 时释放的张量数据缓冲区（由 LibC.malloc 分配），可为空。
    // 该缓冲区由用户持有，满足 addInitializer 对"用户拥有缓冲区"的要求。
    let ownedBuffer: CPointer<Unit>
    var closed: Bool = false
    // 输出张量可能引用模型字节或初始化值的存储，会话关闭后仍需保持其存活。
    var keepAliveBytes: ?Array<UInt8> = None
    var keepAliveTensors: Array<Tensor> = []

    init(value: CPointer<Unit>, dtype: TensorElementDataType, shape: Array<Int64>) {
        this.value = value
        this.dtype = dtype
        this.shapeData = shape
        this.ownedBuffer = CPointer<Unit>()
    }

    init(value: CPointer<Unit>, dtype: TensorElementDataType, shape: Array<Int64>, ownedBuffer: CPointer<Unit>) {
        this.value = value
        this.dtype = dtype
        this.shapeData = shape
        this.ownedBuffer = ownedBuffer
    }

    // checkUsable 检查张量能否传给 C API。op 用于标识出错的操作。
    // 失败时抛出 OrtException。
    func checkUsable(op: String): Unit {
        if (value.isNull() || closed) {
            throw OrtException(ERROR_CODE_FAIL, "ort: " + op + ": tensor is nil or closed")
        }
    }

    // shape 返回张量形状的副本。
    public func shape(): Array<Int64> {
        return copyShape(shapeData)
    }

    // dataType 返回张量元素的数据类型。
    public func dataType(): TensorElementDataType {
        return dtype
    }

    // elementCount 返回元素总数。
    public func elementCount(): Int64 {
        return shapeElementCount(shapeData)
    }

    // valueType 返回底层 OrtValue 的 ONNX 类型。
    public func valueType(): Int32 {
        checkUsable("value type")
        return callOutInt32({p => unsafe { RUNTIME.api.getValueType(value, p) }})
    }

    // isTensor 报告该值是否为张量。
    public func isTensor(): Bool {
        try {
            return valueType() == ONNX_TYPE_TENSOR
        } catch (e: Exception) {
            return false
        }
    }

    // isSequence 报告该值是否为序列。
    public func isSequence(): Bool {
        try {
            return valueType() == ONNX_TYPE_SEQUENCE
        } catch (e: Exception) {
            return false
        }
    }

    // isMap 报告该值是否为映射。
    public func isMap(): Bool {
        try {
            return valueType() == ONNX_TYPE_MAP
        } catch (e: Exception) {
            return false
        }
    }

    // sequenceLen 返回序列的元素个数。
    public func sequenceLen(): Int64 {
        checkUsable("sequence len")
        let count = callOutSizeT({p => unsafe { RUNTIME.api.getValueCount(value, p) }})
        return Int64(count)
    }

    // sequenceAt 返回序列中指定索引的元素。调用方须关闭返回的张量。
    // 失败时抛出 OrtException。
    public func sequenceAt(index: Int64): Tensor {
        checkUsable("sequence at")
        if (index < 0 || index > Int64(Int32.Max)) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: sequence at: index " + index.toString() + " is outside the C int range")
        }
        let allocator = defaultAllocator()
        let out = callOutHandle({p => unsafe { RUNTIME.api.getValue(value, Int32(index), allocator, p) }})
        return Tensor.wrap(out)
    }

    // cpuData 返回 CPU 张量数据的裸指针。
    // 失败时抛出 OrtException。
    func cpuData(): CPointer<Unit> {
        let info = callOutHandle({p => unsafe { RUNTIME.api.getTensorMemoryInfo(value, p) }})
        if (info.isNull()) {
            throw OrtException(ERROR_CODE_FAIL, "ort: tensor: ORT returned null tensor memory info")
        }
        var deviceType: Int32 = 0
        unsafe {
            var box = Array<Int32>(1, repeat: 0)
            let h = acquireArrayRawData(box)
            try {
                RUNTIME.api.memoryInfoGetDeviceType(info, h.pointer)
            } finally {
                releaseArrayRawData(h)
            }
            deviceType = box[0]
        }
        if (deviceType != ORT_MEMORY_DEVICE_CPU) {
            throw OrtException(ERROR_CODE_FAIL,
                "ort: tensor: tensor memory is on device type " + deviceType.toString() + ", CPU memory required")
        }
        let data = callOutHandle({p => unsafe { RUNTIME.api.getTensorMutableData(value, p) }})
        if (data.isNull()) {
            throw OrtException(ERROR_CODE_FAIL, "ort: tensor: ORT returned a null tensor buffer")
        }
        return data
    }

    // bytes 返回 CPU 张量数据的原始字节副本。
    // 失败时抛出 OrtException。
    public func bytes(): Array<UInt8> {
        checkUsable("tensor bytes")
        let es = elemSize(dtype)
        if (es == 0) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: tensor bytes: unsupported element type " + tensorElementDataTypeName(dtype) +
                    " (use stringData for string tensors)")
        }
        let count = shapeElementCount(shapeData)
        if (count == 0) {
            return []
        }
        if (count < 0 || count > Int64.Max / es) {
            throw OrtException(ERROR_CODE_FAIL, "ort: tensor bytes: byte size overflows addressable range")
        }
        let dataPtr = cpuData()
        let typed = CPointer<UInt8>(dataPtr) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
        let nbytes = count * es
        return Array<UInt8>(nbytes, {i => unsafe { typed.read(i) }})
    }

    // isClosed 报告张量是否已关闭。
    public func isClosed(): Bool {
        return closed || value.isNull()
    }

    // tensorData 返回张量数据的类型化副本。T 与张量的元素类型不匹配时抛出异常。
    // 失败时抛出 OrtException。
    public func tensorData<T>(): Array<T> where T <: TensorElement & CType {
        checkUsable("tensor data")
        let expected = T.dtype()
        if (dtype != expected) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: tensor data: type mismatch: tensor is " + tensorElementDataTypeName(dtype) + ", requested " +
                    tensorElementDataTypeName(expected))
        }
        let count = shapeElementCount(shapeData)
        if (count == 0) {
            return []
        }
        if (count < 0 || count > Int64.Max / elemSize(expected)) {
            throw OrtException(ERROR_CODE_FAIL,
                "ort: tensor data: invalid shape or element count exceeds addressable range")
        }
        let dataPtr = cpuData()
        let typed = CPointer<T>(dataPtr) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
        return Array<T>(count, {i => unsafe { typed.read(i) }})
    }

    // stringData 读取字符串张量中的数据。张量不是字符串类型时抛出异常。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public func stringData(): Array<String> {
        checkUsable("string data")
        if (dtype != TENSOR_ELEMENT_DATA_TYPE_STRING) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: string data: tensor is " + tensorElementDataTypeName(dtype) + ", not String")
        }
        let count = shapeElementCount(shapeData)
        if (count < 0 || count > Int64.Max / 8) {
            throw OrtException(ERROR_CODE_FAIL, "ort: string data: element count exceeds addressable range")
        }
        if (count == 0) {
            return []
        }
        let n = count
        let totalLen = Int64(callOutSizeT({p => unsafe { RUNTIME.api.getStringTensorDataLength(value, p) }}))
        if (totalLen == 0) {
            return Array<String>(n, repeat: "")
        }
        let (buf, offsets) = Tensor.readStringContent(value, n, totalLen)
        return Tensor.decodeStringElements(buf, offsets, n, totalLen)
    }

    // createTensor 创建以 data 为数据源的张量，把数据复制到 ORT 管理的存储中。
    // shape 的各维度必须非负，维度乘积必须等于 data.size。
    // 失败时抛出 OrtException。
    public static func create<T>(shape: Array<Int64>, data: Array<T>): Tensor where T <: TensorElement & CType {
        return RUNTIME.withRuntime(
            {
                =>
                    let elemType = T.dtype()
                    let count = shapeElementCount(shape)
                    if (count < 0) {
                        throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                            "ort: create tensor: invalid shape (negative or overflowing element count)")
                    }
                    if (Int64(data.size) != count) {
                        throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                            "ort: create tensor: data length " + data.size.toString() +
                                " does not match shape element count " + count.toString())
                    }
                    unsafe {
                        if (count == 0) {
                            let value = Tensor.createValue(elemType, shape)
                            return Tensor(value, elemType, copyShape(shape))
                        }
                        let es = elemSize(elemType)
                        let nbytes = count * es
                        let buf = LibC.malloc<UInt8>(count: nbytes)
                        if (buf.isNull()) {
                            throw OrtException(ERROR_CODE_FAIL, "ort: create tensor: out of memory")
                        }
                        let bufUnit = CPointer<Unit>(buf) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
                        try {
                            let typed = CPointer<T>(bufUnit) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
                            for (i in 0..data.size) {
                                typed.write(i, data[i])
                            }
                            let value = Tensor.createWithData(elemType, shape, bufUnit, UIntNative(nbytes))
                            return Tensor(value, elemType, copyShape(shape), bufUnit)
                        } catch (e: Exception) {
                            LibC.free(buf)
                            throw e
                        }
                    }
            }
        )
    }

    // newTensorFromBytes 从原始字节构造张量，适用于仓颉无直接映射的类型（如 Float16 和 BFloat16），
    // 也可用于运行时才确定元素类型的场景。
    // data.size 必须等于 shape 的维度乘积乘以 dtype 的元素字节数。
    // 失败时抛出 OrtException。
    public static func fromBytes(dtype: TensorElementDataType, shape: Array<Int64>, data: Array<UInt8>): Tensor {
        return RUNTIME.withRuntime(
            {
                =>
                    let count = shapeElementCount(shape)
                    if (count < 0) {
                        throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                            "ort: create tensor: invalid shape (negative or overflowing element count)")
                    }
                    let es = elemSize(dtype)
                    if (es == 0) {
                        throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                            "ort: create tensor: unsupported dtype " + tensorElementDataTypeName(dtype))
                    }
                    if (count > Int64.Max / es) {
                        throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                            "ort: create tensor: shape element count " + count.toString() +
                                " overflows byte size for dtype " + tensorElementDataTypeName(dtype))
                    }
                    let expected = count * es
                    if (Int64(data.size) != expected) {
                        throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                            "ort: create tensor: data length " + data.size.toString() + " does not match expected " +
                                expected.toString() + " bytes")
                    }
                    unsafe {
                        if (count == 0) {
                            let value = Tensor.createValue(dtype, shape)
                            return Tensor(value, dtype, copyShape(shape))
                        }
                        let buf = LibC.malloc<UInt8>(count: expected)
                        if (buf.isNull()) {
                            throw OrtException(ERROR_CODE_FAIL, "ort: create tensor: out of memory")
                        }
                        let bufUnit = CPointer<Unit>(buf) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
                        try {
                            let typed = CPointer<UInt8>(bufUnit) // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
                            for (i in 0..data.size) {
                                typed.write(i, data[i])
                            }
                            let value = Tensor.createWithData(dtype, shape, bufUnit, UIntNative(expected))
                            return Tensor(value, dtype, copyShape(shape), bufUnit)
                        } catch (e: Exception) {
                            LibC.free(buf)
                            throw e
                        }
                    }
            }
        )
    }

    // createTensorValue 用 OrtAllocator 分配张量存储。
    // 可能经 wrapErr 抛出 OrtException。
    static func createValue(dtype: TensorElementDataType, shape: Array<Int64>): CPointer<Unit> {
        let out = Array<CPointer<Unit>>(1, repeat: CPointer<Unit>())
        unsafe {
            let oh = acquireArrayRawData(out)
            var status: CPointer<Unit> = CPointer<Unit>()
            try {
                let allocator = defaultAllocator()
                if (shape.size == 0) {
                    status = RUNTIME.api.createTensorAsOrtValue(allocator, CPointer<Int64>(), 0, dtype, oh.pointer)
                } else {
                    let sh = acquireArrayRawData(shape)
                    try {
                        status = RUNTIME
                            .api
                            .createTensorAsOrtValue(allocator, sh.pointer, UIntNative(shape.size), dtype, oh.pointer)
                    } finally {
                        releaseArrayRawData(sh)
                    }
                }
            } finally {
                releaseArrayRawData(oh)
            }
            try {
                checkStatus(status)
            } catch (e: Exception) {
                throw wrapErr("create tensor", e)
            }
        }
        return out[0]
    }

    // createTensorWithData 用调用方持有的数据缓冲区创建张量（createTensorWithDataAsOrtValue）。
    // ORT 直接引用 dataPtr 指向的内存，调用方须保证该内存在张量存续期间有效。
    // 可能经 wrapErr 抛出 OrtException。
    static func createWithData(dtype: TensorElementDataType, shape: Array<Int64>, dataPtr: CPointer<Unit>,
        dataLen: UIntNative): CPointer<Unit> {
        let out = Array<CPointer<Unit>>(1, repeat: CPointer<Unit>())
        unsafe {
            let oh = acquireArrayRawData(out)
            var status: CPointer<Unit> = CPointer<Unit>()
            try {
                if (shape.size == 0) {
                    status = RUNTIME
                        .api
                        .createTensorWithDataAsOrtValue(RUNTIME.cpuMemInfoHandle, dataPtr, dataLen, CPointer<Int64>(), 0,
                            dtype, oh.pointer)
                } else {
                    let sh = acquireArrayRawData(shape)
                    try {
                        status = RUNTIME
                            .api
                            .createTensorWithDataAsOrtValue(RUNTIME.cpuMemInfoHandle, dataPtr, dataLen, sh.pointer,
                                UIntNative(shape.size), dtype, oh.pointer)
                    } finally {
                        releaseArrayRawData(sh)
                    }
                }
            } finally {
                releaseArrayRawData(oh)
            }
            try {
                checkStatus(status)
            } catch (e: Exception) {
                throw wrapErr("create tensor", e)
            }
        }
        return out[0]
    }

    // wrapOutputTensor 把 ORT 返回的 OrtValue 包装成 Tensor。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    static func wrap(value: CPointer<Unit>): Tensor {
        if (value.isNull()) {
            throw OrtException(ERROR_CODE_FAIL, "ort: wrap output: ORT returned a nil value")
        }
        let onnxType = try {
            callOutInt32({p => unsafe { RUNTIME.api.getValueType(value, p) }})
        } catch (e: Exception) {
            throw wrapErr("get output value type", e)
        }
        if (onnxType != ONNX_TYPE_TENSOR) {
            return Tensor(value, TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, [])
        }
        let info = try {
            callOutHandle({p => unsafe { RUNTIME.api.getTensorTypeAndShape(value, p) }})
        } catch (e: Exception) {
            throw wrapErr("get output tensor type", e)
        }
        try {
            let (cDtype, shape) = Tensor.readTypeAndShape(info)
            return Tensor(value, cDtype, shape)
        } finally {
            unsafe { RUNTIME.api.releaseTensorTypeAndShapeInfo(info) }
        }
    }

    // readTensorTypeAndShape 从 OrtTensorTypeAndShapeInfo 读取元素类型与形状。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    static func readTypeAndShape(info: CPointer<Unit>): (TensorElementDataType, Array<Int64>) {
        let cDtype = try {
            callOutInt32({p => unsafe { RUNTIME.api.getTensorElementType(info, p) }})
        } catch (e: Exception) {
            throw wrapErr("get output element type", e)
        }
        let ndims = try {
            callOutSizeT({p => unsafe { RUNTIME.api.getDimensionsCount(info, p) }})
        } catch (e: Exception) {
            throw wrapErr("get output dims count", e)
        }
        let n = Int64(ndims)
        let shape = Array<Int64>(n, repeat: 0)
        if (n > 0) {
            try {
                checkStatus(unsafe {
                    let sh = acquireArrayRawData(shape)
                    try {
                        RUNTIME.api.getDimensions(info, sh.pointer, ndims)
                    } finally {
                        releaseArrayRawData(sh)
                    }
                })
            } catch (e: Exception) {
                throw wrapErr("get output dims", e)
            }
        }
        return (cDtype, shape)
    }

    // newSequence 从给定张量创建序列。各元素必须具有相同的 ONNX 类型，
    // 调用方须关闭返回的值。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public static func sequence(elements: Array<Tensor>): Tensor {
        RUNTIME.checkInit()
        if (elements.size == 0) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT, "ort: create sequence: at least one element required")
        }
        let values = Array<CPointer<Unit>>(elements.size, repeat: CPointer<Unit>())
        for (i in 0..elements.size) {
            elements[i].checkUsable("create sequence: element " + i.toString())
            values[i] = elements[i].value
        }
        let out = Array<CPointer<Unit>>(1, repeat: CPointer<Unit>())
        unsafe {
            let vh = acquireArrayRawData(values)
            let oh = acquireArrayRawData(out)
            var status: CPointer<Unit> = CPointer<Unit>()
            try {
                status = RUNTIME.api.createValue(vh.pointer, UIntNative(values.size), ONNX_TYPE_SEQUENCE, oh.pointer)
            } finally {
                releaseArrayRawData(vh)
                releaseArrayRawData(oh)
            }
            try {
                checkStatus(status)
            } catch (e: Exception) {
                throw wrapErr("create sequence", e)
            }
        }
        return Tensor(out[0], TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, [])
    }

    // newMap 从键张量和值张量创建映射。键须为 int64 或字符串类型的一维张量，值须为一维张量。
    // 可能经 wrapErr 抛出 OrtException。
    public static func map(keys: Tensor, values: Tensor): Tensor {
        RUNTIME.checkInit()
        keys.checkUsable("create map: keys")
        values.checkUsable("create map: values")
        let ins = Array<CPointer<Unit>>(2, repeat: CPointer<Unit>())
        ins[0] = keys.value
        ins[1] = values.value
        let out = Array<CPointer<Unit>>(1, repeat: CPointer<Unit>())
        unsafe {
            let ih = acquireArrayRawData(ins)
            let oh = acquireArrayRawData(out)
            var status: CPointer<Unit> = CPointer<Unit>()
            try {
                status = RUNTIME.api.createValue(ih.pointer, 2, ONNX_TYPE_MAP, oh.pointer)
            } finally {
                releaseArrayRawData(ih)
                releaseArrayRawData(oh)
            }
            try {
                checkStatus(status)
            } catch (e: Exception) {
                throw wrapErr("create map", e)
            }
        }
        return Tensor(out[0], TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, [])
    }

    // newMapFromMap 将 HashMap<Int64, V> 转换为映射类型的 OrtValue。
    // 键须为 int64，值须为 TensorElement 支持的类型。
    public static func mapFromMap<V>(m: HashMap<Int64, V>): Tensor where V <: TensorElement & CType {
        RUNTIME.checkInit()
        let n = m.size
        let keyList = ArrayList<Int64>()
        let valList = ArrayList<V>()
        for ((k, v) in m) {
            keyList.add(k)
            valList.add(v)
        }
        let shape: Array<Int64> = [n]
        let keyTensor = Tensor.create(shape, keyList.toArray()) // cjlint-ignore !G.VAR.02 跨 try/finally 持有张量以便释放
        try {
            let valTensor = Tensor.create(shape, valList.toArray())
            try {
                return Tensor.map(keyTensor, valTensor)
            } finally {
                valTensor.close()
            }
        } finally {
            keyTensor.close()
        }
    }

    // createStringTensor 创建包含字符串数据的张量。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    public static func fromStrings(shape: Array<Int64>, data: Array<String>): Tensor {
        RUNTIME.checkInit()
        let count = shapeElementCount(shape)
        if (count < 0) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: create string tensor: invalid shape (negative or overflowing element count)")
        }
        if (Int64(data.size) != count) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT,
                "ort: create string tensor: data length " + data.size.toString() + " does not match shape element count " +
                    count.toString())
        }
        for (i in 0..data.size) {
            rejectNUL(data[i], "create string tensor: element " + i.toString())
        }

        let value = unsafe { Tensor.createValue(TENSOR_ELEMENT_DATA_TYPE_STRING, shape) }
        if (count > 0) {
            try {
                Tensor.fillStringData(value, data)
            } catch (e: Exception) {
                unsafe { RUNTIME.api.releaseValue(value) }
                throw e
            }
        }
        return Tensor(value, TENSOR_ELEMENT_DATA_TYPE_STRING, copyShape(shape))
    }

    // fillStringTensorData 把字符串数据写入已创建的字符串张量。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    static func fillStringData(value: CPointer<Unit>, data: Array<String>): Unit {
        unsafe {
            let tokens = ArrayList<CString>()
            try {
                let cStrs = Array<CPointer<UInt8>>(data.size, repeat: CPointer<UInt8>())
                for (i in 0..data.size) {
                    let cs = LibC.mallocCString(data[i])
                    tokens.add(cs)
                    cStrs[i] = cs.getChars()
                }
                let h = acquireArrayRawData(cStrs)
                var status: CPointer<Unit> = CPointer<Unit>()
                try {
                    status = RUNTIME.api.fillStringTensor(value, h.pointer, UIntNative(data.size))
                } finally {
                    releaseArrayRawData(h)
                }
                try {
                    checkStatus(status)
                } catch (e: Exception) {
                    throw wrapErr("fill string tensor", e)
                }
            } finally {
                for (j in 0..tokens.size) {
                    LibC.free(tokens[j])
                }
            }
        }
    }

    // readStringTensorContent 读取字符串张量的原始字节与偏移表。
    // 失败时抛出 OrtException（或经 wrapErr 包装）。
    static func readStringContent(value: CPointer<Unit>, n: Int64, totalLen: Int64): (Array<UInt8>, Array<UIntNative>) {
        let buf = Array<UInt8>(totalLen, repeat: 0)
        let offsets = Array<UIntNative>(n, repeat: 0)
        unsafe {
            let bh = acquireArrayRawData(buf)
            let oh = acquireArrayRawData(offsets)
            var status: CPointer<Unit> = CPointer<Unit>()
            try {
                status = RUNTIME
                    .api
                    .getStringTensorContent(value, CPointer<Unit>(bh.pointer), UIntNative(totalLen), oh.pointer, // cjlint-ignore !FFI.C.7 void* 与元素指针互转，地址不变
                        UIntNative(n))
            } finally {
                releaseArrayRawData(bh)
                releaseArrayRawData(oh)
            }
            try {
                checkStatus(status)
            } catch (e: Exception) {
                throw wrapErr("get string tensor content", e)
            }
        }
        return (buf, offsets)
    }

    // decodeStringElements 按偏移表把原始字节切分成字符串数组。
    static func decodeStringElements(buf: Array<UInt8>, offsets: Array<UIntNative>, n: Int64, totalLen: Int64): Array<String> {
        let result = Array<String>(n, repeat: "")
        for (i in 0..n) {
            let start = Int64(offsets[i])
            let end = if (i + 1 < n) {
                Int64(offsets[i + 1])
            } else {
                totalLen
            }
            let seg = Array<UInt8>(end - start, repeat: 0)
            for (j in 0..(end - start)) {
                seg[j] = buf[start + j]
            }
            result[i] = String.fromUtf8(seg)
        }
        return result
    }

    // close 释放张量资源，可重复调用。
    public func close(): Unit {
        if (closed || value.isNull()) {
            return
        }
        closed = true
        unsafe {
            RUNTIME.api.releaseValue(value)
            if (!ownedBuffer.isNull()) {
                LibC.free(ownedBuffer)
            }
        }
    }
}

// ── 张量创建 ────────────────────────────────────────────────

// tensorData 返回张量数据的类型化副本。T 与张量的元素类型不匹配时抛出异常。
// 失败时抛出 OrtException。
public func tensorData<T>(t: Tensor): Array<T> where T <: TensorElement & CType {
    return t.tensorData<T>()
}

// ── 序列与映射 ──────────────────────────────────────────────

// ── 公开工厂外观函数（转发到 Tensor 的静态方法） ──────────────

// createTensor 创建以 data 为数据源的张量。shape 各维度必须非负，维度乘积等于 data.size。
// 失败时抛出 OrtException。
public func createTensor<T>(shape: Array<Int64>, data: Array<T>): Tensor where T <: TensorElement & CType {
    return Tensor.create(shape, data)
}

// newTensorFromBytes 从原始字节构造张量，适用于 Float16/BFloat16 或运行时才确定元素类型的场景。
// data.size 必须等于 shape 的维度乘积乘以 dtype 的元素字节数。
// 失败时抛出 OrtException。
public func newTensorFromBytes(dtype: TensorElementDataType, shape: Array<Int64>, data: Array<UInt8>): Tensor {
    return Tensor.fromBytes(dtype, shape, data)
}

// newSequence 从给定张量创建序列。各元素必须具有相同的 ONNX 类型，调用方须关闭返回的值。
// 失败时抛出 OrtException（或经 wrapErr 包装）。
public func newSequence(elements: Array<Tensor>): Tensor {
    return Tensor.sequence(elements)
}

// newMap 从键张量和值张量创建映射。键须为 int64 或字符串类型的一维张量，值须为一维张量。
// 可能经 wrapErr 抛出 OrtException。
public func newMap(keys: Tensor, values: Tensor): Tensor {
    return Tensor.map(keys, values)
}

// newMapFromMap 将 HashMap<Int64, V> 转换为映射类型的 OrtValue。
// 键须为 int64，值须为 TensorElement 支持的类型。
public func newMapFromMap<V>(m: HashMap<Int64, V>): Tensor where V <: TensorElement & CType {
    return Tensor.mapFromMap(m)
}
