package onnxruntime

import std.unittest.*
import std.unittest.testmacro.*
import std.collection.*

func ensureInit(): Unit {
    if (!isInitialized()) {
        initialize()
    }
}

// expectOrtError 执行 block 并断言抛出 OrtException，返回该异常。
func expectOrtError(block: () -> Unit): OrtException {
    var caught: ?OrtException = None
    try {
        block()
    } catch (e: OrtException) {
        caught = Some(e)
    }
    if (let Some(e) <- caught) {
        return e
    }
    throw Exception("expected OrtException was not thrown")
}

@Test
func testInitAndVersion(): Unit {
    ensureInit()
    @Expect(isInitialized(), true)
    @Expect(getVersion().size > 0, true)
    @Expect(apiVersion() >= 17, true)
    // 重复初始化保持成功且不改变状态。
    let before = getVersion()
    initialize()
    @Expect(getVersion(), before)
}

@Test
func testAvailableProviders(): Unit {
    ensureInit()
    let providers = availableProviders()
    var foundCpu = false
    for (p in providers) {
        if (p == "CPUExecutionProvider") {
            foundCpu = true
        }
    }
    @Expect(foundCpu, true)
}

@Test
func testTensorFloat32RoundTrip(): Unit {
    ensureInit()
    let shape: Array<Int64> = [2, 3]
    let data: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32]
    let t = createTensor(shape, data)
    try {
        @Expect(t.elementCount(), 6)
        @Expect(t.dataType(), TENSOR_ELEMENT_DATA_TYPE_FLOAT32)
        let sh = t.shape()
        @Expect(sh.size, 2)
        @Expect(sh[0], 2)
        @Expect(sh[1], 3)
        let back = tensorData<Float32>(t)
        @Expect(back.size, 6)
        for (i in 0..6) {
            @Expect(back[i], data[i])
        }
    } finally {
        t.close()
    }
}

@Test
func testTensorInt64RoundTrip(): Unit {
    ensureInit()
    let shape: Array<Int64> = [4]
    let data: Array<Int64> = [10, -20, 30, 40]
    let t = createTensor(shape, data)
    try {
        @Expect(t.dataType(), TENSOR_ELEMENT_DATA_TYPE_INT64)
        let back = tensorData<Int64>(t)
        @Expect(back.size, 4)
        for (i in 0..4) {
            @Expect(back[i], data[i])
        }
    } finally {
        t.close()
    }
}

@Test
func testTensorAllElementTypes(): Unit {
    ensureInit()
    let i8 = createTensor([1, 2], [1i8, 2i8])
    let u8 = createTensor([1, 2], [1u8, 2u8])
    let i16 = createTensor([2], [3i16, 4i16])
    let u16 = createTensor([2], [3u16, 4u16])
    let i32 = createTensor([2], [3i32, 4i32])
    let u32 = createTensor([2], [3u32, 4u32])
    let u64 = createTensor([2], [3u64, 4u64])
    let f64 = createTensor([2], [3.5f64, 4.5f64])
    let b = createTensor([2], [true, false])
    try {
        @Expect(i8.dataType(), TENSOR_ELEMENT_DATA_TYPE_INT8)
        @Expect(u8.dataType(), TENSOR_ELEMENT_DATA_TYPE_UINT8)
        @Expect(i16.dataType(), TENSOR_ELEMENT_DATA_TYPE_INT16)
        @Expect(u16.dataType(), TENSOR_ELEMENT_DATA_TYPE_UINT16)
        @Expect(i32.dataType(), TENSOR_ELEMENT_DATA_TYPE_INT32)
        @Expect(u32.dataType(), TENSOR_ELEMENT_DATA_TYPE_UINT32)
        @Expect(u64.dataType(), TENSOR_ELEMENT_DATA_TYPE_UINT64)
        @Expect(f64.dataType(), TENSOR_ELEMENT_DATA_TYPE_FLOAT64)
        @Expect(b.dataType(), TENSOR_ELEMENT_DATA_TYPE_BOOL)
        @Expect(tensorData<Float64>(f64)[0], 3.5f64)
        let boolBack = tensorData<Bool>(b)
        @Expect(boolBack[0], true)
        @Expect(boolBack[1], false)
    } finally {
        i8.close();
        u8.close();
        i16.close();
        u16.close();
        i32.close()
        u32.close();
        u64.close();
        f64.close();
        b.close()
    }
}

@Test
func testTensorShapeMismatch(): Unit {
    ensureInit()
    let data: Array<Float32> = [1.0f32]
    let e = expectOrtError(
        {
            =>
                let t = createTensor([2, 2], data)
                t.close()
        }
    )
    @Expect(e.code, ERROR_CODE_INVALID_ARGUMENT)
}

@Test
func testTensorNegativeDimension(): Unit {
    ensureInit()
    let data: Array<Float32> = []
    let e = expectOrtError(
        {
            =>
                let t = createTensor([-1], data)
                t.close()
        }
    )
    @Expect(e.code, ERROR_CODE_INVALID_ARGUMENT)
}

@Test
func testTensorEmpty(): Unit {
    ensureInit()
    let data: Array<Float32> = []
    let t = createTensor([2, 0], data)
    try {
        @Expect(t.elementCount(), 0)
        @Expect(t.dataType(), TENSOR_ELEMENT_DATA_TYPE_FLOAT32)
        let back = tensorData<Float32>(t)
        @Expect(back.size, 0)
        let sh = t.shape()
        @Expect(sh[0], 2)
        @Expect(sh[1], 0)
    } finally {
        t.close()
    }
}

@Test
func testTensorScalar(): Unit {
    ensureInit()
    let data: Array<Float32> = [3.5f32]
    let t = createTensor(Array<Int64>(), data)
    try {
        @Expect(t.elementCount(), 1)
        let sh = t.shape()
        @Expect(sh.size, 0)
        let back = tensorData<Float32>(t)
        @Expect(back[0], 3.5f32)
    } finally {
        t.close()
    }
}

@Test
func testTensorDataMismatch(): Unit {
    ensureInit()
    let data: Array<Float32> = [1.0f32, 2.0f32]
    let t = createTensor([2], data)
    try {
        let e = expectOrtError({
            => let _ = tensorData<Int32>(t)
        })
        @Expect(e.code, ERROR_CODE_INVALID_ARGUMENT)
    } finally {
        t.close()
    }
}

@Test
func testNewTensorFromBytes(): Unit {
    ensureInit()
    // Float16 类型：两个元素的原始字节。
    let raw: Array<UInt8> = [0x00, 0x3c, 0x00, 0x40]
    let t = newTensorFromBytes(TENSOR_ELEMENT_DATA_TYPE_FLOAT16, [2], raw)
    try {
        @Expect(t.dataType(), TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
        @Expect(t.elementCount(), 2)
        let back = t.bytes()
        @Expect(back.size, 4)
        for (i in 0..4) {
            @Expect(back[i], raw[i])
        }
    } finally {
        t.close()
    }
    // 长度不匹配
    let e = expectOrtError(
        {
            =>
                let t2 = newTensorFromBytes(TENSOR_ELEMENT_DATA_TYPE_FLOAT16, [2], [0x00u8, 0x3c])
                t2.close()
        }
    )
    @Expect(e.code, ERROR_CODE_INVALID_ARGUMENT)
}

@Test
func testTensorBytes(): Unit {
    ensureInit()
    let data: Array<Float32> = [1.0f32, 2.0f32]
    let t = createTensor([2], data)
    try {
        let raw = t.bytes()
        @Expect(raw.size, 8)
    } finally {
        t.close()
    }
}

@Test
func testTensorValueKinds(): Unit {
    ensureInit()
    let data: Array<Float32> = [1.0f32]
    let t = createTensor([1], data)
    try {
        @Expect(t.valueType(), ONNX_TYPE_TENSOR)
        @Expect(t.isTensor(), true)
        @Expect(t.isSequence(), false)
        @Expect(t.isMap(), false)
    } finally {
        t.close()
    }
}

@Test
func testSequence(): Unit {
    ensureInit()
    let a: Array<Float32> = [1.0f32, 2.0f32]
    let b: Array<Float32> = [3.0f32]
    let t1 = createTensor([2], a)
    let t2 = createTensor([1], b)
    let seq = newSequence([t1, t2])
    try {
        @Expect(seq.isSequence(), true)
        @Expect(seq.isTensor(), false)
        @Expect(seq.sequenceLen(), 2)
        let elem = seq.sequenceAt(0)
        try {
            @Expect(tensorData<Float32>(elem)[1], 2.0f32)
        } finally {
            elem.close()
        }
    } finally {
        seq.close()
        t1.close()
        t2.close()
    }
}

@Test
func testMap(): Unit {
    ensureInit()
    let keys = createTensor([2], [10i64, 20i64])
    let vals: Array<Float32> = [1.5f32, 2.5f32]
    let values = createTensor([2], vals)
    let m = newMap(keys, values)
    try {
        @Expect(m.isMap(), true)
        @Expect(m.valueType(), ONNX_TYPE_MAP)
    } finally {
        m.close()
        keys.close()
        values.close()
    }
}

@Test
func testMapFromMap(): Unit {
    ensureInit()
    let m = HashMap<Int64, Float32>()
    m.add(1, 1.5f32)
    m.add(2, 2.5f32)
    let t = newMapFromMap(m)
    try {
        @Expect(t.isMap(), true)
        @Expect(t.valueType(), ONNX_TYPE_MAP)
    } finally {
        t.close()
    }
}

@Test
func testSequenceRequiresElements(): Unit {
    ensureInit()
    let e = expectOrtError(
        {
            =>
                let s = newSequence(Array<Tensor>())
                s.close()
        }
    )
    @Expect(e.code, ERROR_CODE_INVALID_ARGUMENT)
}

@Test
func testStringTensor(): Unit {
    ensureInit()
    let data: Array<String> = ["hello", "world", "你好", ""]
    let t = createStringTensor([4], data)
    try {
        @Expect(t.dataType(), TENSOR_ELEMENT_DATA_TYPE_STRING)
        @Expect(t.elementCount(), 4)
        let back = stringData(t)
        @Expect(back.size, 4)
        @Expect(back[0], "hello")
        @Expect(back[1], "world")
        @Expect(back[2], "你好")
        @Expect(back[3], "")
    } finally {
        t.close()
    }
}

@Test
func testStringTensorMismatch(): Unit {
    ensureInit()
    let data: Array<Float32> = [1.0f32]
    let t = createTensor([1], data)
    try {
        let e = expectOrtError({
            => let _ = stringData(t)
        })
        @Expect(e.code, ERROR_CODE_INVALID_ARGUMENT)
    } finally {
        t.close()
    }
}

@Test
func testStringTensorEmpty(): Unit {
    ensureInit()
    let data: Array<String> = []
    let t = createStringTensor([0], data)
    try {
        @Expect(t.elementCount(), 0)
        let back = stringData(t)
        @Expect(back.size, 0)
    } finally {
        t.close()
    }
}

@Test
func testStringTensorRejectsNUL(): Unit {
    ensureInit()
    let e = expectOrtError(
        {
            =>
                let t = createStringTensor([1], ["a\u{0}b"])
                t.close()
        }
    )
    @Expect(e.code, ERROR_CODE_INVALID_ARGUMENT)
}

@Test
func testDataTypeNames(): Unit {
    @Expect(tensorElementDataTypeName(TENSOR_ELEMENT_DATA_TYPE_FLOAT32), "Float32")
    @Expect(tensorElementDataTypeName(TENSOR_ELEMENT_DATA_TYPE_B_FLOAT16), "BFloat16")
    @Expect(tensorElementDataTypeName(999), "Unknown")
    @Expect(errorCodeName(ERROR_CODE_OK), "OK")
    @Expect(errorCodeName(ERROR_CODE_INVALID_ARGUMENT), "InvalidArgument")
    @Expect(logLevelName(LOG_LEVEL_WARNING), "Warning")
}

@Test
func testResourceAutoClose(): Unit {
    ensureInit()
    var got: Float32 = 0.0f32
    try (t = createTensor([2], [1.5f32, 2.5f32])) {
        got = tensorData<Float32>(t)[0]
    }
    @Expect(got, 1.5f32)

    var inputCount = 0
    try (sess = newSession(addModelPath, None)) {
        inputCount = sess.inputs().size
    }
    @Expect(inputCount, 2)

    let t2 = createTensor([1], [1.0f32])
    @Expect(t2.isClosed(), false)
    t2.close()
    @Expect(t2.isClosed(), true)
}

@Test
func testClosedTensorOperations(): Unit {
    ensureInit()
    let t = createTensor([2], [1.0f32, 2.0f32])
    t.close()
    @Expect(t.isClosed(), true)
    // close 幂等
    t.close()
    @Expect(t.isClosed(), true)
    // 关闭后各类访问均抛出异常
    let e1 = expectOrtError({
        => let _ = tensorData<Float32>(t)
    })
    @Expect(e1.code, ERROR_CODE_FAIL)
    let e2 = expectOrtError({
        => let _ = t.bytes()
    })
    @Expect(e2.code, ERROR_CODE_FAIL)
    let e3 = expectOrtError({
        => let _ = t.valueType()
    })
    @Expect(e3.code, ERROR_CODE_FAIL)
    let e4 = expectOrtError({
        => let _ = t.sequenceAt(0)
    })
    @Expect(e4.code, ERROR_CODE_FAIL)
}

@Test
func testSequenceWithClosedElement(): Unit {
    ensureInit()
    let t1 = createTensor([2], [1.0f32, 2.0f32])
    let t2 = createTensor([2], [3.0f32, 4.0f32])
    t2.close()
    let e = expectOrtError(
        {
            =>
                let s = newSequence([t1, t2])
                s.close()
        }
    )
    @Expect(e.code, ERROR_CODE_FAIL)
    t1.close()
}

@Test
func testMapWithClosedTensor(): Unit {
    ensureInit()
    let keys = createTensor([2], [1i64, 2i64])
    let vals = createTensor([2], [1.0f32, 2.0f32])
    keys.close()
    let e = expectOrtError(
        {
            =>
                let m = newMap(keys, vals)
                m.close()
        }
    )
    @Expect(e.code, ERROR_CODE_FAIL)
    vals.close()
}

@Test
func testStringTensorAfterClose(): Unit {
    ensureInit()
    let t = createStringTensor([1], ["x"])
    t.close()
    let e = expectOrtError({
        => let _ = stringData(t)
    })
    @Expect(e.code, ERROR_CODE_FAIL)
}

@Test
func testTensorShapeOverflow(): Unit {
    ensureInit()
    let data: Array<Float32> = []
    let e = expectOrtError(
        {
            =>
                let t = createTensor([Int64.Max, 2], data)
                t.close()
        }
    )
    @Expect(e.code, ERROR_CODE_INVALID_ARGUMENT)
}

@Test
func testNewTensorFromBytesUnsupportedDtype(): Unit {
    ensureInit()
    let raw: Array<UInt8> = [1u8, 2u8]
    let e = expectOrtError(
        {
            =>
                let t = newTensorFromBytes(TENSOR_ELEMENT_DATA_TYPE_STRING, [1], raw)
                t.close()
        }
    )
    @Expect(e.code, ERROR_CODE_INVALID_ARGUMENT)
}

@Test
func testAddInitializerClosedTensor(): Unit {
    ensureInit()
    let opts = newSessionOptions()
    try {
        let t = createTensor([2], [1.0f32, 2.0f32])
        t.close()
        let e = expectOrtError({
            => opts.addInitializer("w", t)
        })
        @Expect(e.code, ERROR_CODE_FAIL)
    } finally {
        opts.close()
    }
}
