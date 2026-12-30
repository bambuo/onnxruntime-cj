package onnxruntime

import std.unittest.*
import std.unittest.testmacro.*
import std.collection.*
import std.fs.*
import std.sync.*

// testdataPath 解析测试模型路径，兼容在 workspace 根目录或模块目录下运行测试。
func testdataPath(name: String): String {
    let candidates = ["testdata/" + name, "onnxruntime/testdata/" + name, "../onnxruntime/testdata/" + name]
    for (p in candidates) {
        if (exists(p)) {
            return p
        }
    }
    return candidates[0]
}

let addModelPath = testdataPath("add_f32.onnx")
let matmulModelPath = testdataPath("matmul_dynamic.onnx")
let kvconcatModelPath = testdataPath("kvconcat.onnx")

@Test
func testNewSessionAddModel(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let ins = sess.inputs()
        @Expect(ins.size, 2)
        for (info in ins) {
            @Expect(info.dataType, TENSOR_ELEMENT_DATA_TYPE_FLOAT32)
            @Expect(info.shape.size, 2)
            @Expect(info.shape[0], 2)
            @Expect(info.shape[1], 3)
        }
        let outs = sess.outputs()
        @Expect(outs.size, 1)
        @Expect(outs[0].name, "C")
        @Expect(outs[0].dataType, TENSOR_ELEMENT_DATA_TYPE_FLOAT32)
    } finally {
        sess.close()
    }
}

@Test
func testRunAddModel(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let a: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32]
        let b: Array<Float32> = [10.0f32, 20.0f32, 30.0f32, 40.0f32, 50.0f32, 60.0f32]
        let expected: Array<Float32> = [11.0f32, 22.0f32, 33.0f32, 44.0f32, 55.0f32, 66.0f32]
        let tensorA = createTensor([2, 3], a)
        let tensorB = createTensor([2, 3], b)
        try {
            let inputs = HashMap<String, Tensor>()
            inputs.add("A", tensorA)
            inputs.add("B", tensorB)
            let results = sess.run(inputs)
            try {
                @Expect(results.size, 1)
                if (!results.contains("C")) {
                    throw Exception("output C not found")
                }
                let out = results.get("C").getOrThrow()
                let data = tensorData<Float32>(out)
                @Expect(data.size, 6)
                for (i in 0..6) {
                    @Expect(data[i], expected[i])
                }
            } finally {
                for ((_, t) in results) {
                    t.close()
                }
            }
        } finally {
            tensorA.close()
            tensorB.close()
        }
    } finally {
        sess.close()
    }
}

@Test
func testNewSessionFromBytes(): Unit {
    ensureInit()
    let data = File.readFrom(addModelPath)
    let sess = newSessionFromBytes(data, None)
    try {
        @Expect(sess.inputs().size, 2)
        @Expect(sess.outputs().size, 1)
    } finally {
        sess.close()
    }
}

@Test
func testNewSessionFromBytesEmpty(): Unit {
    ensureInit()
    let e = expectOrtError(
        {
            =>
                let data: Array<UInt8> = []
                let s = newSessionFromBytes(data, None)
                s.close()
        }
    )
    @Expect(e.code, ERROR_CODE_INVALID_ARGUMENT)
}

@Test
func testNewSessionFromBytesCorrupt(): Unit {
    ensureInit()
    let data: Array<UInt8> = [1u8, 2u8, 3u8, 4u8, 5u8]
    let e = expectOrtError(
        {
            =>
                let s = newSessionFromBytes(data, None)
                s.close()
        }
    )
    @Expect(e.code != ERROR_CODE_OK, true)
}

@Test
func testNewSessionMissingFile(): Unit {
    ensureInit()
    let e = expectOrtError(
        {
            =>
                let s = newSession("testdata/does_not_exist.onnx", None)
                s.close()
        }
    )
    @Expect(e.code, ERROR_CODE_NO_SUCH_FILE)
}

@Test
func testDynamicShapeModel(): Unit {
    ensureInit()
    let sess = newSession(matmulModelPath, None)
    try {
        let ins = sess.inputs()
        var hasDynamic = false
        for (d in ins[0].shape) {
            if (d == -1) {
                hasDynamic = true
            }
        }
        @Expect(hasDynamic, true)

        let a: Array<Float32> = [1.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32]
        let b: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32, 7.0f32, 8.0f32]
        let ta = createTensor([2, 4], a)
        let tb = createTensor([4, 2], b)
        try {
            let inputs = HashMap<String, Tensor>()
            inputs.add("A", ta)
            inputs.add("B", tb)
            let results = sess.run(inputs)
            try {
                let out = results.get("C").getOrThrow()
                let sh = out.shape()
                @Expect(sh[0], 2)
                @Expect(sh[1], 2)
            } finally {
                for ((_, t) in results) {
                    t.close()
                }
            }
        } finally {
            ta.close()
            tb.close()
        }
    } finally {
        sess.close()
    }
}

@Test
func testZeroLengthDimension(): Unit {
    ensureInit()
    let sess = newSession(kvconcatModelPath, None)
    try {
        let pastData: Array<Float32> = []
        let past = createTensor([1, 2, 0, 4], pastData)
        let nvData: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32, 7.0f32, 8.0f32]
        let newVal = createTensor([1, 2, 1, 4], nvData)
        try {
            let inputs = HashMap<String, Tensor>()
            inputs.add("past", past)
            inputs.add("new_val", newVal)
            let results = sess.run(inputs)
            try {
                let out = results.get("out").getOrThrow()
                let sh = out.shape()
                @Expect(sh.size, 4)
                @Expect(sh[2], 1)
            } finally {
                for ((_, t) in results) {
                    t.close()
                }
            }
        } finally {
            past.close()
            newVal.close()
        }
    } finally {
        sess.close()
    }
}

@Test
func testSubsetOutputNames(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let a: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32]
        let b: Array<Float32> = [1.0f32, 1.0f32, 1.0f32, 1.0f32, 1.0f32, 1.0f32]
        let ta = createTensor([2, 3], a)
        let tb = createTensor([2, 3], b)
        try {
            let inputs = HashMap<String, Tensor>()
            inputs.add("A", ta)
            inputs.add("B", tb)
            let names: ?Array<String> = Some(["C"])
            let results = sess.run(inputs, names)
            try {
                @Expect(results.size, 1)
                @Expect(results.contains("C"), true)
            } finally {
                for ((_, t) in results) {
                    t.close()
                }
            }
        } finally {
            ta.close()
            tb.close()
        }
    } finally {
        sess.close()
    }
}

@Test
func testRunEmptyOutputNames(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let a: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32]
        let b: Array<Float32> = [1.0f32, 1.0f32, 1.0f32, 1.0f32, 1.0f32, 1.0f32]
        let ta = createTensor([2, 3], a)
        let tb = createTensor([2, 3], b)
        try {
            let inputs = HashMap<String, Tensor>()
            inputs.add("A", ta)
            inputs.add("B", tb)
            let names: ?Array<String> = Some(Array<String>())
            let e = expectOrtError(
                {
                    =>
                        let r = sess.run(inputs, names)
                        for ((_, t) in r) {
                            t.close()
                        }
                }
            )
            @Expect(e.code, ERROR_CODE_INVALID_ARGUMENT)
        } finally {
            ta.close()
            tb.close()
        }
    } finally {
        sess.close()
    }
}

@Test
func testRunAfterClose(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    sess.close()
    sess.close() // 可重复关闭
    let inputs = HashMap<String, Tensor>()
    let e = expectOrtError(
        {
            =>
                let r = sess.run(inputs)
                for ((_, t) in r) {
                    t.close()
                }
        }
    )
    @Expect(e.code, ERROR_CODE_FAIL)
}

@Test
func testRunUnknownInput(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let a: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32]
        let ta = createTensor([2, 3], a)
        try {
            let inputs = HashMap<String, Tensor>()
            inputs.add("NOPE", ta)
            let e = expectOrtError(
                {
                    =>
                        let r = sess.run(inputs)
                        for ((_, t) in r) {
                            t.close()
                        }
                }
            )
            @Expect(e.code != ERROR_CODE_OK, true)
        } finally {
            ta.close()
        }
    } finally {
        sess.close()
    }
}

@Test
func testSessionOptionsConfigEntry(): Unit {
    ensureInit()
    let opts = newSessionOptions()
    try {
        opts.addConfigEntry("test.key", "test.value")
        @Expect(opts.hasSessionConfigEntry("test.key"), true)
        @Expect(opts.getSessionConfigEntry("test.key"), "test.value")
        @Expect(opts.hasSessionConfigEntry("nonexistent"), false)
        let e = expectOrtError({
            => let _ = opts.getSessionConfigEntry("nonexistent")
        })
        @Expect(e.code != ERROR_CODE_OK, true)
    } finally {
        opts.close()
    }
}

@Test
func testSessionOptionsExecutionMode(): Unit {
    ensureInit()
    let opts = newSessionOptions()
    try {
        opts.setExecutionMode(EXECUTION_MODE_PARALLEL)
        opts.setExecutionMode(EXECUTION_MODE_SEQUENTIAL)
        if (apiVersion() >= 27) {
            opts.setExecutionMode(EXECUTION_MODE_PARALLEL)
            @Expect(opts.getExecutionMode(), EXECUTION_MODE_PARALLEL)
            opts.setExecutionMode(EXECUTION_MODE_SEQUENTIAL)
            @Expect(opts.getExecutionMode(), EXECUTION_MODE_SEQUENTIAL)

            @Expect(opts.isMemPatternEnabled(), true)
            opts.disableMemPattern()
            @Expect(opts.isMemPatternEnabled(), false)
            opts.enableMemPattern()
            @Expect(opts.isMemPatternEnabled(), true)
        }
    } finally {
        opts.close()
    }
}

@Test
func testSessionOptionsSetters(): Unit {
    ensureInit()
    let opts = newSessionOptions()
    try {
        opts.setIntraOpNumThreads(1)
        opts.setInterOpNumThreads(1)
        opts.setGraphOptimizationLevel(GRAPH_OPTIMIZATION_LEVEL_BASIC)
        opts.enableCpuMemArena()
        opts.disableCpuMemArena()
        opts.disableProfiling()
        opts.setSessionLogID("cj-test-log-id")
        opts.setSessionLogSeverityLevel(Int64(LOG_LEVEL_WARNING))
        opts.setSessionLogVerbosityLevel(0)
        opts.addFreeDimensionOverride("N", 2)
        opts.addFreeDimensionOverrideByName("batch", 2)
        opts.setOptimizedModelFilePath("/tmp/ort_cj_optimized.onnx")

        // 选项配置成功后仍可创建会话。
        let sess = newSession(addModelPath, Some(opts))
        sess.close()
    } finally {
        opts.close()
    }
}

@Test
func testSessionOptionsClone(): Unit {
    ensureInit()
    let opts = newSessionOptions()
    try {
        opts.setIntraOpNumThreads(1)
        opts.addConfigEntry("test.key", "test.value")
        let copy = opts.clone()
        try {
            @Expect(copy.hasSessionConfigEntry("test.key"), true)
            @Expect(copy.getSessionConfigEntry("test.key"), "test.value")
        } finally {
            copy.close()
        }
    } finally {
        opts.close()
    }
}

@Test
func testSessionOptionsClosed(): Unit {
    ensureInit()
    let opts = newSessionOptions()
    opts.close()
    opts.close()
    let e = expectOrtError({
        => opts.setIntraOpNumThreads(1)
    })
    @Expect(e.code, ERROR_CODE_FAIL)
}

@Test
func testSessionOptionsRejectsInvalid(): Unit {
    ensureInit()
    let opts = newSessionOptions()
    try {
        let e = expectOrtError({=> opts.setIntraOpNumThreads(-1)})
        @Expect(e.code, ERROR_CODE_INVALID_ARGUMENT)
        let e2 = expectOrtError({=> opts.setInterOpNumThreads(-1)})
        @Expect(e2.code, ERROR_CODE_INVALID_ARGUMENT)
        let e3 = expectOrtError({=> opts.setIntraOpNumThreads(Int64(Int32.Max) + 1)})
        @Expect(e3.code, ERROR_CODE_INVALID_ARGUMENT)
        let e4 = expectOrtError({=> opts.setSessionLogID("bad\u{0}id")})
        @Expect(e4.code, ERROR_CODE_INVALID_ARGUMENT)
    } finally {
        opts.close()
    }
}

@Test
func testRunOptions(): Unit {
    ensureInit()
    let opts = newRunOptions()
    try {
        opts.setLogVerbosityLevel(0)
        opts.setLogSeverityLevel(Int64(LOG_LEVEL_WARNING))
        opts.setTag("cj-test-tag")
        opts.addConfigEntry("test.opt", "1")
        opts.setTerminate()
        opts.unsetTerminate()

        let sess = newSession(addModelPath, None)
        try {
            let a: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32]
            let b: Array<Float32> = [1.0f32, 1.0f32, 1.0f32, 1.0f32, 1.0f32, 1.0f32]
            let ta = createTensor([2, 3], a)
            let tb = createTensor([2, 3], b)
            try {
                let inputs = HashMap<String, Tensor>()
                inputs.add("A", ta)
                inputs.add("B", tb)
                let results = sess.runWithOptions(opts, inputs)
                try {
                    @Expect(results.size, 1)
                } finally {
                    for ((_, t) in results) {
                        t.close()
                    }
                }
            } finally {
                ta.close()
                tb.close()
            }
        } finally {
            sess.close()
        }
    } finally {
        opts.close()
    }
    let e = expectOrtError({=> opts.setTag("after-close")})
    @Expect(e.code, ERROR_CODE_FAIL)
}

@Test
func testModelMetadata(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let meta = sess.modelMetadata()
        try {
            let _ = meta.producerName()
            let _ = meta.graphName()
            let _ = meta.domain()
            let _ = meta.description()
            let _ = meta.graphDescription()
            let _ = meta.version()
            let keys = meta.customMetadataKeys()
            let _ = keys.size
            let v = meta.lookupCustomMetadata("nonexistent_key")
            @Expect(v, "")
        } finally {
            meta.close()
        }
    } finally {
        sess.close()
    }
}

@Test
func testMemoryInfo(): Unit {
    ensureInit()
    let mem = newCPUMemoryInfo()
    mem.close()
    mem.close()
    let mem2 = newMemoryInfo("Cpu", ALLOCATOR_TYPE_DEVICE, 0, MEM_TYPE_DEFAULT)
    try {
        @Expect(true, true)
    } finally {
        mem2.close()
    }
    let e = expectOrtError(
        {
            =>
                let mem3 = newMemoryInfo("bad\u{0}name", ALLOCATOR_TYPE_DEVICE, 0, MEM_TYPE_DEFAULT)
                mem3.close()
        }
    )
    @Expect(e.code, ERROR_CODE_INVALID_ARGUMENT)
}

@Test
func testIOBindingBasic(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let binding = newIOBinding(sess)
        try {
            let aData: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32]
            let bData: Array<Float32> = [10.0f32, 20.0f32, 30.0f32, 40.0f32, 50.0f32, 60.0f32]
            let a = createTensor([2, 3], aData)
            let b = createTensor([2, 3], bData)
            try {
                binding.bindInput("A", a)
                binding.bindInput("B", b)
                let memInfo = newCPUMemoryInfo()
                try {
                    binding.bindOutputToDevice("C", memInfo)
                    binding.run(None)
                } finally {
                    memInfo.close()
                }
                let outputs = binding.outputValues()
                try {
                    @Expect(outputs.size, 1)
                    let data = tensorData<Float32>(outputs[0])
                    @Expect(data[0], 11.0f32)
                    @Expect(data[1], 22.0f32)
                } finally {
                    for (o in outputs) {
                        o.close()
                    }
                }
                let names = binding.outputNames()
                @Expect(names.size, 1)
                @Expect(names[0], "C")
            } finally {
                a.close()
                b.close()
            }
            binding.clearInputs()
            binding.clearOutputs()
        } finally {
            binding.close()
        }
    } finally {
        sess.close()
    }
}

@Test
func testIOBindingOnClosedSession(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    sess.close()
    let e = expectOrtError(
        {
            =>
                let b = newIOBinding(sess)
                b.close()
        }
    )
    @Expect(e.code, ERROR_CODE_FAIL)
}

@Test
func testUserLogger(): Unit {
    ensureInit()
    let logMu = Mutex()
    let logEntries = ArrayList<String>()
    let opts = newSessionOptions()
    try {
        let logger: LoggerFunc = {
            _, _, logId, _, message =>
                logMu.lock()
                try {
                    logEntries.add(logId + "|" + message)
                } finally {
                    logMu.unlock()
                }
        }
        opts.setUserLogger(Some(logger))
        opts.setSessionLogID("cj-binding-log-test")
        opts.setSessionLogSeverityLevel(Int64(LOG_LEVEL_INFO))
        let sess = newSession(addModelPath, Some(opts))
        sess.close()
        var count = 0
        var wrongId = 0
        logMu.lock()
        try {
            count = logEntries.size
            for (entry in logEntries) {
                if (!entry.startsWith("cj-binding-log-test|")) {
                    wrongId++
                }
            }
        } finally {
            logMu.unlock()
        }
        @Expect(count > 0, true)
        @Expect(wrongId, 0)
    } finally {
        opts.close()
    }
}

@Test
func testUserLoggerRestoresDefault(): Unit {
    ensureInit()
    let opts = newSessionOptions()
    try {
        opts.setUserLogger(None)
        let sess = newSession(addModelPath, Some(opts))
        sess.close()
    } finally {
        opts.close()
    }
}

func runAddOnce(sess: Session): Float32 {
    let a: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32]
    let b: Array<Float32> = [10.0f32, 20.0f32, 30.0f32, 40.0f32, 50.0f32, 60.0f32]
    let ta = createTensor([2, 3], a)
    let tb = createTensor([2, 3], b)
    try {
        let inputs = HashMap<String, Tensor>()
        inputs.add("A", ta)
        inputs.add("B", tb)
        let results = sess.run(inputs)
        try {
            let out = results.get("C").getOrThrow()
            return tensorData<Float32>(out)[0]
        } finally {
            for ((_, t) in results) {
                t.close()
            }
        }
    } finally {
        ta.close()
        tb.close()
    }
}

@Test
func testConcurrentRun(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let f1 = spawn {=> runAddOnce(sess)}
        let f2 = spawn {=> runAddOnce(sess)}
        let f3 = spawn {=> runAddOnce(sess)}
        let f4 = spawn {=> runAddOnce(sess)}
        @Expect(f1.get(), 11.0f32)
        @Expect(f2.get(), 11.0f32)
        @Expect(f3.get(), 11.0f32)
        @Expect(f4.get(), 11.0f32)
    } finally {
        sess.close()
    }
}

@Test
func testFromBytesDirectModelBytes(): Unit {
    ensureInit()
    let data = File.readFrom(addModelPath)
    let opts = newSessionOptions()
    try {
        opts.addConfigEntry(USE_MODEL_BYTES_DIRECTLY, "1")
        let sess = newSessionFromBytes(data, Some(opts))
        try {
            @Expect(sess.inputs().size, 2)
            let a: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32]
            let b: Array<Float32> = [10.0f32, 20.0f32, 30.0f32, 40.0f32, 50.0f32, 60.0f32]
            let ta = createTensor([2, 3], a)
            let tb = createTensor([2, 3], b)
            try {
                let inputs = HashMap<String, Tensor>()
                inputs.add("A", ta)
                inputs.add("B", tb)
                let results = sess.run(inputs)
                try {
                    let out = results.get("C").getOrThrow()
                    @Expect(tensorData<Float32>(out)[0], 11.0f32)
                } finally {
                    for ((_, t) in results) {
                        t.close()
                    }
                }
            } finally {
                ta.close()
                tb.close()
            }
        } finally {
            sess.close()
        }
    } finally {
        opts.close()
    }
}

@Test
func testIOBindingBindOutput(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let binding = newIOBinding(sess)
        try {
            let aData: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32]
            let bData: Array<Float32> = [10.0f32, 20.0f32, 30.0f32, 40.0f32, 50.0f32, 60.0f32]
            let outInit: Array<Float32> = [0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32]
            let a = createTensor([2, 3], aData)
            let b = createTensor([2, 3], bData)
            let out = createTensor([2, 3], outInit)
            try {
                binding.bindInput("A", a)
                binding.bindInput("B", b)
                binding.bindOutput("C", out)
                binding.run(None)
                let data = tensorData<Float32>(out)
                @Expect(data[0], 11.0f32)
                @Expect(data[5], 66.0f32)
            } finally {
                a.close()
                b.close()
                out.close()
            }
        } finally {
            binding.close()
        }
    } finally {
        sess.close()
    }
}

@Test
func testRunWithClosedOptions(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let opts = newRunOptions()
        opts.close()
        let a: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32]
        let ta = createTensor([2, 3], a)
        try {
            let inputs = HashMap<String, Tensor>()
            inputs.add("A", ta)
            let e = expectOrtError(
                {
                    =>
                        let r = sess.runWithOptions(opts, inputs)
                        for ((_, t) in r) {
                            t.close()
                        }
                }
            )
            @Expect(e.code, ERROR_CODE_FAIL)
        } finally {
            ta.close()
        }
    } finally {
        sess.close()
    }
}

@Test
func testNewSessionWithClosedOptions(): Unit {
    ensureInit()
    let opts = newSessionOptions()
    opts.close()
    let e = expectOrtError(
        {
            =>
                let s = newSession(addModelPath, Some(opts))
                s.close()
        }
    )
    @Expect(e.code, ERROR_CODE_FAIL)
}

@Test
func testIOBindingRunWithClosedOptions(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let binding = newIOBinding(sess)
        try {
            let opts = newRunOptions()
            opts.close()
            let e = expectOrtError({
                => binding.run(Some(opts))
            })
            @Expect(e.code, ERROR_CODE_FAIL)
        } finally {
            binding.close()
        }
    } finally {
        sess.close()
    }
}

@Test
func testTelemetry(): Unit {
    ensureInit()
    disableTelemetry()
    enableTelemetry()
    disableTelemetry()
}

@Test
func testSetSharedLibraryPathIgnoredAfterInit(): Unit {
    ensureInit()
    let before = getVersion()
    setSharedLibraryPath("/nonexistent/libonnxruntime.dylib")
    @Expect(getVersion(), before)
}

@Test
func testShutdownWithOpenSession(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    let e = expectOrtError({=> shutdown()})
    @Expect(e.code, ERROR_CODE_FAIL)
    sess.close()
}

@Test
func testProfiling(): Unit {
    ensureInit()
    let opts = newSessionOptions()
    try {
        opts.enableProfiling("/tmp/ort_cj_test_profile")
        let sess = newSession(addModelPath, Some(opts))
        try {
            let path = sess.endProfiling()
            @Expect(path.size > 0, true)
        } finally {
            sess.close()
        }
    } finally {
        opts.close()
    }
}

@Test
func testAddInitializer(): Unit {
    ensureInit()
    let opts = newSessionOptions()
    try {
        let data: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32]
        let t = createTensor([2, 2], data)
        try {
            opts.addInitializer("w", t)
        } finally {
            t.close()
        }
    } finally {
        opts.close()
    }
}

@Test
func testRunOptionsConcurrentSetTerminate(): Unit {
    ensureInit()
    let opts = newRunOptions()
    try {
        // 模拟推理中持有共享读锁：setTerminate 也申请共享读锁，应能并发进入而不阻塞。
        opts.lockUsable("run")
        let fut = spawn {
            => opts.setTerminate()
        }
        fut.get()
        opts.unsetTerminate()
        opts.unlock()
    } finally {
        opts.close()
    }
}

@Test
func testRunClosedInputTensor(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let aData: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32]
        let bData: Array<Float32> = [10.0f32, 20.0f32, 30.0f32, 40.0f32, 50.0f32, 60.0f32]
        let ta = createTensor([2, 3], aData)
        let tb = createTensor([2, 3], bData)
        ta.close()
        try {
            let inputs = HashMap<String, Tensor>()
            inputs.add("A", ta)
            inputs.add("B", tb)
            let e = expectOrtError(
                {
                    =>
                        let r = sess.run(inputs)
                        for ((_, t) in r) {
                            t.close()
                        }
                }
            )
            @Expect(e.code, ERROR_CODE_FAIL)
        } finally {
            tb.close()
        }
    } finally {
        sess.close()
    }
}

@Test
func testIOBindingRejectsClosedTensor(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let binding = newIOBinding(sess)
        try {
            let data: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32]
            let a = createTensor([2, 3], data)
            a.close()
            let e = expectOrtError({
                => binding.bindInput("A", a)
            })
            @Expect(e.code, ERROR_CODE_FAIL)
        } finally {
            binding.close()
        }
    } finally {
        sess.close()
    }
}

@Test
func testIOBindingUseAfterClose(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let binding = newIOBinding(sess)
        binding.close()
        binding.close()
        @Expect(binding.isClosed(), true)
        let e = expectOrtError({
            => binding.run(None)
        })
        @Expect(e.code, ERROR_CODE_FAIL)
    } finally {
        sess.close()
    }
}

@Test
func testMemoryInfoAfterClose(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let binding = newIOBinding(sess)
        try {
            let mem = newCPUMemoryInfo()
            mem.close()
            mem.close()
            @Expect(mem.isClosed(), true)
            let e = expectOrtError({
                => binding.bindOutputToDevice("C", mem)
            })
            @Expect(e.code, ERROR_CODE_FAIL)
        } finally {
            binding.close()
        }
    } finally {
        sess.close()
    }
}

@Test
func testModelMetadataUseAfterClose(): Unit {
    ensureInit()
    let sess = newSession(addModelPath, None)
    try {
        let meta = sess.modelMetadata()
        meta.close()
        meta.close()
        @Expect(meta.isClosed(), true)
        let e = expectOrtError({
            => let _ = meta.producerName()
        })
        @Expect(e.code, ERROR_CODE_FAIL)
        let e2 = expectOrtError({
            => let _ = meta.customMetadataKeys()
        })
        @Expect(e2.code, ERROR_CODE_FAIL)
    } finally {
        sess.close()
    }
}

@Test
func testOopApiSurface(): Unit {
    ensureInit()
    // Tensor 静态工厂与实例方法
    let t = Tensor.create([2], [1.0f32, 2.0f32])
    try {
        @Expect(t.tensorData<Float32>()[0], 1.0f32)
        @Expect(t.bytes().size, 8)
    } finally {
        t.close()
    }
    let st = Tensor.fromStrings([2], ["a", "b"])
    try {
        @Expect(st.stringData()[1], "b")
    } finally {
        st.close()
    }
    let raw: Array<UInt8> = [0u8, 0x3c, 0u8, 0x40]
    let f16 = Tensor.fromBytes(TENSOR_ELEMENT_DATA_TYPE_FLOAT16, [2], raw)
    try {
        @Expect(f16.elementCount(), 2)
    } finally {
        f16.close()
    }
    let elem = Tensor.create([1], [1.0f32])
    let seq = Tensor.sequence([elem])
    try {
        @Expect(seq.sequenceLen(), 1)
    } finally {
        seq.close()
        elem.close()
    }
    let keys = Tensor.create([1], [1i64])
    let vals = Tensor.create([1], [2.0f32])
    let m = Tensor.map(keys, vals)
    try {
        @Expect(m.isMap(), true)
    } finally {
        m.close()
        keys.close()
        vals.close()
    }
    // 选项、内存信息与会话的类静态工厂
    let sopts = SessionOptions.create()
    try {
        let sess = Session.open(addModelPath, Some(sopts))
        try {
            @Expect(sess.inputs().size, 2)
            let binding = IOBinding.create(sess)
            binding.close()
        } finally {
            sess.close()
        }
    } finally {
        sopts.close()
    }
    let ropts = RunOptions.create()
    ropts.close()
    let mem = MemoryInfo.cpu()
    mem.close()
    let mem2 = MemoryInfo.create("Cpu", ALLOCATOR_TYPE_DEVICE, 0, MEM_TYPE_DEFAULT)
    mem2.close()
}
