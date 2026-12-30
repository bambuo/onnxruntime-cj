package onnxruntime_demo

import onnxruntime.*
import std.collection.*
import std.env.*
import std.fs.exists

// 运行示例：从 ORT_LIB_PATH 环境变量或默认搜索路径加载 ONNX Runtime，
// 对 add_f32.onnx 做一次推理并打印结果。
//   cjpm run --threadpool        使用全局共享线程池初始化环境。
//   cjpm run -- --coreml         通过 CoreML EP 执行（macOS 上使用 Apple GPU/ANE）。
//   cjpm run -- --webgpu         通过 WebGPU EP 执行。
//   cjpm run -- --ocr <model.onnx> [image.ppm]
//                                运行 PP-OCRv6 文本检测示例（见 ocr.cj）。
main(args: Array<String>): Int64 {
    setSharedLibraryPathFromEnv()

    var usePool = false
    var epName = ""
    var ocrRequested = false
    var ocrModel: ?String = None
    var ocrImage: ?String = None
    var recModel: ?String = None
    var dictPath: ?String = None
    var i = 0
    while (i < args.size) {
        let a = args[i]
        if (a == "--threadpool") {
            usePool = true
        } else if (a == "--coreml") {
            epName = "CoreML"
        } else if (a == "--webgpu") {
            epName = "WebGPU"
        } else if (a == "--ocr") {
            ocrRequested = true
            if (i + 1 < args.size && !args[i + 1].startsWith("--")) {
                ocrModel = Some(args[i + 1])
                i++
            }
            if (i + 1 < args.size && !args[i + 1].startsWith("--")) {
                ocrImage = Some(args[i + 1])
                i++
            }
        } else if (a == "--rec") {
            if (i + 1 < args.size) {
                recModel = Some(args[i + 1])
                i++
            }
        } else if (a == "--dict") {
            if (i + 1 < args.size) {
                dictPath = Some(args[i + 1])
                i++
            }
        }
        i++
    }
    if (ocrRequested) {
        if (let Some(modelPath) <- ocrModel) {
            return runOcrDemo(modelPath, ocrImage, recModel, dictPath, usePool, epName)
        }
        println("用法: --ocr <det.onnx> [image.ppm] [--rec <rec.onnx> --dict <dict.txt>]")
        return 2
    }
    if (usePool) {
        let cfg = GlobalThreadPoolConfig()
        cfg.intraOpNumThreads = 2
        cfg.interOpNumThreads = 1
        initializeWithGlobalThreadPools(Some(cfg))
    } else {
        initialize()
    }

    println("ORT 版本: " + getVersion() + " (API " + apiVersion().toString() + ")")
    let providers = availableProviders()
    var providerLine = ""
    for (p in providers) {
        providerLine += p + " "
    }
    println("可用提供程序: " + providerLine)

    let modelPath = resolveModelPath(args)
    let opts = newSessionOptions()
    try {
        if (usePool) {
            opts.disablePerSessionThreads()
        }
        opts.setIntraOpNumThreads(1)
        if (epName != "") {
            opts.appendExecutionProvider(epName, HashMap<String, String>())
            println("执行提供程序: " + epName)
        }
        let sess = newSession(modelPath, Some(opts))
        try {
            let ins = sess.inputs()
            var inNames = ""
            for (info in ins) {
                inNames += info.name + ":" + tensorElementDataTypeName(info.dataType) + " "
            }
            println("输入: " + inNames)

            let aData: Array<Float32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32]
            let bData: Array<Float32> = [10.0f32, 20.0f32, 30.0f32, 40.0f32, 50.0f32, 60.0f32]
            let ta = createTensor([2, 3], aData)
            let tb = createTensor([2, 3], bData)
            try {
                let inputs = HashMap<String, Tensor>()
                inputs.add("A", ta)
                inputs.add("B", tb)
                let results = sess.run(inputs)
                try {
                    let out = results.get("C").getOrThrow()
                    let data = tensorData<Float32>(out)
                    var line = "输出 C:"
                    for (v in data) {
                        line += " " + v.toString()
                    }
                    println(line)
                    let sh = out.shape()
                    println("输出形状: [" + sh[0].toString() + ", " + sh[1].toString() + "]")

                    let meta = sess.modelMetadata()
                    try {
                        println("模型 graph: " + meta.graphName() + " 版本: " + meta.version().toString())
                    } finally {
                        meta.close()
                    }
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

    // 验证 shutdown 后不能再次初始化。
    shutdown()
    println("已关闭环境")
    try {
        initialize()
        println("错误: 关闭后 initialize 不应成功")
        return 1
    } catch (e: Exception) {
        println("关闭后再次初始化: " + e.message)
    }
    return 0
}

func setSharedLibraryPathFromEnv(): Unit {
    if (let Some(v) <- getVariable("ORT_LIB_PATH")) {
        if (v.size > 0) {
            setSharedLibraryPath(v)
        }
    }
}

// resolveModelPath 解析模型路径：优先命令行中的非选项参数，否则在 workspace 相对路径中查找。
func resolveModelPath(args: Array<String>): String {
    for (a in args) {
        if (!a.startsWith("--")) {
            return a
        }
    }
    let candidates = ["onnxruntime/testdata/add_f32.onnx", "../onnxruntime/testdata/add_f32.onnx",
        "testdata/add_f32.onnx"]
    for (p in candidates) {
        if (exists(p)) {
            return p
        }
    }
    return candidates[0]
}
