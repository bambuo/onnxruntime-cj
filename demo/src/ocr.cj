package onnxruntime_demo

import onnxruntime.*
import std.collection.{ArrayList, HashMap}
import std.fs.File
import std.convert.Parsable
import std.math.atan2

// OCR 文本检测示例：用 PP-OCRv6_medium_det.onnx 验证 onnxruntime 仓颉绑定的端到端推理能力。
// 流程：读取/生成图像 → 缩放 + 白底 padding + ImageNet 归一化（BGR 平面）→ ORT 推理概率图
// → 阈值化 + 8 邻域连通域提取文本框，并映射回原图坐标。

// RgbImage 保存 RGB 三通道像素（行优先，每像素 3 字节）。
class RgbImage {
    let width: Int64
    let height: Int64
    let pixels: Array<UInt8>

    init(width: Int64, height: Int64, pixels: Array<UInt8>) {
        this.width = width
        this.height = height
        this.pixels = pixels
    }

    // white 创建白底图像。
    static func white(width: Int64, height: Int64): RgbImage {
        return RgbImage(width, height, Array<UInt8>(width * height * 3, repeat: 255))
    }

    // fillRect 以灰度值填充矩形，超出版面的部分被裁剪。
    func fillRect(x: Int64, y: Int64, w: Int64, h: Int64, value: UInt8): Unit {
        for (yy in y..(y + h)) {
            if (yy < 0 || yy >= height) {
                continue
            }
            for (xx in x..(x + w)) {
                if (xx < 0 || xx >= width) {
                    continue
                }
                let p = (yy * width + xx) * 3
                pixels[p] = value
                pixels[p + 1] = value
                pixels[p + 2] = value
            }
        }
    }
}

// DetInput 保存预处理后的检测模型输入与尺寸信息。
class DetInput {
    let tensor: Array<Float32> // CHW 布局，BGR 通道序
    let tensorW: Int64
    let tensorH: Int64
    let resizedW: Int64
    let resizedH: Int64

    init(tensor: Array<Float32>, tensorW: Int64, tensorH: Int64, resizedW: Int64, resizedH: Int64) {
        this.tensor = tensor
        this.tensorW = tensorW
        this.tensorH = tensorH
        this.resizedW = resizedW
        this.resizedH = resizedH
    }
}

// DetBox 表示原图坐标系下的一个文本框。
class DetBox {
    let left: Int64
    let top: Int64
    let width: Int64
    let height: Int64
    let score: Float64
    let angle: Float64 // 文本行倾角（弧度，图像坐标系 y 向下）

    init(left: Int64, top: Int64, width: Int64, height: Int64, score: Float64, angle: Float64) {
        this.left = left
        this.top = top
        this.width = width
        this.height = height
        this.score = score
        this.angle = angle
    }
}

// PpmReader 顺序读取 PPM P6 文件头里的以空白分隔的字段。
class PpmReader {
    let data: Array<UInt8>
    var pos: Int64 = 0

    init(data: Array<UInt8>) {
        this.data = data
    }

    // nextToken 跳过空白与 # 注释后读取下一个 token。
    func nextToken(): String {
        while (pos < data.size) {
            let c = data[pos]
            if (c == 32 || c == 9 || c == 10 || c == 13) {
                pos++
            } else if (c == 35) {
                while (pos < data.size && data[pos] != 10) {
                    pos++
                }
            } else {
                break
            }
        }
        let start = pos
        while (pos < data.size) {
            let c = data[pos]
            if (c == 32 || c == 9 || c == 10 || c == 13) {
                break
            }
            pos++
        }
        let bytes = Array<UInt8>(pos - start, repeat: 0)
        for (i in 0..(pos - start)) {
            bytes[i] = data[start + i]
        }
        return String.fromUtf8(bytes)
    }
}

// buildSyntheticDocument 生成带模拟文字行的白底图（无外部图像依赖时使用）。
func buildSyntheticDocument(): RgbImage {
    let img = RgbImage.white(640, 480)
    for (row in 0..3) {
        let y = 90 + row * 90
        let segments = 18 + row * 6
        var x = 60
        for (s in 0..segments) {
            let segW = 14 + ((s + row) % 5) * 4
            img.fillRect(x, y, segW, 18, 60)
            x += segW + 6
        }
    }
    return img
}

// parsePpmInt 解析 PPM 头部整数字段。
// 失败时抛出 Exception。
func parsePpmInt(s: String, field: String): Int64 {
    if (let Some(v) <- Int64.tryParse(s)) {
        return v
    }
    throw Exception("PPM 头部字段 " + field + " 非法: " + s)
}

// readPpm 读取 PPM P6（二进制 RGB，maxval=255）图像。
// 失败时抛出 Exception。
func readPpm(path: String): RgbImage {
    let data = File.readFrom(path)
    let reader = PpmReader(data)
    if (reader.nextToken() != "P6") {
        throw Exception("仅支持 PPM P6 格式: " + path)
    }
    let width = parsePpmInt(reader.nextToken(), "width")
    let height = parsePpmInt(reader.nextToken(), "height")
    let maxval = parsePpmInt(reader.nextToken(), "maxval")
    if (width <= 0 || height <= 0 || maxval != 255) {
        throw Exception("PPM 参数非法: " + width.toString() + "x" + height.toString() + " maxval=" + maxval.toString())
    }
    // 读元数据后跳过分隔空白（兼容 CRLF）。
    if (reader.pos < data.size && data[reader.pos] == 13) {
        reader.pos++
    }
    if (reader.pos < data.size && data[reader.pos] == 10) {
        reader.pos++
    } else if (reader.pos < data.size && (data[reader.pos] == 32 || data[reader.pos] == 9)) {
        reader.pos++
    }
    let count = width * height * 3
    if (data.size - reader.pos < count) {
        throw Exception("PPM 像素数据不足: 期望 " + count.toString() + " 字节")
    }
    let pixels = Array<UInt8>(count, repeat: 0)
    for (i in 0..count) {
        pixels[i] = data[reader.pos + i]
    }
    return RgbImage(width, height, pixels)
}

// maxInt 返回两个 Int64 的较大值。
func maxInt(a: Int64, b: Int64): Int64 {
    if (a > b) {
        return a
    }
    return b
}

// ceilToMultiple 将 value 向上取整到 step 的倍数。
func ceilToMultiple(value: Int64, step: Int64): Int64 {
    return ((value + step - 1) / step) * step
}

// nearestSource 计算最近邻缩放的源坐标。
func nearestSource(dstIndex: Int64, dstSize: Int64, srcSize: Int64): Int64 {
    if (srcSize <= 1) {
        return 0
    }
    var s = Int64((Float64(dstIndex) + 0.5) * Float64(srcSize) / Float64(dstSize))
    if (s >= srcSize) {
        s = srcSize - 1
    }
    if (s < 0) {
        s = 0
    }
    return s
}

// buildDetInput 生成 PP-OCRv6 检测输入：长边不超过 maxSide 的等比缩放，
// 右/下白底补白到 step 倍数，ImageNet 归一化后按 BGR 平面布局输出 CHW 张量。
func buildDetInput(img: RgbImage, maxSide: Int64, step: Int64): DetInput {
    let maxDim = maxInt(img.width, img.height)
    var resizedW = img.width
    var resizedH = img.height
    if (maxDim > maxSide) {
        let scale = Float64(maxSide) / Float64(maxDim)
        resizedW = maxInt(1, Int64(Float64(img.width) * scale + 0.5))
        resizedH = maxInt(1, Int64(Float64(img.height) * scale + 0.5))
    }
    let tensorW = maxInt(step, ceilToMultiple(resizedW, step))
    let tensorH = maxInt(step, ceilToMultiple(resizedH, step))
    let plane = tensorW * tensorH
    let tensor = Array<Float32>(3 * plane, repeat: 0.0f32)
    for (y in 0..tensorH) {
        for (x in 0..tensorW) {
            var r: UInt8 = 255
            var g: UInt8 = 255
            var b: UInt8 = 255
            if (x < resizedW && y < resizedH) {
                let sx = nearestSource(x, resizedW, img.width)
                let sy = nearestSource(y, resizedH, img.height)
                let p = (sy * img.width + sx) * 3
                r = img.pixels[p]
                g = img.pixels[p + 1]
                b = img.pixels[p + 2]
            }
            let idx = y * tensorW + x
            tensor[idx] = Float32((Float64(b) / 255.0 - 0.485) / 0.229)
            tensor[plane + idx] = Float32((Float64(g) / 255.0 - 0.456) / 0.224)
            tensor[2 * plane + idx] = Float32((Float64(r) / 255.0 - 0.406) / 0.225)
        }
    }
    return DetInput(tensor, tensorW, tensorH, resizedW, resizedH)
}

// formatFixed3 将非负浮点数格式化为三位小数。
func formatFixed3(v: Float64): String {
    let scaled = Int64(v * 1000.0 + 0.5)
    var frac = scaled % 1000
    var digits = frac.toString()
    while (digits.size < 3) {
        digits = "0" + digits
    }
    return (scaled / 1000).toString() + "." + digits
}

// clampCoord 将原图坐标裁剪到 [0, limit]。
func clampCoord(v: Float64, limit: Int64): Int64 {
    let rounded = Int64(v + 0.5)
    if (rounded < 0) {
        return 0
    }
    if (rounded > limit) {
        return limit
    }
    return rounded
}

// estimateLineAngle 由连通域像素二阶矩估计文本行倾角（弧度）；倾角超过 15 度视为非横排，
// 返回 0 不做旋转校正。
func estimateLineAngle(area: Int64, sumX: Float64, sumY: Float64, sumXX: Float64, sumYY: Float64, sumXY: Float64,
    scaleX: Float64, scaleY: Float64): Float64 {
    let n = Float64(area)
    let meanX = sumX / n
    let meanY = sumY / n
    let covXX = sumXX / n - meanX * meanX
    let covYY = sumYY / n - meanY * meanY
    let covXY = sumXY / n - meanX * meanY
    let angle = 0.5 * atan2(2.0 * covXY * scaleX * scaleY, covXX * scaleX * scaleX - covYY * scaleY * scaleY)
    var absAngle = angle
    if (absAngle < 0.0) {
        absAngle = -absAngle
    }
    if (absAngle > 0.26) {
        return 0.0
    }
    return angle
}

// extractBoxes 从 DB 概率图提取文本框：阈值化 + 8 邻域连通域 + 面积/边长/置信度过滤，
// 结果坐标映射回原图。
func extractBoxes(prob: Array<Float32>, mapW: Int64, mapH: Int64, srcW: Int64, srcH: Int64, det: DetInput): Array<DetBox> {
    let binThreshold = 0.2f32
    let boxThreshold = 0.45
    let minArea: Int64 = 10
    let minSide: Int64 = 3
    let visited = Array<Bool>(mapW * mapH, repeat: false)
    let stack = Array<Int64>(mapW * mapH, repeat: 0)
    let boxes = ArrayList<DetBox>()
    let scaleX = Float64(det.tensorW) / Float64(mapW) * Float64(srcW) / Float64(det.resizedW)
    let scaleY = Float64(det.tensorH) / Float64(mapH) * Float64(srcH) / Float64(det.resizedH)
    for (y0 in 0..mapH) {
        for (x0 in 0..mapW) {
            let start = y0 * mapW + x0
            if (visited[start] || prob[start] <= binThreshold) {
                continue
            }
            var top = 0
            stack[top] = start
            top++
            visited[start] = true
            var area: Int64 = 0
            var scoreSum: Float64 = 0.0
            var minX = x0
            var maxX = x0
            var minY = y0
            var maxY = y0
            var sumX: Float64 = 0.0
            var sumY: Float64 = 0.0
            var sumXX: Float64 = 0.0
            var sumYY: Float64 = 0.0
            var sumXY: Float64 = 0.0
            while (top > 0) {
                top--
                let cur = stack[top]
                let cx = cur % mapW
                let cy = cur / mapW
                area++
                scoreSum += Float64(prob[cur])
                let cxf = Float64(cx)
                let cyf = Float64(cy)
                sumX += cxf
                sumY += cyf
                sumXX += cxf * cxf
                sumYY += cyf * cyf
                sumXY += cxf * cyf
                if (cx < minX) {
                    minX = cx
                }
                if (cx > maxX) {
                    maxX = cx
                }
                if (cy < minY) {
                    minY = cy
                }
                if (cy > maxY) {
                    maxY = cy
                }
                for (ky in 0..3) {
                    for (kx in 0..3) {
                        if (kx == 1 && ky == 1) {
                            continue
                        }
                        let nx = cx + kx - 1
                        let ny = cy + ky - 1
                        if (nx < 0 || nx >= mapW || ny < 0 || ny >= mapH) {
                            continue
                        }
                        let ni = ny * mapW + nx
                        if (!visited[ni] && prob[ni] > binThreshold) {
                            visited[ni] = true
                            stack[top] = ni
                            top++
                        }
                    }
                }
            }
            let boxW = maxX - minX + 1
            let boxH = maxY - minY + 1
            let avg = scoreSum / Float64(area)
            if (area < minArea || boxW < minSide || boxH < minSide || boxW * 5 < boxH || avg < boxThreshold) {
                continue
            }
            let left = clampCoord(Float64(minX) * scaleX, srcW)
            let right = clampCoord(Float64(maxX + 1) * scaleX, srcW)
            let topCoord = clampCoord(Float64(minY) * scaleY, srcH)
            let bottomCoord = clampCoord(Float64(maxY + 1) * scaleY, srcH)
            let w = right - left
            let h = bottomCoord - topCoord
            if (w >= 1 && h >= 1) {
                let angle = estimateLineAngle(area, sumX, sumY, sumXX, sumYY, sumXY, scaleX, scaleY)
                boxes.add(DetBox(left, topCoord, w, h, avg, angle))
            }
        }
    }
    return boxes.toArray()
}

// detectWithSession 执行一次检测推理并返回检测框。
func detectWithSession(sess: Session, img: RgbImage): Array<DetBox> {
    let inputs = sess.inputs()
    let outputs = sess.outputs()
    if (inputs.size == 0 || outputs.size == 0) {
        throw Exception("模型缺少输入或输出张量")
    }
    let inName = inputs[0].name
    let outName = outputs[0].name
    let det = buildDetInput(img, 960, 32)
    println(
        "模型输入: " + inName + " " + tensorElementDataTypeName(inputs[0].dataType) + " 动态形状 -> 实际 [1, 3, " +
            det.tensorH.toString() + ", " + det.tensorW.toString() + "]")
    println(
        "预处理: 原图 " + img.width.toString() + "x" + img.height.toString() + " -> 缩放 " + det.resizedW.toString() +
            "x" + det.resizedH.toString() + " -> 补白张量 " + det.tensorW.toString() + "x" + det.tensorH.toString())
    let shape: Array<Int64> = [1, 3, det.tensorH, det.tensorW]
    let inputTensor = createTensor(shape, det.tensor)
    try {
        let feed = HashMap<String, Tensor>()
        feed.add(inName, inputTensor)
        let outNames: Array<String> = [outName]
        let result = sess.run(feed, Some(outNames))
        try {
            let outTensor = result.get(outName).getOrThrow()
            let outShape = outTensor.shape()
            let prob = tensorData<Float32>(outTensor)
            if (outShape.size != 4) {
                throw Exception("检测输出形状异常: 维度数 " + outShape.size.toString())
            }
            let mapH = outShape[2]
            let mapW = outShape[3]
            if (mapW <= 0 || mapH <= 0 || prob.size != mapW * mapH) {
                throw Exception(
                    "检测概率图尺寸异常: [" + outShape[0].toString() + ", " + outShape[1].toString() + ", " +
                        mapH.toString() + ", " + mapW.toString() + "] 数据长度 " + prob.size.toString())
            }
            var maxProb: Float32 = prob[0]
            var sumProb: Float64 = 0.0
            var overThreshold: Int64 = 0
            for (p in prob) {
                if (p > maxProb) {
                    maxProb = p
                }
                sumProb += Float64(p)
                if (p > 0.2f32) {
                    overThreshold++
                }
            }
            let meanProb = sumProb / Float64(prob.size)
            println(
                "模型输出: " + outName + " 形状 [" + outShape[0].toString() + ", " + outShape[1].toString() + ", " +
                    mapH.toString() + ", " + mapW.toString() + "] 概率最大 " + formatFixed3(Float64(maxProb)) +
                    " 均值 " + formatFixed3(meanProb) + " 超阈值(0.2)像素 " + overThreshold.toString())
            let boxes = extractBoxes(prob, mapW, mapH, img.width, img.height, det)
            println("检测到 " + boxes.size.toString() + " 个文本区域:")
            for (i in 0..boxes.size) {
                let b = boxes[i]
                println(
                    "  [" + (i + 1).toString() + "] x=" + b.left.toString() + " y=" + b.top.toString() + " w=" +
                        b.width.toString() + " h=" + b.height.toString() + " 置信度=" + formatFixed3(b.score))
            }
            return boxes
        } finally {
            for ((_, t) in result) {
                t.close()
            }
        }
    } finally {
        inputTensor.close()
    }
}

// runOcrDemo 运行 OCR 文本检测示例（验证 onnxruntime 仓颉绑定端到端推理）。
// 失败时抛出 Exception。
func runOcrDemo(modelPath: String, imagePath: ?String, recModelPath: ?String, dictPath: ?String, usePool: Bool,
    epName: String): Int64 {
    if (usePool) {
        let cfg = GlobalThreadPoolConfig()
        cfg.intraOpNumThreads = 2
        cfg.interOpNumThreads = 1
        initializeWithGlobalThreadPools(Some(cfg))
    } else {
        initialize()
    }
    var code: Int64 = 0
    try {
        println("ORT 版本: " + getVersion() + " (API " + apiVersion().toString() + ")")
        let providers = availableProviders()
        var providerLine = ""
        for (p in providers) {
            providerLine += p + " "
        }
        println("可用提供程序: " + providerLine)
        let img = if (let Some(p) <- imagePath) {
            println("输入图像: " + p)
            loadImage(p)
        } else {
            println("输入图像: 合成文档图像 640x480（未指定 PPM 图像路径）")
            buildSyntheticDocument()
        }
        let opts = newSessionOptions()
        var boxes: Array<DetBox> = []
        try {
            if (usePool) {
                opts.disablePerSessionThreads()
            }
            opts.setIntraOpNumThreads(2)
            if (epName != "") {
                opts.appendExecutionProvider(epName, HashMap<String, String>())
                println("执行提供程序: " + epName)
            }
            let sess = newSession(modelPath, Some(opts))
            try {
                boxes = detectWithSession(sess, img)
                if (boxes.size == 0) {
                    println("未检测到文本区域（模型推理已完成，可检查输入图像或阈值参数）")
                }
            } finally {
                sess.close()
            }
        } finally {
            opts.close()
        }
        if (boxes.size > 0) {
            runRecognitionIfConfigured(boxes, img, recModelPath, dictPath)
        }
    } catch (e: Exception) {
        println("错误: " + e.message)
        code = 1
    }
    shutdown()
    println("已关闭 ONNX Runtime 环境")
    return code
}

// runRecognitionIfConfigured 在提供 --rec 与 --dict 时对检测框执行识别并输出文本。
// 失败时抛出 Exception。
func runRecognitionIfConfigured(boxes: Array<DetBox>, img: RgbImage, recModelPath: ?String, dictPath: ?String): Unit {
    match (recModelPath) {
        case Some(recPath) => match (dictPath) {
            case Some(dictFile) =>
                let lines = recognizeBoxes(recPath, dictFile, img, boxes)
                println("识别文本:")
                for (line in lines) {
                    println(line.text)
                }
            case None => throw Exception("使用 --rec 时需同时提供 --dict 字典文件")
        }
        case None => match (dictPath) {
            case Some(_) => throw Exception("使用 --dict 时需同时提供 --rec 识别模型")
            case None => ()
        }
    }
}
