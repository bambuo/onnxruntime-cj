package onnxruntime_demo

import onnxruntime.*
import std.collection.{ArrayList, HashMap}
import std.fs.File
import std.math.{atan2, cos, exp, sin}

// 文本识别（PP-OCRv6 medium rec）：字典加载、检测框裁剪 + 缩放归一化、rec 推理与 CTC 解码。

// DictTable 保存 PP-OCRv6 的 CTC 字典：类别 0 为 blank，1..n 为字典字符，最后一个类别为空格。
class DictTable {
    let chars: Array<String>

    init(chars: Array<String>) {
        this.chars = chars
    }

    static func load(path: String): DictTable {
        let data = File.readFrom(path)
        let entries = ArrayList<String>()
        var start = 0
        if (data.size >= 3 && data[0] == 0xEFu8 && data[1] == 0xBBu8 && data[2] == 0xBFu8) {
            start = 3
        }
        var i = start
        while (i <= data.size) {
            if (i == data.size || data[i] == 10) {
                var end = i
                if (end > start && data[end - 1] == 13) {
                    end--
                }
                if (end > start) {
                    let seg = Array<UInt8>(end - start, repeat: 0)
                    for (k in 0..(end - start)) {
                        seg[k] = data[start + k]
                    }
                    entries.add(String.fromUtf8(seg))
                }
                start = i + 1
            }
            i++
        }
        if (entries.size == 0) {
            throw Exception("字典文件为空: " + path)
        }
        let table = ArrayList<String>()
        table.add("")
        for (e in entries) {
            table.add(e)
        }
        table.add(" ")
        return DictTable(table.toArray())
    }

    func size(): Int64 {
        return chars.size
    }

    func spaceIndex(): Int64 {
        return chars.size - 1
    }

    func charAt(index: Int64): String {
        return chars[index]
    }
}

// RecLine 保存单行识别输入张量（CHW，BGR 通道序，高度固定 48）。
class RecLine {
    let tensor: Array<Float32>
    let width: Int64

    init(tensor: Array<Float32>, width: Int64) {
        this.tensor = tensor
        this.width = width
    }
}

// OcrLine 保存一行的检测框与识别结果。
class OcrLine {
    let box: DetBox
    let text: String
    let score: Float64

    init(box: DetBox, text: String, score: Float64) {
        this.box = box
        this.text = text
        this.score = score
    }
}

// minInt 返回两个 Int64 的较小值。
func minInt(a: Int64, b: Int64): Int64 {
    if (a < b) {
        return a
    }
    return b
}

// clampFloat 将浮点数裁剪到 [lo, hi]。
func clampFloat(v: Float64, lo: Float64, hi: Float64): Float64 {
    if (v < lo) {
        return lo
    }
    if (v > hi) {
        return hi
    }
    return v
}

// pixelAt 返回原图 (x, y) 处的 RGB 值。
func pixelAt(img: RgbImage, x: Int64, y: Int64): (Float64, Float64, Float64) {
    let p = (y * img.width + x) * 3
    return (Float64(img.pixels[p]), Float64(img.pixels[p + 1]), Float64(img.pixels[p + 2]))
}

// buildRecLine 按检测框（含少量外扩）裁剪原图，双线性缩放到固定高度 48，
// 归一化 (x/255 - 0.5) / 0.5 后按 BGR 平面布局输出 CHW 张量。
// 失败时抛出 Exception。
func buildRecLine(img: RgbImage, box: DetBox): RecLine {
    let pad = maxInt(2, box.height * 2 / 3)
    let paddedW = Float64(box.width) + 2.0 * Float64(pad)
    let paddedH = Float64(box.height) + 2.0 * Float64(pad)
    if (paddedW <= 0.0 || paddedH <= 0.0) {
        throw Exception("文本框尺寸非法: " + box.width.toString() + "x" + box.height.toString())
    }
    let height: Int64 = 48
    var width = Int64(Float64(height) * paddedW / paddedH + 0.5)
    if (width < 160) {
        width = 160
    }
    if (width > 3200) {
        width = 3200
    }
    let centerX = Float64(box.left) + Float64(box.width) / 2.0 - 0.5
    let centerY = Float64(box.top) + Float64(box.height) / 2.0 - 0.5
    let cosA = cos(box.angle)
    let sinA = sin(box.angle)
    let maxX = Float64(img.width - 1)
    let maxY = Float64(img.height - 1)
    let plane = width * height
    let tensor = Array<Float32>(3 * plane, repeat: 0.0f32)
    for (y in 0..height) {
        let v = (Float64(y) + 0.5) / Float64(height) * paddedH - paddedH / 2.0
        for (x in 0..width) {
            let u = (Float64(x) + 0.5) / Float64(width) * paddedW - paddedW / 2.0
            let sx = clampFloat(centerX + u * cosA + v * sinA, 0.0, maxX)
            let sy = clampFloat(centerY - u * sinA + v * cosA, 0.0, maxY)
            let ix0 = Int64(sx)
            let iy0 = Int64(sy)
            let ix1 = minInt(ix0 + 1, img.width - 1)
            let iy1 = minInt(iy0 + 1, img.height - 1)
            let wx = sx - Float64(ix0)
            let wy = sy - Float64(iy0)
            let (r00, g00, b00) = pixelAt(img, ix0, iy0)
            let (r10, g10, b10) = pixelAt(img, ix1, iy0)
            let (r01, g01, b01) = pixelAt(img, ix0, iy1)
            let (r11, g11, b11) = pixelAt(img, ix1, iy1)
            let w00 = (1.0 - wx) * (1.0 - wy)
            let w10 = wx * (1.0 - wy)
            let w01 = (1.0 - wx) * wy
            let w11 = wx * wy
            let r = r00 * w00 + r10 * w10 + r01 * w01 + r11 * w11
            let g = g00 * w00 + g10 * w10 + g01 * w01 + g11 * w11
            let b = b00 * w00 + b10 * w10 + b01 * w01 + b11 * w11
            let idx = y * width + x
            tensor[idx] = Float32((b / 255.0 - 0.5) / 0.5)
            tensor[plane + idx] = Float32((g / 255.0 - 0.5) / 0.5)
            tensor[2 * plane + idx] = Float32((r / 255.0 - 0.5) / 0.5)
        }
    }
    return RecLine(tensor, width)
}

// decodeCtc 对识别输出 [1, 时间步, 类别] 做贪心 CTC 解码。
// 输出为概率时直接使用最大类概率；若检测到行和明显偏离 1，按 logits 做数值稳定归一化。
// 失败时抛出 Exception。
func decodeCtc(probs: Array<Float32>, timesteps: Int64, classes: Int64, table: DictTable): (String, Float64) {
    if (classes != table.size()) {
        throw Exception("识别模型类别数 " + classes.toString() + " 与字典类别数 " + table.size().toString() +
            " 不一致")
    }
    if (probs.size < timesteps * classes) {
        throw Exception("识别输出长度不足: " + probs.size.toString())
    }
    var firstRowSum = 0.0
    for (c in 0..classes) {
        firstRowSum += Float64(probs[c])
    }
    let isLogits = firstRowSum < 0.7 || firstRowSum > 1.3
    var text = ""
    var scoreSum = 0.0
    var kept: Int64 = 0
    var previous: Int64 = -1
    for (t in 0..timesteps) {
        let base = t * classes
        var best: Int64 = 0
        var bestValue = Float64(probs[base])
        for (c in 1..classes) {
            let v = Float64(probs[base + c])
            if (v > bestValue) {
                bestValue = v
                best = c
            }
        }
        if (isLogits) {
            var sumExp = 0.0
            for (c in 0..classes) {
                sumExp += exp(Float64(probs[base + c]) - bestValue)
            }
            bestValue = 1.0 / sumExp
        }
        if (best != 0 && best != previous) {
            if (best == table.spaceIndex()) {
                text += " "
            } else {
                text += table.charAt(best)
            }
            scoreSum += bestValue
            kept++
        }
        previous = best
    }
    let score = if (kept > 0) {
        scoreSum / Float64(kept)
    } else {
        0.0
    }
    return (text, score)
}

// recognizeBox 对单个检测框执行识别模型推理并解码文本。
// 失败时抛出 Exception。
func recognizeBox(recSess: Session, inName: String, outName: String, img: RgbImage, box: DetBox, table: DictTable): (String, 
    Float64) {
    let line = buildRecLine(img, box)
    let shape: Array<Int64> = [1, 3, 48, line.width]
    let inputTensor = createTensor(shape, line.tensor)
    try {
        let feed = HashMap<String, Tensor>()
        feed.add(inName, inputTensor)
        let outNames: Array<String> = [outName]
        let result = recSess.run(feed, Some(outNames))
        try {
            let outTensor = result.get(outName).getOrThrow()
            let outShape = outTensor.shape()
            if (outShape.size != 3) {
                throw Exception("识别输出维度异常: " + outShape.size.toString())
            }
            let timesteps = outShape[1]
            let classes = outShape[2]
            let probs = tensorData<Float32>(outTensor)
            return decodeCtc(probs, timesteps, classes, table)
        } finally {
            for ((_, t) in result) {
                t.close()
            }
        }
    } finally {
        inputTensor.close()
    }
}

// orderBoxes 按阅读顺序排列检测框：按视觉行从上到下，行内从左到右。
func orderBoxes(boxes: Array<DetBox>): Array<DetBox> {
    let sorted = ArrayList<DetBox>()
    for (b in boxes) {
        sorted.add(b)
    }
    // 先按垂直中心点排序（插入排序）。
    let arr = sorted.toArray()
    for (i in 1..arr.size) {
        let cur = arr[i]
        let curMid = cur.top * 2 + cur.height
        var j = i - 1
        while (j >= 0 && arr[j].top * 2 + arr[j].height > curMid) {
            arr[j + 1] = arr[j]
            j--
        }
        arr[j + 1] = cur
    }
    // 按行分组，行内按 left 排序。
    let result = ArrayList<DetBox>()
    var i = 0
    while (i < arr.size) {
        let row = ArrayList<DetBox>()
        let rowRef = arr[i]
        let rowMid = Float64(rowRef.top * 2 + rowRef.height) / 2.0
        row.add(rowRef)
        var j = i + 1
        while (j < arr.size) {
            let mid = Float64(arr[j].top * 2 + arr[j].height) / 2.0
            let tolerance = Float64(maxInt(rowRef.height, arr[j].height)) * 0.6 + 2.0
            var diff = mid - rowMid
            if (diff < 0.0) {
                diff = -diff
            }
            if (diff > tolerance) {
                break
            }
            row.add(arr[j])
            j++
        }
        let rowArr = row.toArray()
        for (a in 1..rowArr.size) {
            let cur = rowArr[a]
            var k = a - 1
            while (k >= 0 && rowArr[k].left > cur.left) {
                rowArr[k + 1] = rowArr[k]
                k--
            }
            rowArr[k + 1] = cur
        }
        for (b in rowArr) {
            result.add(b)
        }
        i = j
    }
    return result.toArray()
}

// recognizeBoxes 按阅读顺序对全部检测框执行识别。
// 失败时抛出 Exception。
func recognizeBoxes(recModelPath: String, dictPath: String, img: RgbImage, boxes: Array<DetBox>): Array<OcrLine> {
    let table = DictTable.load(dictPath)
    let recOpts = newSessionOptions()
    try {
        recOpts.setIntraOpNumThreads(2)
        let recSess = newSession(recModelPath, Some(recOpts))
        try {
            let inputs = recSess.inputs()
            let outputs = recSess.outputs()
            if (inputs.size == 0 || outputs.size == 0) {
                throw Exception("识别模型缺少输入或输出张量")
            }
            let inName = inputs[0].name
            let outName = outputs[0].name
            println("识别模型: 输入 " + inName + "，输出 " + outName + "，字典类别数 " + table.size().toString())
            let ordered = orderBoxes(boxes)
            let lines = ArrayList<OcrLine>()
            for (i in 0..ordered.size) {
                let box = ordered[i]
                let (text, score) = recognizeBox(recSess, inName, outName, img, box, table)
                lines.add(OcrLine(box, text, score))
                println(
                    "  [" + (i + 1).toString() + "] x=" + box.left.toString() + " y=" + box.top.toString() + " w=" +
                        box.width.toString() + " h=" + box.height.toString() + " 识别=\"" + text + "\" 置信度=" +
                        formatFixed3(score))
            }
            return lines.toArray()
        } finally {
            recSess.close()
        }
    } finally {
        recOpts.close()
    }
}
