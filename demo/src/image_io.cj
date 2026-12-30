package onnxruntime_demo

import std.fs.File

// 图像加载：PPM P6 直接解析；PNG/JPEG/WebP 等格式通过 macOS ImageIO/CoreGraphics 解码为 RGB。

foreign func CFDataCreate(allocator: CPointer<Unit>, bytes: CPointer<UInt8>, length: IntNative): CPointer<Unit>

foreign func CFRelease(cf: CPointer<Unit>): Unit

foreign func CGImageSourceCreateWithData(data: CPointer<Unit>, options: CPointer<Unit>): CPointer<Unit>

foreign func CGImageSourceCreateImageAtIndex(source: CPointer<Unit>, index: UIntNative, options: CPointer<Unit>): CPointer<Unit>

foreign func CGImageGetWidth(image: CPointer<Unit>): UIntNative

foreign func CGImageGetHeight(image: CPointer<Unit>): UIntNative

foreign func CGColorSpaceCreateDeviceRGB(): CPointer<Unit>

foreign func CGColorSpaceRelease(space: CPointer<Unit>): Unit

foreign func CGBitmapContextCreate(data: CPointer<Unit>, width: UIntNative, height: UIntNative,
    bitsPerComponent: UIntNative, bytesPerRow: UIntNative, space: CPointer<Unit>, bitmapInfo: UInt32): CPointer<Unit>

foreign func CGContextRelease(ctx: CPointer<Unit>): Unit

foreign func CGContextDrawImage(ctx: CPointer<Unit>, rect: CGRect, image: CPointer<Unit>): Unit

// CGRect 对应 CoreGraphics 的 CGRect（4 个 CGFloat，64 位平台为 Float64）。
@C
struct CGRect {
    var originX: Float64 = 0.0
    var originY: Float64 = 0.0
    var sizeWidth: Float64 = 0.0
    var sizeHeight: Float64 = 0.0
}

// loadImage 按扩展名加载图像：.ppm 走内置 PPM 解析，其余格式走系统图像解码。
// 失败时抛出 Exception。
func loadImage(path: String): RgbImage {
    if (path.endsWith(".ppm") || path.endsWith(".PPM")) {
        return readPpm(path)
    }
    return decodeNativeImage(path)
}

@When[os == "macOS"]
// decodeNativeImage 通过 ImageIO 解码 PNG/JPEG/WebP 等格式，绘制到 RGBA 位图上下文后转为 RGB。
// 失败时抛出 Exception。
func decodeNativeImage(path: String): RgbImage {
    let dataBytes = File.readFrom(path)
    let cfData = unsafe {
        let bytesHandle = acquireArrayRawData(dataBytes)
        try {
            CFDataCreate(CPointer<Unit>(), bytesHandle.pointer, IntNative(dataBytes.size))
        } finally {
            releaseArrayRawData(bytesHandle)
        }
    }
    if (cfData.isNull()) {
        throw Exception("图像数据转换失败: " + path)
    }
    try {
        let source = unsafe { CGImageSourceCreateWithData(cfData, CPointer<Unit>()) }
        if (source.isNull()) {
            throw Exception("无法识别图像格式: " + path)
        }
        try {
            let image = unsafe { CGImageSourceCreateImageAtIndex(source, 0, CPointer<Unit>()) }
            if (image.isNull()) {
                throw Exception("无法解码图像: " + path)
            }
            try {
                return drawImageToRgb(image, path)
            } finally {
                unsafe { CFRelease(image) }
            }
        } finally {
            unsafe { CFRelease(source) }
        }
    } finally {
        unsafe { CFRelease(cfData) }
    }
}

@When[os == "macOS"]
// drawImageToRgb 将 CGImage 绘制到 RGBA 位图上下文（白底合成），并转为 RgbImage。
// 失败时抛出 Exception。
func drawImageToRgb(image: CPointer<Unit>, path: String): RgbImage {
    let width = Int64(unsafe { CGImageGetWidth(image) })
    let height = Int64(unsafe { CGImageGetHeight(image) })
    if (width <= 0 || height <= 0) {
        throw Exception("图像尺寸非法: " + width.toString() + "x" + height.toString())
    }
    let bytesPerRow = width * 4
    let buffer = LibC.malloc<UInt8>(count: width * height * 4)
    if (buffer.isNull()) {
        throw Exception("图像缓冲区分配失败")
    }
    let space = unsafe { CGColorSpaceCreateDeviceRGB() }
    if (space.isNull()) {
        unsafe { LibC.free(buffer) }
        throw Exception("创建 RGB 色彩空间失败")
    }
    // kCGImageAlphaPremultipliedLast(1) | kCGBitmapByteOrder32Big(4 << 12) = RGBA 字节序
    let bitmapInfo: UInt32 = 1 | (4 << 12)
    let ctx = unsafe {
        CGBitmapContextCreate(CPointer<Unit>(buffer), UIntNative(width), UIntNative(height), 8, UIntNative(bytesPerRow),
            space, bitmapInfo)
    }
    if (ctx.isNull()) {
        unsafe {
            CGColorSpaceRelease(space)
            LibC.free(buffer)
        }
        throw Exception("创建位图上下文失败: " + path)
    }
    try {
        // 先填白（RGBA 全 255），透明像素在白底上合成。
        for (i in 0..(width * height * 4)) {
            unsafe { buffer.write(i, 255u8) }
        }
        var rect = CGRect()
        rect.originX = 0.0
        rect.originY = 0.0
        rect.sizeWidth = Float64(width)
        rect.sizeHeight = Float64(height)
        unsafe { CGContextDrawImage(ctx, rect, image) }
        let rgb = Array<UInt8>(width * height * 3, repeat: 0)
        for (y in 0..height) {
            // 位图上下文按 kCGBitmapByteOrder32Big 写入时，内存第 0 行即图像顶部。
            let srcY = y
            for (x in 0..width) {
                let srcIndex = srcY * bytesPerRow + x * 4
                let dstIndex = (y * width + x) * 3
                rgb[dstIndex] = unsafe { buffer.read(srcIndex) }
                rgb[dstIndex + 1] = unsafe { buffer.read(srcIndex + 1) }
                rgb[dstIndex + 2] = unsafe { buffer.read(srcIndex + 2) }
            }
        }
        return RgbImage(width, height, rgb)
    } finally {
        unsafe {
            CGContextRelease(ctx)
            CGColorSpaceRelease(space)
            LibC.free(buffer)
        }
    }
}

@When[os != "macOS"]
// decodeNativeImage 非 macOS 平台未接入系统图像解码，请使用 PPM 输入。
// 失败时抛出 Exception。
func decodeNativeImage(path: String): RgbImage {
    throw Exception("当前平台仅支持 PPM P6 输入（PNG/JPEG/WebP 解码仅 macOS 平台支持）: " + path)
}
