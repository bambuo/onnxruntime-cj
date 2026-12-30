# onnxruntime_demo

`onnxruntime-cj` 仓库的本地演示模块（包名 `onnxruntime_demo`，**不发布到中央仓**），
通过路径依赖引用同级库模块 `onnxruntime`，用于验证仓颉 ONNX Runtime 绑定的实际推理能力：

- `add_f32.onnx` 基础推理、模型元数据读取、`shutdown` 后再初始化行为验证
- 全局共享线程池模式与 CoreML / WebGPU 执行提供程序
- PP-OCRv6 文本检测 / 识别的真实模型端到端示例（支持 PNG/JPEG/WebP 图像）

## 构建与运行

在仓库根目录（workspace）执行，或先进入 `demo/` 目录：

```sh
export SDKROOT=$(xcrun --sdk macosx --show-sdk-path)   # macOS 链接必需
export ORT_LIB_PATH="/path/to/onnxruntime"             # ONNX Runtime 共享库或目录

# 默认：add_f32.onnx 推理演示（含元数据与 shutdown 验证）
cjpm run --name onnxruntime_demo
```

从 `demo/` 目录运行时可省略 `--name`：

```sh
cd demo
cjpm run
```

## 命令行选项

| 选项 | 说明 |
|------|------|
| `--threadpool` | 使用 `initializeWithGlobalThreadPools` 创建全局共享线程池，并对会话设置 `disablePerSessionThreads` |
| `--coreml` | 通过 CoreML 执行提供程序执行（macOS 上使用 Apple GPU / 神经引擎） |
| `--webgpu` | 通过 WebGPU 执行提供程序执行（注意提供程序名须为 `WebGPU`） |
| `--ocr <det.onnx> [image]` | 运行 PP-OCRv6 文本检测示例；`image` 省略时使用内置 640x480 合成文档图 |
| `--rec <rec.onnx>` | 配合 `--ocr` 启用文本识别（需同时提供 `--dict`） |
| `--dict <dict.txt>` | 配合 `--rec` 使用的 CTC 字符字典（与识别模型类别数须匹配） |

多个开关可组合使用，例如：

```sh
# 全局线程池 + CoreML
cjpm run --name onnxruntime_demo -- --threadpool --coreml

# WebGPU
cjpm run --name onnxruntime_demo -- --webgpu
```

## OCR 检测 / 识别示例

模型文件不入库，需要自备 PP-OCRv6 模型与字典（Apache-2.0 许可）：

- 检测模型：`PP-OCRv6_medium_det.onnx`
- 识别模型：`ppocrv6_medium_rec.onnx`
- 字典：`ppocrv6_dict.txt`

```sh
# 仅检测（合成图）
ORT_LIB_PATH=... cjpm run --name onnxruntime_demo -- \
  --ocr /path/to/PP-OCRv6_medium_det.onnx

# 检测 + 识别（可直接传 PNG / JPEG / WebP）
ORT_LIB_PATH=... cjpm run --name onnxruntime_demo -- \
  --ocr /path/to/PP-OCRv6_medium_det.onnx /path/to/image.png \
  --rec /path/to/ppocrv6_medium_rec.onnx \
  --dict /path/to/ppocrv6_dict.txt
```

示例流程：

1. **图像加载**：`.ppm` 使用内置 PPM P6 解析器；macOS 上其他图片由系统
   ImageIO / CoreGraphics 解码（支持 PNG / JPEG / WebP），转成 `RgbImage`
   （行优先 RGB 像素数组）。
2. **检测预处理**：长边不超过 960 的等比缩放 → 右/下白底补白到 32 的倍数 →
   ImageNet 归一化（BGR 平面）→ CHW `[1, 3, H, W]` 张量。
3. **检测推理与后处理**：ORT 输出概率图 → 0.2 阈值二值化 → 8 邻域连通域 →
   面积/边长/置信度过滤 → 倾角估计 → 映射回原图坐标。
4. **识别预处理**：检测框外扩（`max(2, 高度×2/3)`）、按倾角旋转采样、双线性缩放到
   固定高度 48、归一化 `(x/255-0.5)/0.5`、BGR 平面 `[1, 3, 48, W]`。
5. **识别推理与解码**：识别模型输出 `[1, 时间步, 类别]` → 贪心 CTC 解码（blank 类 0、
   连续重复合并、空格类为最后一类），字典 18708 字符 + blank + 空格共 18710 类。
6. **阅读顺序**：按视觉行从上到下、行内从左到右输出文本框与识别文本。

### 图像格式支持

- **PPM P6**（二进制 RGB，maxval=255）：内置解析，跨平台；
- **PNG / JPEG / WebP**：macOS 通过 CFFI 调用系统 ImageIO/CoreGraphics 直接解码，
  `demo/cjpm.toml` 已配置链接选项
  `-framework ImageIO -framework CoreGraphics -framework CoreFoundation`；
- 非 macOS 平台未接入系统图像解码，仅支持 PPM 输入。

## 源码结构

```
demo/
├── cjpm.toml
├── README.md
└── src/
    ├── main.cj            入口：选项解析、add_f32 推理演示与 shutdown 验证
    ├── ocr.cj             OCR 主流程：图像预处理、检测推理、DB 后处理、结果输出
    ├── ocr_recognize.cj   字典加载、检测框裁剪/旋转校正、rec 推理、CTC 解码、阅读顺序排序
    └── image_io.cj        图像加载：PPM 内置解析 + macOS ImageIO/CoreGraphics 解码
```

## 说明

- 本模块仅用于本地验证 `onnxruntime` 库功能，不属于中央仓发布内容；
  发布包只有 `onnxruntime` 库模块（`cd onnxruntime && cjpm bundle/publish`）。
- 模型文件、测试图像、`target/` 等均不入库。
- 许可：MIT（见根目录 `LICENSE`）。
