# onnxruntime-cj

仓颉（Cangjie 1.2.1）版 ONNX Runtime C API 绑定：workspace 包含可发布的库模块
`onnxruntime` 与演示模块 `demo`。

## 模块

| 模块 | 包名 | 说明 |
|------|------|------|
| `onnxruntime` | `onnxruntime` | ONNX Runtime C API 绑定库（运行时 dlopen + `OrtApi` 槽位表、类型安全张量/会话、`Resource` 句柄） |
| `demo` | `onnxruntime_demo` | 推理演示可执行程序（不发布） |

## 文档

- 库使用说明、API 概览与设计说明：[onnxruntime/README.md](onnxruntime/README.md)
- 演示程序用法与 OCR 示例说明：[demo/README.md](demo/README.md)

## 工程结构

```
onnxruntime-cj/
├── cjpm.toml          [workspace] 成员：onnxruntime、demo
├── onnxruntime/       库模块（cjpm.toml / README.md / LICENSE / src / testdata）
└── demo/              演示模块（cjpm.toml / README.md / src）
```

## 用法

```cangjie
import onnxruntime.*
import std.collection.HashMap

main(): Int64 {
    initialize()
    let a = Tensor.create([2, 3], [1.0f32, 2.0f32, 3.0f32, 4.0f32, 5.0f32, 6.0f32])
    let b = Tensor.create([2, 3], [10.0f32, 20.0f32, 30.0f32, 40.0f32, 50.0f32, 60.0f32])
    let inputs = HashMap<String, Tensor>()
    inputs.add("A", a)
    inputs.add("B", b)
    try (sess = Session.open("model.onnx", None)) {
        let results = sess.run(inputs)
        let out = results.get("C").getOrThrow()
        println(tensorData<Float32>(out)[0])
        for ((_, t) in results) { t.close() }
    }
    a.close()
    b.close()
    shutdown()
    return 0
}
```

## 构建与测试

```sh
export SDKROOT=$(xcrun --sdk macosx --show-sdk-path)   # 链接必需
export ORT_LIB_PATH="/path/to/onnxruntime"             # ONNX Runtime 共享库或目录

cjpm build                                            # workspace 内全部模块
cjpm test                                             # 73 个单元测试
ORT_LIB_PATH=... cjpm run --name onnxruntime_demo     # 推理演示程序
```

### OCR 文本检测/识别示例（仅本地验证 ORT 功能，不发布）

`demo` 附带 `--ocr` 模式，用 PP-OCRv6 检测模型（`PP-OCRv6_medium_det.onnx`）与
可选的识别模型（`ppocrv6_medium_rec.onnx` + `ppocrv6_dict.txt`）验证仓颉绑定对真实模型
的端到端推理（模型文件不入库，需自备）：

```sh
# 仅检测：使用内置合成文档图像（640x480）
ORT_LIB_PATH=... cjpm run --name onnxruntime_demo -- \
  --ocr /path/to/PP-OCRv6_medium_det.onnx

# 仅检测：指定图像（PNG/JPEG/WebP 等，macOS 由 ImageIO 直接解码；亦支持 PPM P6）
ORT_LIB_PATH=... cjpm run --name onnxruntime_demo -- \
  --ocr /path/to/PP-OCRv6_medium_det.onnx /path/to/image.png

# 检测 + 识别（输出逐行文本）
ORT_LIB_PATH=... cjpm run --name onnxruntime_demo -- \
  --ocr /path/to/PP-OCRv6_medium_det.onnx /path/to/image.png \
  --rec /path/to/ppocrv6_medium_rec.onnx --dict /path/to/ppocrv6_dict.txt
```

示例流程：等比缩放（长边上限 960）+ 白底补白到 32 倍数 + ImageNet 归一化（BGR 平面）
→ 检测 ORT 推理输出概率图 → 阈值化与 8 邻域连通域提取文本框（含倾角估计）；
识别阶段对每个框外扩裁剪、按倾角旋转校正、双线性缩放到高 48 的 BGR 张量 → 识别 ORT
推理 → CTC 贪心解码（blank/重复合并，字典 18708 字符 + blank + 空格共 18710 类）。
图像输入：macOS 上示例通过 ImageIO/CoreGraphics 直接解码 PNG/JPEG/WebP（demo 模块
链接 `-framework ImageIO -framework CoreGraphics -framework CoreFoundation`），
PPM P6 由内置解析器处理（跨平台）；非 macOS 平台回退为仅支持 PPM。
此示例只放在不发布的 `demo` 模块中，不随库发布到中央仓。

## 版本策略

中央仓/cjpm 对 `version` 的校验只接受 `X.Y.Z` 三段数字（pre-release `-rc` 与
build metadata `+build` 均被拒绝，实测）。采用 CalVer 点分 + tag 追溯：

- `version = "0.YYYYMMDD.N"` —— 日期进次版本号，N 为当天发布序号（如 `0.20261230.1`）；
- `tag = ["<git 短哈希>", "YYYYMMDD"]` —— 提交哈希与日期进 meta-data 的 tag 字段，
  产物与源码 commit 一一对应（当前 `tag` 指向发布源码 commit `a1cb531`）；
- 同模块名 + 版本只能发布一次，重发必须递增 N。

## 发布到仓颉中心仓

1. 在中心仓（`https://pkg.cangjie-lang.cn`）个人中心创建 API Token，在项目根放置
   `cangjie-repo.toml`（`[repository.home]` 的 `registry` 与 `token`；已在 `.gitignore`，勿提交）；
2. cjpm 只读取**当前模块目录**的 `cangjie-repo.toml`，发布前把该文件复制进 `onnxruntime/`；
3. `cd onnxruntime && cjpm bundle` 检查制品（模块根 `README.md` 为硬性要求；
   `cjpm.toml` 的 `license` 必须为数组 `["MIT"]`，`repository` 进 meta-data；
   模块根 `LICENSE` 随包打入）；
4. `cd onnxruntime && cjpm publish`（内部会跑测试与 cjlint 强制规则检查）；
   新发布包索引约 1 分钟后生效，期间下游解析 404 属正常，等待重试；
5. 库发布后，`demo` 的依赖可由 `{ path = "../onnxruntime" }` 切换为中央仓版本
   `onnxruntime = "0.20261230.1"`（`cjpm bundle` 拒绝 path 依赖格式）。

## 许可

MIT（见 LICENSE 与 onnxruntime/LICENSE）
