package onnxruntime

// ── 张量元素数据类型 ──────────────────────────────────────────

// TensorElementDataType 表示张量元素的数据类型，取值与 C API 的
// ONNXTensorElementDataType 一致。使用 Int32 类型别名与常量。
public type TensorElementDataType = Int32

public const TENSOR_ELEMENT_DATA_TYPE_UNDEFINED: TensorElementDataType = 0
public const TENSOR_ELEMENT_DATA_TYPE_FLOAT32: TensorElementDataType = 1
public const TENSOR_ELEMENT_DATA_TYPE_UINT8: TensorElementDataType = 2
public const TENSOR_ELEMENT_DATA_TYPE_INT8: TensorElementDataType = 3
public const TENSOR_ELEMENT_DATA_TYPE_UINT16: TensorElementDataType = 4
public const TENSOR_ELEMENT_DATA_TYPE_INT16: TensorElementDataType = 5
public const TENSOR_ELEMENT_DATA_TYPE_INT32: TensorElementDataType = 6
public const TENSOR_ELEMENT_DATA_TYPE_INT64: TensorElementDataType = 7
public const TENSOR_ELEMENT_DATA_TYPE_STRING: TensorElementDataType = 8
public const TENSOR_ELEMENT_DATA_TYPE_BOOL: TensorElementDataType = 9
public const TENSOR_ELEMENT_DATA_TYPE_FLOAT16: TensorElementDataType = 10
public const TENSOR_ELEMENT_DATA_TYPE_FLOAT64: TensorElementDataType = 11
public const TENSOR_ELEMENT_DATA_TYPE_UINT32: TensorElementDataType = 12
public const TENSOR_ELEMENT_DATA_TYPE_UINT64: TensorElementDataType = 13
public const TENSOR_ELEMENT_DATA_TYPE_B_FLOAT16: TensorElementDataType = 16

// tensorElementDataTypeName 返回数据类型名称。
public func tensorElementDataTypeName(t: TensorElementDataType): String {
    match (t) {
        case 0 => "Undefined"
        case 1 => "Float32"
        case 2 => "Uint8"
        case 3 => "Int8"
        case 4 => "Uint16"
        case 5 => "Int16"
        case 6 => "Int32"
        case 7 => "Int64"
        case 8 => "String"
        case 9 => "Bool"
        case 10 => "Float16"
        case 11 => "Float64"
        case 12 => "Uint32"
        case 13 => "Uint64"
        case 16 => "BFloat16"
        case _ => "Unknown"
    }
}

// ── 图优化级别 ──────────────────────────────────────────────

// GraphOptimizationLevel 控制计算图优化级别。
public type GraphOptimizationLevel = Int32

public const GRAPH_OPTIMIZATION_LEVEL_DISABLE_ALL: GraphOptimizationLevel = 0
public const GRAPH_OPTIMIZATION_LEVEL_BASIC: GraphOptimizationLevel = 1
public const GRAPH_OPTIMIZATION_LEVEL_EXTENDED: GraphOptimizationLevel = 2
public const GRAPH_OPTIMIZATION_LEVEL_ALL: GraphOptimizationLevel = 99

// ── 执行模式 ────────────────────────────────────────────────

// ExecutionMode 决定独立算子按顺序还是并行执行。
public type ExecutionMode = Int32

public const EXECUTION_MODE_SEQUENTIAL: ExecutionMode = 0
public const EXECUTION_MODE_PARALLEL: ExecutionMode = 1

// ── 日志级别 ────────────────────────────────────────────────

// LogLevel 与 C API 的 OrtLoggingLevel 对应。
public type LogLevel = Int32

public const LOG_LEVEL_VERBOSE: LogLevel = 0
public const LOG_LEVEL_INFO: LogLevel = 1
public const LOG_LEVEL_WARNING: LogLevel = 2
public const LOG_LEVEL_ERROR: LogLevel = 3
public const LOG_LEVEL_FATAL: LogLevel = 4

// logLevelName 返回日志级别名称。
public func logLevelName(l: LogLevel): String {
    match (l) {
        case 0 => "Verbose"
        case 1 => "Info"
        case 2 => "Warning"
        case 3 => "Error"
        case 4 => "Fatal"
        case _ => "LogLevel(" + l.toString() + ")"
    }
}

// ── 分配器与内存类型 ────────────────────────────────────────

// AllocatorType 对应 C API 的 OrtAllocatorType。
public type AllocatorType = Int32

public const ALLOCATOR_TYPE_INVALID: AllocatorType = -1
public const ALLOCATOR_TYPE_DEVICE: AllocatorType = 0
public const ALLOCATOR_TYPE_ARENA: AllocatorType = 1

// MemType 对应 C API 的 OrtMemType。
public type MemType = Int32

public const MEM_TYPE_CPU_INPUT: MemType = -2
public const MEM_TYPE_CPU: MemType = -1
public const MEM_TYPE_DEFAULT: MemType = 0

// elemSize 返回数据类型的元素字节数，未知类型返回 0。
func elemSize(dt: TensorElementDataType): Int64 {
    match (dt) {
        case 2 | 3 | 9 => 1 // Uint8, Int8, Bool
        case 4 | 5 | 10 | 16 => 2 // Uint16, Int16, Float16, BFloat16
        case 6 | 12 | 1 => 4 // Int32, Uint32, Float32
        case 7 | 13 | 11 => 8 // Int64, Uint64, Float64
        case _ => 0
    }
}

// shapeElementCount 计算形状的元素总数。形状不合法（负数或溢出）返回 -1。
// 空形状（标量）的元素总数为 1。
func shapeElementCount(shape: Array<Int64>): Int64 {
    if (shape.size == 0) {
        return 1
    }
    var count: Int64 = 1
    for (d in shape) {
        if (d < 0) {
            return -1
        }
        if (d != 0 && count > Int64.Max / d) {
            return -1
        }
        count *= d
    }
    return count
}

// copyShape 返回形状数组的副本。
func copyShape(shape: Array<Int64>): Array<Int64> {
    return shape.clone()
}
