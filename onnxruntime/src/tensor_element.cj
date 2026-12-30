package onnxruntime

// ── 张量元素接口 ────────────────────────────────────────────

// TensorElement 约束可直接映射到 ONNX 张量元素的仓颉类型。
public interface TensorElement {
    static func dtype(): TensorElementDataType
}

// cjlint-ignore -start !G.ITF.02 内置类型无法在定义处实现接口
extend Bool <: TensorElement {
    public static func dtype(): TensorElementDataType {
        TENSOR_ELEMENT_DATA_TYPE_BOOL
    }
}

extend Int8 <: TensorElement {
    public static func dtype(): TensorElementDataType {
        TENSOR_ELEMENT_DATA_TYPE_INT8
    }
}

extend UInt8 <: TensorElement {
    public static func dtype(): TensorElementDataType {
        TENSOR_ELEMENT_DATA_TYPE_UINT8
    }
}

extend Int16 <: TensorElement {
    public static func dtype(): TensorElementDataType {
        TENSOR_ELEMENT_DATA_TYPE_INT16
    }
}

extend UInt16 <: TensorElement {
    public static func dtype(): TensorElementDataType {
        TENSOR_ELEMENT_DATA_TYPE_UINT16
    }
}

extend Int32 <: TensorElement {
    public static func dtype(): TensorElementDataType {
        TENSOR_ELEMENT_DATA_TYPE_INT32
    }
}

extend UInt32 <: TensorElement {
    public static func dtype(): TensorElementDataType {
        TENSOR_ELEMENT_DATA_TYPE_UINT32
    }
}

extend Int64 <: TensorElement {
    public static func dtype(): TensorElementDataType {
        TENSOR_ELEMENT_DATA_TYPE_INT64
    }
}

extend UInt64 <: TensorElement {
    public static func dtype(): TensorElementDataType {
        TENSOR_ELEMENT_DATA_TYPE_UINT64
    }
}

extend Float32 <: TensorElement {
    public static func dtype(): TensorElementDataType {
        TENSOR_ELEMENT_DATA_TYPE_FLOAT32
    }
}

extend Float64 <: TensorElement {
    public static func dtype(): TensorElementDataType {
        TENSOR_ELEMENT_DATA_TYPE_FLOAT64
    }
}
// cjlint-ignore -end
