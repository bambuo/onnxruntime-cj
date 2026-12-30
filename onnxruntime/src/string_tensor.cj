package onnxruntime

// createStringTensor 创建包含字符串数据的张量。
// 失败时抛出 OrtException（或经 wrapErr 包装）。
public func createStringTensor(shape: Array<Int64>, data: Array<String>): Tensor {
    return Tensor.fromStrings(shape, data)
}

// stringData 读取字符串张量中的数据。张量不是字符串类型时抛出异常。
// 失败时抛出 OrtException（或经 wrapErr 包装）。
public func stringData(t: Tensor): Array<String> {
    return t.stringData()
}
