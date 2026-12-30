package onnxruntime

// ErrorCode 对应 C API 的 OrtErrorCode。
public type ErrorCode = Int32

public const ERROR_CODE_OK: ErrorCode = 0
public const ERROR_CODE_FAIL: ErrorCode = 1
public const ERROR_CODE_INVALID_ARGUMENT: ErrorCode = 2
public const ERROR_CODE_NO_SUCH_FILE: ErrorCode = 3
public const ERROR_CODE_NO_MODEL: ErrorCode = 4
public const ERROR_CODE_ENGINE_ERROR: ErrorCode = 5
public const ERROR_CODE_RUNTIME_EXCEPTION: ErrorCode = 6
public const ERROR_CODE_INVALID_PROTOBUF: ErrorCode = 7
public const ERROR_CODE_MODEL_LOADED: ErrorCode = 8
public const ERROR_CODE_NOT_IMPLEMENTED: ErrorCode = 9
public const ERROR_CODE_INVALID_GRAPH: ErrorCode = 10
public const ERROR_CODE_EP_FAIL: ErrorCode = 11

// errorCodeName 返回错误码名称。
public func errorCodeName(code: ErrorCode): String {
    match (code) {
        case 0 => "OK"
        case 1 => "Fail"
        case 2 => "InvalidArgument"
        case 3 => "NoSuchFile"
        case 4 => "NoModel"
        case 5 => "EngineError"
        case 6 => "RuntimeException"
        case 7 => "InvalidProtobuf"
        case 8 => "ModelLoaded"
        case 9 => "NotImplemented"
        case 10 => "InvalidGraph"
        case 11 => "EPFail"
        case _ => "ErrorCode(" + code.toString() + ")"
    }
}

// OrtException 表示 ONNX Runtime 相关错误。
// code 为 C API 返回的错误码，仓颉侧参数校验错误使用 ERROR_CODE_INVALID_ARGUMENT 或 ERROR_CODE_FAIL。
public class OrtException <: Exception {
    public let code: ErrorCode

    public init(code: ErrorCode, message: String) {
        super(message)
        this.code = code
    }

    public override func toString(): String {
        return "onnxruntime: " + errorCodeName(code) + ": " + message
    }
}

// checkStatus 把非空 OrtStatus 转为 OrtException 抛出，并释放状态对象。
func checkStatus(status: CPointer<Unit>): Unit {
    if (status.isNull()) {
        return
    }
    let code: ErrorCode = unsafe { RUNTIME.api.getErrorCode(status) }
    let msgPtr = unsafe { RUNTIME.api.getErrorMessage(status) }
    let msg = cStringToSj(msgPtr)
    unsafe { RUNTIME.api.releaseStatus(status) }
    throw OrtException(code, msg)
}

// wrapErr 为错误加上下文前缀，保留原始错误码。
func wrapErr(context: String, err: Exception): OrtException {
    if (let Some(oe) <- (err as OrtException)) {
        return OrtException(oe.code, "ort: " + context + ": " + oe.message)
    }
    return OrtException(ERROR_CODE_FAIL, "ort: " + context + ": " + err.message)
}

// rejectNUL 拒绝含 NUL 字节的字符串，避免 C 侧截断。
// 失败时抛出 OrtException。
func rejectNUL(value: String, context: String): Unit {
    for (b in value.toArray()) {
        if (b == 0) {
            throw OrtException(ERROR_CODE_INVALID_ARGUMENT, "ort: " + context + " contains NUL byte")
        }
    }
}
