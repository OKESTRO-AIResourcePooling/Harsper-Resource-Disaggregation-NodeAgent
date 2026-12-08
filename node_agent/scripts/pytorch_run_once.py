#!/usr/bin/env python3
# WBS E2E-07 (docs/tests/CAT_DOG_E2E_GAP_ANALYSIS.md): PyTorch model execution
# helper, invoked as a one-shot subprocess by RealCudaBackend::execute_engine()
# -- same shape as node_agent/scripts/trt_run_once.py (WBS 15.4), reusing the
# exact same byte-relay protocol so no C++ changes beyond picking this script
# were needed (see real_cuda_backend.cpp's register_engine()/execute_engine()).
#
# Model format: TorchScript (torch.jit.save), uploaded as-is via AssetRegister's
# `blob` with framework="pytorch". TorchScript is self-contained (architecture
# + weights together, loadable with plain `torch.jit.load()` -- no model class
# needs to exist on the node side), unlike a bare state_dict which would.
#
# Fixed shape PoC limitation (documented, not guessed): input is always
# 1x3x224x224 float32 (standard ImageNet-style preprocessing shape), matching
# this project's existing "every opcode assumes float32" convention
# (OP_VECTOR_ADD/OP_TRT_ENGINE_EXECUTE's own comments). Output shape is
# whatever the model actually produces for that input -- read from the real
# forward pass result, never hardcoded/assumed, and checked against the
# caller-supplied output_len exactly the way trt_run_once.py checks TensorRT
# binding sizes.
#
# Usage:
#   pytorch_run_once.py --validate <model_file>
#     Loads the TorchScript module and runs one dummy all-zeros forward pass
#     at the fixed input shape, to fail fast (WBS 15.4's "Engine preload"
#     pattern) at AssetRegister time rather than on first real Execute().
#   pytorch_run_once.py <model_file> <output_len_bytes> -- <input_file>
#     Exactly one input, exactly one output (this PoC's Cat/Dog classifier
#     shape) -- input tensor bytes come from the file; output tensor bytes
#     are written to stdout.
#
#   --timing-out <path> (PERF-08, optional, works with either mode above):
#     writes {"model_load_ms": ..., "forward_ms": ...} to <path> as JSON.
#     stdout's raw output-byte contract is unchanged -- timing never goes to
#     stdout, only to this separate file (real_cuda_backend.cpp's
#     execute_engine() reads it back after the subprocess exits).
import json
import sys
import time

import torch
# Object Detection & Localization 테스트(WBS, tests/e2e/object_detect)가 쓰는 모델은
# torchvision의 custom op(torchvision::nms 등)를 TorchScript가 resolve하려면 torch.jit.load()
# 전에 반드시 import torchvision이 먼저 실행돼 있어야 한다(실측 확인 -- 안 하면 "Unknown builtin
# op: torchvision::nms"로 로드 자체가 실패함). Cat/Dog 분류기(순수 torch만 사용)는 이 import가
# 있어도 영향 없음 -- 두 모델 다 이 한 스크립트를 공유하므로 조건부로 만들지 않고 항상 import.
import torchvision  # noqa: F401

# Fixed shape PoC limitation이었던 것을 WBS(Object Detection 테스트, 2026-11-03)에서 configurable
# 하게 확장 -- Cat/Dog 분류기는 여전히 기본값 (1,3,224,224)를 그대로 쓰고(하위호환, 변경 없음),
# 새 모델처럼 다른 입력 크기가 필요하면 호출자가 --input-shape로 명시한다(real_cuda_backend.cpp가
# AssetRegister의 framework 문자열에 실려온 "pytorch:N,C,H,W" 접미사를 파싱해 전달 -- AssetEntry.
# framework는 원래부터 "carried through unvalidated -- purely informational"이라 이 용도로
# 확장하는 게 자연스러움).
DEFAULT_INPUT_SHAPE = (1, 3, 224, 224)


def fail(msg):
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def load_model(model_file, timing):
    t0 = time.perf_counter()
    model = torch.jit.load(model_file, map_location="cuda")
    model.eval()
    timing["model_load_ms"] = (time.perf_counter() - t0) * 1000.0
    return model


def write_timing(timing_out, timing):
    if not timing_out:
        return
    with open(timing_out, "w") as f:
        json.dump(timing, f)


def validate(model_file, timing_out, input_shape):
    timing = {}
    model = load_model(model_file, timing)
    dummy = torch.zeros(input_shape, dtype=torch.float32, device="cuda")
    with torch.inference_mode():
        out = model(dummy)
    if not torch.isfinite(out).all():
        fail("validation forward pass produced non-finite output (NaN/Inf) on an all-zeros input")
    write_timing(timing_out, timing)
    print("OK")
    sys.exit(0)


def main():
    args = sys.argv[1:]
    timing_out = None
    if "--timing-out" in args:
        idx = args.index("--timing-out")
        timing_out = args[idx + 1]
        args = args[:idx] + args[idx + 2:]

    input_shape = DEFAULT_INPUT_SHAPE
    if "--input-shape" in args:
        idx = args.index("--input-shape")
        input_shape = tuple(int(x) for x in args[idx + 1].split(","))
        args = args[:idx] + args[idx + 2:]
    input_bytes = 1
    for _d in input_shape:
        input_bytes *= _d
    input_bytes *= 4  # float32

    if len(args) == 2 and args[0] == "--validate":
        validate(args[1], timing_out, input_shape)
        return
    if "--" not in args:
        fail("usage: pytorch_run_once.py <model_file> <output_len> -- <input_file> "
             "[--timing-out <path>] [--input-shape N,C,H,W]")
    sep = args.index("--")
    model_file = args[0]
    output_lens = [int(x) for x in args[1:sep]]
    input_files = args[sep + 1:]

    if len(output_lens) != 1 or len(input_files) != 1:
        fail(f"this PoC's model is single-input/single-output, got "
             f"{len(input_files)} input(s)/{len(output_lens)} output(s)")

    with open(input_files[0], "rb") as f:
        raw = f.read()
    if len(raw) != input_bytes:
        fail(f"input is {len(raw)} bytes, input shape {input_shape} "
             f"(float32) expects exactly {input_bytes} bytes")

    timing = {}
    model = load_model(model_file, timing)
    input_tensor = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone() \
        .reshape(input_shape).cuda()

    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(input_tensor)
    torch.cuda.synchronize()
    timing["forward_ms"] = (time.perf_counter() - t0) * 1000.0

    out_bytes = out.to(torch.float32).cpu().numpy().tobytes()
    if len(out_bytes) != output_lens[0]:
        fail(f"model produced {len(out_bytes)} output bytes (shape {tuple(out.shape)}), "
             f"caller allocated {output_lens[0]} bytes for the output tensor -- "
             f"TensorCreate's shape must match the model's real output shape")

    write_timing(timing_out, timing)
    sys.stdout.buffer.write(out_bytes)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
