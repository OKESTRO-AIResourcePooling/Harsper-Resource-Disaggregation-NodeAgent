#!/usr/bin/env python3
# WBS 15.4 (docs/architecture/framework-adapters-and-engine-cache.md §3.3):
# TensorRT engine execution helper, invoked as a one-shot subprocess by
# RealCudaBackend::execute_engine(). This exists because TensorRT's pip
# wheels ship no C++ headers (NvInferRuntime.h) -- only the two
# factory functions are plain-C exported symbols (createInferRuntime_INTERNAL
# etc.); everything else (IRuntime, ICudaEngine, IExecutionContext) is a C++
# virtual-dispatch interface whose vtable layout is NOT guessable without the
# real header (CLAUDE.md §36 "DO NOT guess"). Re-deserializing the engine
# every call is slower than a resident in-process cache would be, but it is
# safe and correct, which a hand-rolled vtable call is not without the
# header. See the design doc §3.3 "Trade-offs" for this decision in full.
#
# Usage:
#   trt_run_once.py --validate <engine_file>
#     Deserializes the engine and creates an execution context, then exits --
#     0/"OK" on success, 1/"FAIL: ..." on failure. Used by
#     RealCudaBackend::register_engine() for fail-fast validation at
#     AssetRegister time (the WBS 15.4 ask's "Engine preload" step) without
#     needing real input/output data yet.
#   trt_run_once.py <engine_file> <output1_len_bytes> [<output2_len_bytes> ...]
#        -- <input1_file> [<input2_file> ...]
# All tensors are float32 (this PoC's convention, matching OP_VECTOR_ADD's
# existing float32-only assumption elsewhere in this project). Input tensor
# bytes come from files (one per input); output tensor bytes are written to
# stdout, each output's raw bytes back-to-back in the same order as the
# output_len arguments -- the caller (C++) already knows each output's exact
# byte length (from its own MemoryAlloc bookkeeping) and reads exactly that
# many bytes per output, so no framing/length prefix is needed on stdout.
import sys
import numpy as np
import tensorrt as trt


def fail(msg):
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def expected_bytes_for_binding(engine, name):
    # WBS 15.4 Red Team Round 1 (CRITICAL, confirmed via reproduction): this
    # function did not exist -- a caller-supplied input file / output_len
    # that was SMALLER than what the engine's own binding actually needs
    # was accepted silently, and execute_async_v3() then read/wrote past
    # that too-small CUDA buffer (into whatever adjacent/stale GPU memory
    # happened to be there -- a real OOB read/write, not just a logic bug).
    # accelerator_session_manager.cpp's Execute() only checks that each
    # tensor_id belongs to the caller's session (ownership), never its
    # byte size against this opcode's real requirement, because only this
    # process (which actually has the deserialized engine) can know each
    # binding's true shape/dtype -- so the check has to live here, and it
    # must run BEFORE any device buffer is allocated/bound.
    shape = engine.get_tensor_shape(name)
    if any(d < 0 for d in shape):
        fail(f"binding '{name}' has a dynamic shape {tuple(shape)} -- "
             f"not supported by this PoC (every engine this helper runs must "
             f"use fully static shapes, so expected size is always computable)")
    volume = 1
    for d in shape:
        volume *= d
    dtype = trt.nptype(engine.get_tensor_dtype(name))
    return volume * np.dtype(dtype).itemsize


def validate(engine_file):
    with open(engine_file, "rb") as f:
        engine_blob = f.read()
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_blob)
    if engine is None:
        fail("deserialize_cuda_engine returned null -- corrupt or incompatible engine blob")
    context = engine.create_execution_context()
    if context is None:
        fail("create_execution_context returned null")
    print("OK")
    sys.exit(0)


def main():
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == "--validate":
        validate(args[1])
        return
    if "--" not in args:
        fail("usage: trt_run_once.py <engine_file> <output_len>... -- <input_file>...")
    sep = args.index("--")
    engine_file = args[0]
    output_lens = [int(x) for x in args[1:sep]]
    input_files = args[sep + 1:]

    with open(engine_file, "rb") as f:
        engine_blob = f.read()

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_blob)
    if engine is None:
        fail("deserialize_cuda_engine returned null -- corrupt or incompatible engine blob")
    context = engine.create_execution_context()
    if context is None:
        fail("create_execution_context returned null")

    # Device buffers via torch (already a verified, working CUDA allocator in
    # this environment -- avoids hand-rolling cudaMalloc bindings here too).
    import torch

    device_tensors = {}
    input_idx = 0
    output_idx = 0
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        mode = engine.get_tensor_mode(name)
        expected_bytes = expected_bytes_for_binding(engine, name)
        if mode == trt.TensorIOMode.INPUT:
            if input_idx >= len(input_files):
                fail(f"engine expects more inputs than {len(input_files)} files given")
            with open(input_files[input_idx], "rb") as f:
                raw = f.read()
            # See expected_bytes_for_binding()'s comment -- this is the fix
            # for the CRITICAL OOB finding: reject any mismatch before
            # allocating/binding anything, rather than trusting the caller.
            if len(raw) != expected_bytes:
                fail(f"input '{name}' is {len(raw)} bytes, engine binding expects "
                     f"exactly {expected_bytes} bytes (shape {tuple(engine.get_tensor_shape(name))})")
            t = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone().cuda()
            device_tensors[name] = t
            context.set_tensor_address(name, t.data_ptr())
            input_idx += 1
        else:
            if output_idx >= len(output_lens):
                fail(f"engine expects more outputs than {len(output_lens)} lengths given")
            if output_lens[output_idx] != expected_bytes:
                fail(f"output '{name}' caller requested {output_lens[output_idx]} bytes, engine "
                     f"binding expects exactly {expected_bytes} bytes (shape {tuple(engine.get_tensor_shape(name))})")
            n_floats = output_lens[output_idx] // 4
            t = torch.empty(n_floats, dtype=torch.float32, device="cuda")
            device_tensors[name] = t
            context.set_tensor_address(name, t.data_ptr())
            output_idx += 1

    if input_idx != len(input_files):
        fail(f"caller gave {len(input_files)} input files, engine only has {input_idx} input bindings")
    if output_idx != len(output_lens):
        fail(f"caller gave {len(output_lens)} output lengths, engine only has {output_idx} output bindings")

    stream = torch.cuda.Stream()
    ok = context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    if not ok:
        fail("execute_async_v3 returned false")

    out_bytes = bytearray()
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            out_bytes += device_tensors[name].cpu().numpy().tobytes()
    sys.stdout.buffer.write(bytes(out_bytes))
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
