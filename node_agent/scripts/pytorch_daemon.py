#!/usr/bin/env python3
# PERF-08 후속(2026-11-20, 모델 상주/daemon 모드): pytorch_run_once.py가 Execute마다 새
# 프로세스를 띄워 torch/torchvision import + torch.jit.load()를 반복하던 비용(entry 63/65
# 실측 확인: 전체 e2e의 ~85%)을 없애기 위해, RealCudaBackend::register_engine()이 이 스크립트를
# 딱 한 번 fork+exec해 release_engine()까지 계속 살려둔다. model_load는 기동 시 한 번만 하고,
# 이후 매 Execute는 stdin/stdout으로 요청/응답만 주고받는다(fork 없음, import 없음, model
# reload 없음).
#
# pytorch_run_once.py와 바이트 계약은 동일(float32, raw, 헤더 없음)하되 프레이밍이 다르다:
#   기동 시: model_load + 더미 forward(기존 --validate와 동일한 fail-fast)를 마친 뒤
#            "READY <model_load_ms>\n" 한 줄을 stdout에 쓰고 flush. 실패하면 "FAIL: ..."을
#            stderr에 쓰고 exit(1) -- 부모(C++)는 READY 줄이 안 오면 register_engine() 실패로
#            처리한다.
#   요청(stdin, 한 줄): "<output_bytes>\t<input_file_path>\n"
#   응답(stdout): 성공 시 "OK <forward_ms>\n" 뒤에 output_bytes 바이트의 raw 출력(줄바꿈 없음),
#                실패 시 "ERR <message>\n"만(후속 바이트 없음) -- 어느 쪽이든 그 다음 요청 줄을
#                또 받을 수 있도록 루프를 계속한다(이 세션/엔진이 완전히 못 쓰게 되는 치명적
#                예외만 ERR 보고 후 루프 유지, 진짜로 죽은 경우는 그냥 프로세스가 끝나고 부모가
#                EOF/파이프 끊김으로 감지한다).
#   stdin이 EOF(부모가 release_engine()에서 닫음)면 루프를 빠져나와 정상 종료(exit 0).
#
# 현재 cat_dog 분류기(단일 입력/단일 출력)만 쓰므로 이 데몬도 단일 입력/단일 출력만 지원한다 --
# pytorch_run_once.py 자신도 이미 그 제약이 있다(새 제약이 아니라 기존 동작을 그대로 반영).
import sys
import time

import torch
import torchvision  # noqa: F401 -- pytorch_run_once.py와 동일한 이유로 항상 import

DEFAULT_INPUT_SHAPE = (1, 3, 224, 224)


def fail_startup(msg):
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def main():
    args = sys.argv[1:]
    input_shape = DEFAULT_INPUT_SHAPE
    if "--input-shape" in args:
        idx = args.index("--input-shape")
        input_shape = tuple(int(x) for x in args[idx + 1].split(","))
        args = args[:idx] + args[idx + 2:]
    if len(args) != 1:
        fail_startup("usage: pytorch_daemon.py <model_file> [--input-shape N,C,H,W]")
    model_file = args[0]

    input_bytes = 1
    for d in input_shape:
        input_bytes *= d
    input_bytes *= 4  # float32

    t0 = time.perf_counter()
    try:
        model = torch.jit.load(model_file, map_location="cuda")
        model.eval()
    except Exception as e:  # noqa: BLE001
        fail_startup(f"torch.jit.load failed: {e}")
    model_load_ms = (time.perf_counter() - t0) * 1000.0

    # 기존 --validate와 동일한 fail-fast: 더미 forward pass로 finite 출력인지 확인.
    try:
        dummy = torch.zeros(input_shape, dtype=torch.float32, device="cuda")
        with torch.inference_mode():
            out = model(dummy)
        if not torch.isfinite(out).all():
            fail_startup("validation forward pass produced non-finite output (NaN/Inf) on an all-zeros input")
    except Exception as e:  # noqa: BLE001
        fail_startup(f"validation forward pass failed: {e}")

    print(f"READY {model_load_ms}", flush=True)

    for raw_line in sys.stdin:
        line = raw_line.rstrip("\n")
        if not line:
            continue
        try:
            output_len_str, input_path = line.split("\t", 1)
            output_len = int(output_len_str)
        except ValueError:
            print(f"ERR malformed request line: {line!r}", flush=True)
            continue

        try:
            with open(input_path, "rb") as f:
                raw = f.read()
            if len(raw) != input_bytes:
                print(f"ERR input is {len(raw)} bytes, expected {input_bytes}", flush=True)
                continue
            input_tensor = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone() \
                .reshape(input_shape).cuda()

            tf0 = time.perf_counter()
            with torch.inference_mode():
                out = model(input_tensor)
            torch.cuda.synchronize()
            forward_ms = (time.perf_counter() - tf0) * 1000.0

            out_bytes = out.to(torch.float32).cpu().numpy().tobytes()
            if len(out_bytes) != output_len:
                print(f"ERR model produced {len(out_bytes)} output bytes, caller expected {output_len}", flush=True)
                continue

            print(f"OK {forward_ms}", flush=True)
            sys.stdout.buffer.write(out_bytes)
            sys.stdout.buffer.flush()
        except Exception as e:  # noqa: BLE001 -- 파이프 너머로 보고하고 루프는 유지
            print(f"ERR exception: {e}", flush=True)

    sys.exit(0)


if __name__ == "__main__":
    main()
