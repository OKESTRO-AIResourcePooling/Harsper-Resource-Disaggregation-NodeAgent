"""Built-in model registry + shared preprocessing/classification for
Allocation.infer(). This is the CANONICAL location for both -- tests/e2e/
cat_dog/server/tensor_handler.py and client/result_handler.py import from
here (thin re-exports, kept for their own existing call sites) instead of
keeping independent copies, so preprocessing can never silently drift
between the Cat/Dog E2E test (WBS Phase 18) and this SDK's built-in model
support for the exact same model.

Two models ship built-in: "cat_dog" (ResNet18 classifier, WBS E2E-03) and
"object_detect" (torchvision Faster R-CNN/MobileNetV3-Large-320 FPN,
Object Detection & Localization test, tests/e2e/object_detect, 2026-11-03) --
this is still not a general model catalog, both are this project's own demo
models, reused here for SDK convenience rather than duplicated.
"""
import os

import numpy as np
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1.meta["categories"]에서 그대로 읽어온
# 91개 목록(실측, 추측 아님) -- tests/e2e/object_detect/scripts/export_model.py가 내보낸 모델의
# label index가 이 목록의 인덱스와 정확히 일치한다.
COCO_CATEGORIES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "N/A", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A",
    "backpack", "umbrella", "N/A", "N/A", "handbag", "tie", "suitcase", "frisbee", "skis",
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "N/A", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed", "N/A", "dining table", "N/A", "N/A", "toilet",
    "N/A", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "N/A", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def _resolve_cat_dog_model_path() -> str:
    """WBS SDK-04 packaging fix: a pip-installed wheel has no `tests/e2e/`
    sibling (that repo-relative path only exists in a monorepo checkout), so
    a packaged copy ships inside the wheel itself at `_models_data/` (see
    pyproject.toml's package-data + clients/python/prepare_release_assets.sh,
    which copies it there from the single source of truth right before the
    wheel is built -- never checked into git, so this is packaging-time
    duplication of a build artifact, not the source-duplication the module
    docstring above warns against). Falls back to the original repo-relative
    path for in-repo development (tests/e2e/cat_dog itself, and anyone
    running straight from a checkout without building a wheel)."""
    packaged = os.path.join(os.path.dirname(__file__), "_models_data", "cat_dog_resnet18.pt")
    if os.path.exists(packaged):
        return packaged
    return os.path.normpath(os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "tests", "e2e", "cat_dog", "models", "cat_dog_resnet18.pt"))


_CAT_DOG_MODEL_PATH = _resolve_cat_dog_model_path()


def _resolve_object_detect_model_path() -> str:
    """Same packaged-vs-repo-checkout fallback as _resolve_cat_dog_model_path()
    above -- see that function's docstring."""
    packaged = os.path.join(os.path.dirname(__file__), "_models_data", "object_detect_fasterrcnn.pt")
    if os.path.exists(packaged):
        return packaged
    return os.path.normpath(os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "tests", "e2e", "object_detect", "models",
        "object_detect_fasterrcnn.pt"))


_OBJECT_DETECT_MODEL_PATH = _resolve_object_detect_model_path()

# Fixed input shape (documented PoC limitation, not introspected from the
# model -- see docs/tests/CAT_DOG_E2E_GAP_ANALYSIS.md ISSUE-031 and
# node_agent/scripts/pytorch_run_once.py's own DEFAULT_INPUT_SHAPE constant).
# "framework" carries the shape as a "pytorch:N,C,H,W" suffix for models that
# need something other than the (1,3,224,224) default (real_cuda_backend.cpp's
# parse_pytorch_framework() reads it and passes --input-shape through to
# pytorch_run_once.py) -- "cat_dog" needs no suffix since 224x224 already is
# that default.
MODEL_REGISTRY = {
    "cat_dog": {
        "path": _CAT_DOG_MODEL_PATH,
        "framework": "pytorch",
        "input_shape": (1, 3, 224, 224),
        "class_names": ["CAT", "DOG"],
        "normalize": True,
    },
    # Object Detection & Localization (tests/e2e/object_detect, 2026-11-03):
    # torchvision Faster R-CNN(MobileNetV3-Large-320 FPN), COCO-pretrained.
    # normalize=False -- unlike cat_dog's plain classifier, this model's own
    # internal GeneralizedRCNNTransform does ImageNet mean/std normalization
    # itself; applying it again here would silently corrupt every detection
    # (see tests/e2e/object_detect/scripts/export_model.py's module docstring).
    "object_detect": {
        "path": _OBJECT_DETECT_MODEL_PATH,
        "framework": "pytorch:1,3,320,320",
        "input_shape": (1, 3, 320, 320),
        "class_names": COCO_CATEGORIES,
        "normalize": False,
    },
}


def resolve_model(name: str) -> dict:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"unknown built-in model {name!r} -- known models: {sorted(MODEL_REGISTRY)}")
    spec = MODEL_REGISTRY[name]
    if not os.path.exists(spec["path"]):
        prepare_hint = ("run tests/e2e/cat_dog/scripts/prepare_model.sh first (WBS E2E-03)" if name == "cat_dog"
                         else "run tests/e2e/object_detect/scripts/export_model.py first" if name == "object_detect"
                         else "prepare that model's file first")
        raise FileNotFoundError(
            f"built-in model {name!r} not found at {spec['path']} -- if running from a repo "
            f"checkout, {prepare_hint}; if running from a pip-installed rdma-resource-sdk, this "
            f"wheel was built without its packaged model data (see "
            f"clients/python/prepare_release_assets.sh)")
    return spec


def load_and_preprocess_image(image_path: str, input_shape, normalize: bool = True) -> np.ndarray:
    """Resize + scale to [0,1] (always), then ImageNet mean/std normalize only
    when `normalize=True` (MODEL_REGISTRY["cat_dog"]'s classifier; MobileNet/
    ResNet-style backbones expect pre-normalized input). `normalize=False`
    (MODEL_REGISTRY["object_detect"]) leaves the [0,1]-scaled tensor as-is --
    that model's own internal transform normalizes it itself, so doing it
    here too would double-normalize and silently corrupt every detection.
    `input_shape` is (1, C, H, W)."""
    _, _, h, w = input_shape
    img = Image.open(image_path).convert("RGB").resize((w, h), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0  # HWC, [0, 1]
    if normalize:
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = arr.transpose(2, 0, 1)  # HWC -> CHW
    return arr.reshape(input_shape).astype(np.float32)


def classify(logits: np.ndarray, class_names) -> tuple:
    """Softmax + argmax over the model's real output -- confidence is never
    fabricated, it is this exact computation applied to the exact bytes the
    remote GPU returned."""
    shifted = logits - logits.max()
    probs = np.exp(shifted) / np.exp(shifted).sum()
    idx = int(np.argmax(probs))
    return class_names[idx], float(probs[idx] * 100.0)
