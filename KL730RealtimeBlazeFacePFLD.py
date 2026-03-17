# ******************************************************************************
#  Copyright (c) 2026. Kneron Inc. All rights reserved.
# ******************************************************************************

import argparse
import os
import platform
import sys
import time
from typing import Dict, List, Sequence, Tuple

import cv2
import kp
import numpy as np

PWD = os.path.dirname(os.path.abspath(__file__))

# Allow running this script from copied paths (e.g. /root) by probing common
# project roots that contain utils/ExampleHelper.py.
_HELPER_ROOT_CANDIDATES = [
    PWD,
    os.path.join(PWD, ".."),
    os.getcwd(),
    "/docker_mount",
]
for _root in _HELPER_ROOT_CANDIDATES:
    if os.path.isfile(os.path.join(_root, "utils", "ExampleHelper.py")):
        if _root not in sys.path:
            sys.path.insert(0, _root)
        break

try:
    from utils.ExampleHelper import get_device_usb_speed_by_port_id
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Cannot import utils.ExampleHelper. "
        "Run from project root (e.g. /docker_mount) or set PYTHONPATH to that root."
    ) from exc

SCPU_FW_PATH = os.path.join(PWD, "res/firmware/KL730/kp_firmware.tar")
DEFAULT_MODEL_PATH = os.path.join(PWD, "combined_out/models_730.nef")
FALLBACK_MODEL_PATH = os.path.join(PWD, "models_730.nef")

DEFAULT_DET_MODEL_ID = 32779
DEFAULT_LMK_MODEL_ID = 32780
DEFAULT_PFLD_LANDMARK_DIM = 196

_BLAZE_ANCHOR_CACHE: Dict[int, np.ndarray] = {}
_IMAGE_RESIZE_MODE = kp.ResizeMode.KP_RESIZE_ENABLE
_IMAGE_PADDING_MODE = kp.PaddingMode.KP_PADDING_DISABLE
_NORMALIZE_MODE_MAP: Dict[str, kp.NormalizeMode] = {
    "kneron": kp.NormalizeMode.KP_NORMALIZE_KNERON,
    "tensorflow": kp.NormalizeMode.KP_NORMALIZE_TENSOR_FLOW,
    "yolo": kp.NormalizeMode.KP_NORMALIZE_YOLO,
    "disable": kp.NormalizeMode.KP_NORMALIZE_DISABLE,
    "custom_default": kp.NormalizeMode.KP_NORMALIZE_CUSTOMIZED_DEFAULT,
    "custom_sub128": kp.NormalizeMode.KP_NORMALIZE_CUSTOMIZED_SUB128,
    "custom_div2": kp.NormalizeMode.KP_NORMALIZE_CUSTOMIZED_DIV2,
    "custom_sub128_div2": kp.NormalizeMode.KP_NORMALIZE_CUSTOMIZED_SUB128_DIV2,
}
_NORMALIZE_CHOICES = ["auto"] + list(_NORMALIZE_MODE_MAP.keys())


def _resolve_default_model_path() -> str:
    if os.path.isfile(DEFAULT_MODEL_PATH):
        return DEFAULT_MODEL_PATH
    return FALLBACK_MODEL_PATH


def _open_camera(camera: str):
    cam_source = int(camera) if camera.isdigit() else camera
    if "Windows" == platform.system():
        return cv2.VideoCapture(cam_source, cv2.CAP_DSHOW)
    return cv2.VideoCapture(cam_source, cv2.CAP_V4L2)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-x))


def _calculate_scale(min_scale: float, max_scale: float, stride_index: int, num_strides: int) -> float:
    if num_strides == 1:
        return (min_scale + max_scale) * 0.5
    return min_scale + (max_scale - min_scale) * stride_index / (num_strides - 1.0)


def _generate_blazeface_anchors(input_size: int) -> np.ndarray:
    # Matches MediaPipe BlazeFace short-range anchor setup.
    num_layers = 4
    strides = [8, 16, 16, 16]
    min_scale = 0.1484375
    max_scale = 0.75
    aspect_ratios = [1.0]
    interpolated_scale_aspect_ratio = 1.0
    fixed_anchor_size = True
    anchor_offset_x = 0.5
    anchor_offset_y = 0.5

    anchors: List[List[float]] = []
    layer_id = 0

    while layer_id < num_layers:
        anchor_height: List[float] = []
        anchor_width: List[float] = []
        scales: List[float] = []
        layer_aspect_ratios: List[float] = []

        last_same_stride_layer = layer_id
        while last_same_stride_layer < num_layers and strides[last_same_stride_layer] == strides[layer_id]:
            scale = _calculate_scale(min_scale, max_scale, last_same_stride_layer, num_layers)
            for ratio in aspect_ratios:
                layer_aspect_ratios.append(ratio)
                scales.append(scale)

            if interpolated_scale_aspect_ratio > 0.0:
                if last_same_stride_layer == num_layers - 1:
                    scale_next = 1.0
                else:
                    scale_next = _calculate_scale(min_scale, max_scale, last_same_stride_layer + 1, num_layers)
                scales.append(np.sqrt(scale * scale_next))
                layer_aspect_ratios.append(interpolated_scale_aspect_ratio)

            last_same_stride_layer += 1

        for ratio, scale in zip(layer_aspect_ratios, scales):
            ratio_sqrt = np.sqrt(ratio)
            anchor_height.append(scale / ratio_sqrt)
            anchor_width.append(scale * ratio_sqrt)

        stride = strides[layer_id]
        feature_h = int(np.ceil(input_size / stride))
        feature_w = int(np.ceil(input_size / stride))

        for y in range(feature_h):
            y_center = (y + anchor_offset_y) / feature_h
            for x in range(feature_w):
                x_center = (x + anchor_offset_x) / feature_w
                for w, h in zip(anchor_width, anchor_height):
                    if fixed_anchor_size:
                        anchors.append([x_center, y_center, 1.0, 1.0])
                    else:
                        anchors.append([x_center, y_center, w, h])

        layer_id = last_same_stride_layer

    return np.asarray(anchors, dtype=np.float32)


def _get_blazeface_anchors(input_size: int) -> np.ndarray:
    if input_size not in _BLAZE_ANCHOR_CACHE:
        _BLAZE_ANCHOR_CACHE[input_size] = _generate_blazeface_anchors(input_size=input_size)
    return _BLAZE_ANCHOR_CACHE[input_size]


def _decode_blazeface_boxes(raw_boxes: np.ndarray, anchors: np.ndarray, input_size: int) -> Tuple[np.ndarray, np.ndarray]:
    reg_dim = int(raw_boxes.shape[1])
    if reg_dim < 4 or ((reg_dim - 4) % 2 != 0):
        raise ValueError(f"Invalid regressor dimension: {reg_dim}")

    num_keypoints = (reg_dim - 4) // 2

    x_center = raw_boxes[:, 0] / input_size * anchors[:, 2] + anchors[:, 0]
    y_center = raw_boxes[:, 1] / input_size * anchors[:, 3] + anchors[:, 1]
    w = raw_boxes[:, 2] / input_size * anchors[:, 2]
    h = raw_boxes[:, 3] / input_size * anchors[:, 3]

    x1 = x_center - w * 0.5
    y1 = y_center - h * 0.5
    x2 = x_center + w * 0.5
    y2 = y_center + h * 0.5
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    keypoints = np.zeros((raw_boxes.shape[0], num_keypoints, 2), dtype=np.float32)
    for i in range(num_keypoints):
        keypoints[:, i, 0] = raw_boxes[:, 4 + 2 * i] / input_size * anchors[:, 2] + anchors[:, 0]
        keypoints[:, i, 1] = raw_boxes[:, 4 + 2 * i + 1] / input_size * anchors[:, 3] + anchors[:, 1]

    return boxes, keypoints


def _bbox_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter_area = inter_w * inter_h

    area_box = np.maximum(0.0, (box[2] - box[0])) * np.maximum(0.0, (box[3] - box[1]))
    area_boxes = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0])) * np.maximum(0.0, (boxes[:, 3] - boxes[:, 1]))
    union = area_box + area_boxes - inter_area + 1e-6
    return inter_area / union


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float, max_detections: int) -> np.ndarray:
    order = np.argsort(scores)[::-1]
    keep: List[int] = []

    while order.size > 0 and len(keep) < max_detections:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        ious = _bbox_iou(boxes[i], boxes[order[1:]])
        order = order[1:][ious <= iou_threshold]

    return np.asarray(keep, dtype=np.int32)


def split_blazeface_outputs(raw_outputs: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    # Keep this split step explicit per BlazeFace runtime requirement:
    # split_blazeface_outputs(raw_outputs) -> regressors, classifiers
    regressors = None
    classifiers = None

    if isinstance(raw_outputs, dict):
        items = raw_outputs.items()
    elif isinstance(raw_outputs, (list, tuple)):
        items = [(str(i), x) for i, x in enumerate(raw_outputs)]
    else:
        raise TypeError("raw_outputs must be dict/list/tuple")

    for name, out in items:
        arr = np.asarray(out)
        shape = arr.shape
        lname = str(name).lower()

        if "regressor" in lname:
            regressors = arr
            continue
        if "classificator" in lname or "classifier" in lname:
            classifiers = arr
            continue

        if len(shape) >= 3 and shape[-1] == 16 and regressors is None:
            regressors = arr
        elif len(shape) >= 3 and shape[-1] == 1 and classifiers is None:
            classifiers = arr

    if regressors is None or classifiers is None:
        raise ValueError("Cannot identify BlazeFace outputs (need regressors and classificators/classifiers).")

    return regressors, classifiers


def postprocess_blazeface(
    regressors: np.ndarray,
    classifiers: np.ndarray,
    image_shape: Tuple[int, int],
    input_size: int,
    score_threshold: float,
    nms_threshold: float,
    max_detections: int,
    apply_sigmoid: bool,
) -> List[dict]:
    regressors = np.asarray(regressors, dtype=np.float32).reshape(-1, np.asarray(regressors).shape[-1])
    classifiers = np.asarray(classifiers, dtype=np.float32).reshape(-1)

    anchors = _get_blazeface_anchors(input_size=input_size)
    if regressors.shape[0] != anchors.shape[0]:
        raise ValueError(f"Regressor count mismatch. got={regressors.shape[0]} expected={anchors.shape[0]}")
    if classifiers.shape[0] != anchors.shape[0]:
        raise ValueError(f"Classifier count mismatch. got={classifiers.shape[0]} expected={anchors.shape[0]}")

    scores = _sigmoid(classifiers) if apply_sigmoid else classifiers
    keep = scores >= score_threshold
    if not np.any(keep):
        return []

    raw_boxes = regressors[keep]
    anchors = anchors[keep]
    scores = scores[keep]

    boxes, keypoints = _decode_blazeface_boxes(raw_boxes=raw_boxes, anchors=anchors, input_size=input_size)
    boxes = np.clip(boxes, 0.0, 1.0)
    keypoints = np.clip(keypoints, 0.0, 1.0)

    keep_idx = _nms(boxes=boxes, scores=scores, iou_threshold=nms_threshold, max_detections=max_detections)

    img_h, img_w = int(image_shape[0]), int(image_shape[1])
    detections: List[dict] = []
    for idx in keep_idx:
        b = boxes[idx]
        k = keypoints[idx]
        bbox_xyxy = [
            float(b[0] * img_w),
            float(b[1] * img_h),
            float(b[2] * img_w),
            float(b[3] * img_h),
        ]
        keypoints_xy = (k * np.array([img_w, img_h], dtype=np.float32)).tolist()
        detections.append(
            {
                "score": float(scores[idx]),
                "bbox_xyxy": bbox_xyxy,
                "keypoints_xy": keypoints_xy,
            }
        )

    return detections


def _get_model_layout_hw(shape: Sequence[int]) -> Tuple[str, int, int]:
    if len(shape) != 4:
        raise ValueError(f"Only support 4D input tensor. got shape={shape}")

    if int(shape[1]) == 3 and int(shape[3]) != 3:
        return "NCHW", int(shape[2]), int(shape[3])
    if int(shape[3]) == 3:
        return "NHWC", int(shape[1]), int(shape[2])

    raise ValueError(f"Cannot infer 3-channel layout from shape={shape}")


def _to_bgr565(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2BGR565)


def _parse_normalize_mode(mode: str) -> kp.NormalizeMode:
    key = mode.strip().lower()
    if key not in _NORMALIZE_MODE_MAP:
        raise ValueError(f"Unsupported normalize_mode '{mode}'. valid={list(_NORMALIZE_MODE_MAP.keys())}")
    return _NORMALIZE_MODE_MAP[key]


def _normalize_mode_name(mode_obj: kp.NormalizeMode) -> str:
    for name, value in _NORMALIZE_MODE_MAP.items():
        if value == mode_obj:
            return name
    return str(mode_obj)


def _get_normalize_mode_candidates(mode: str, auto_default: str) -> List[Tuple[str, kp.NormalizeMode]]:
    key = mode.strip().lower()
    if key == "auto":
        order = [
            "tensorflow",
            "kneron",
            "yolo",
            "disable",
            "custom_sub128",
            "custom_default",
            "custom_div2",
            "custom_sub128_div2",
        ]
        if auto_default in order:
            order = [auto_default] + [x for x in order if x != auto_default]
        return [(name, _NORMALIZE_MODE_MAP[name]) for name in order]
    return [(key, _parse_normalize_mode(key))]


def _split_pfld_output(raw_outputs: Sequence[np.ndarray], landmark_dim: int) -> np.ndarray:
    candidates = []
    for idx, out in enumerate(raw_outputs):
        arr = np.asarray(out, dtype=np.float32).reshape(-1)
        candidates.append((idx, arr.size))
        if arr.size == landmark_dim:
            return arr

    raise ValueError(f"Cannot find output with {landmark_dim} values. candidates={candidates}")


def _decode_pfld_landmarks(
    landmark_vector: np.ndarray,
    image_shape: Tuple[int, int],
    input_size: int,
    output_mode: str,
) -> np.ndarray:
    lm = np.asarray(landmark_vector, dtype=np.float32).reshape(-1)
    if lm.size % 2 != 0:
        raise ValueError(f"Unexpected odd landmark size: {lm.size}")

    pts = lm.reshape(-1, 2)
    if output_mode == "minus1_1":
        pts = (pts + 1.0) * 0.5
    elif output_mode == "pixel_input":
        pts = pts / float(input_size)
    elif output_mode != "0_1":
        raise ValueError("output_mode must be one of: '0_1', 'minus1_1', 'pixel_input'")

    pts = np.clip(pts, 0.0, 1.0)
    img_h, img_w = int(image_shape[0]), int(image_shape[1])
    pts_px = pts * np.array([img_w, img_h], dtype=np.float32)
    return pts_px


def _postprocess_pfld(
    raw_outputs: Sequence[np.ndarray],
    image_shape: Tuple[int, int],
    input_size: int,
    landmark_dim: int,
    output_mode: str,
) -> np.ndarray:
    landmark_vector = _split_pfld_output(raw_outputs=raw_outputs, landmark_dim=landmark_dim)
    return _decode_pfld_landmarks(
        landmark_vector=landmark_vector,
        image_shape=image_shape,
        input_size=input_size,
        output_mode=output_mode,
    )


def _clip_bbox_xyxy(x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
    x1_i = int(max(0, min(img_w - 1, round(x1))))
    y1_i = int(max(0, min(img_h - 1, round(y1))))
    x2_i = int(max(0, min(img_w, round(x2))))
    y2_i = int(max(0, min(img_h, round(y2))))
    return x1_i, y1_i, x2_i, y2_i


def _expand_bbox_xyxy(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    img_w: int,
    img_h: int,
    expand_ratio: float,
) -> Tuple[int, int, int, int]:
    w = max(1.0, float(x2 - x1))
    h = max(1.0, float(y2 - y1))
    cx = float(x1 + x2) * 0.5
    cy = float(y1 + y2) * 0.5
    nw = w * (1.0 + expand_ratio)
    nh = h * (1.0 + expand_ratio)
    nx1 = int(max(0, min(img_w - 1, round(cx - nw * 0.5))))
    ny1 = int(max(0, min(img_h - 1, round(cy - nh * 0.5))))
    nx2 = int(max(0, min(img_w, round(cx + nw * 0.5))))
    ny2 = int(max(0, min(img_h, round(cy + nh * 0.5))))
    return nx1, ny1, nx2, ny2


def _get_all_models(model_nef_descriptor) -> List:
    models = model_nef_descriptor.models
    try:
        return [models[idx] for idx in range(len(models))]
    except Exception:
        return list(models)


def _get_model_by_id(model_nef_descriptor, model_id: int):
    models = _get_all_models(model_nef_descriptor=model_nef_descriptor)
    for model in models:
        if int(model.id) == int(model_id):
            return model
    available_ids = [int(model.id) for model in models]
    raise ValueError(f"model_id {model_id} not found in NEF. available model ids={available_ids}")


def _run_generic_image_inference(
    device_group: kp.DeviceGroup,
    model_id: int,
    inference_number: int,
    image_bgr: np.ndarray,
    normalize_mode: kp.NormalizeMode,
) -> List[np.ndarray]:
    descriptor = kp.GenericImageInferenceDescriptor(
        model_id=model_id,
        inference_number=inference_number,
        input_node_image_list=[
            kp.GenericInputNodeImage(
                image=_to_bgr565(image_bgr=image_bgr),
                resize_mode=_IMAGE_RESIZE_MODE,
                padding_mode=_IMAGE_PADDING_MODE,
                normalize_mode=normalize_mode,
            )
        ],
    )

    kp.inference.generic_image_inference_send(
        device_group=device_group,
        generic_inference_input_descriptor=descriptor,
    )
    raw_result = kp.inference.generic_image_inference_receive(device_group=device_group)

    outputs: List[np.ndarray] = []
    for node_idx in range(raw_result.header.num_output_node):
        node_output = kp.inference.generic_inference_retrieve_float_node(
            node_idx=node_idx,
            generic_raw_result=raw_result,
            channels_ordering=kp.ChannelOrdering.KP_CHANNEL_ORDERING_DEFAULT,
        )
        outputs.append(node_output.ndarray)
    return outputs


def _probe_image_inference_mode(
    device_group: kp.DeviceGroup,
    det_model_id: int,
    lmk_model_id: int,
    probe_image_bgr: np.ndarray,
    det_mode_candidates: Sequence[Tuple[str, kp.NormalizeMode]],
    lmk_mode_candidates: Sequence[Tuple[str, kp.NormalizeMode]],
    inference_number_start: int = 0,
) -> Tuple[bool, str, str, kp.NormalizeMode, str, kp.NormalizeMode, int]:
    infer_no = inference_number_start
    last_error = ""

    for det_name, det_mode in det_mode_candidates:
        for lmk_name, lmk_mode in lmk_mode_candidates:
            try:
                _run_generic_image_inference(
                    device_group=device_group,
                    model_id=det_model_id,
                    inference_number=infer_no,
                    image_bgr=probe_image_bgr,
                    normalize_mode=det_mode,
                )
                infer_no = (infer_no + 1) % 1000000

                _run_generic_image_inference(
                    device_group=device_group,
                    model_id=lmk_model_id,
                    inference_number=infer_no,
                    image_bgr=probe_image_bgr,
                    normalize_mode=lmk_mode,
                )
                infer_no = (infer_no + 1) % 1000000
                info = f"det={det_name}, lmk={lmk_name}"
                return True, info, det_name, det_mode, lmk_name, lmk_mode, infer_no
            except kp.ApiKPException as exception:
                last_error = f"det={det_name}, lmk={lmk_name}, err={exception}"
                continue

    return (
        False,
        last_error,
        "kneron",
        kp.NormalizeMode.KP_NORMALIZE_KNERON,
        "kneron",
        kp.NormalizeMode.KP_NORMALIZE_KNERON,
        infer_no,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KL730 realtime (image inference only): BlazeFace(det) + PFLD(landmark) with combined NEF."
    )
    parser.add_argument("-p", "--port_id", default=0, type=int, help="Kneron USB port id (default: 0).")
    parser.add_argument(
        "-m",
        "--model",
        default=_resolve_default_model_path(),
        help="Combined NEF path (default: ./combined_out/models_730.nef if exists, else ./models_730.nef).",
    )
    parser.add_argument("--det_model_id", default=DEFAULT_DET_MODEL_ID, type=int, help="Face detector model id.")
    parser.add_argument("--lmk_model_id", default=DEFAULT_LMK_MODEL_ID, type=int, help="Landmark model id.")
    parser.add_argument("--cam", default="/dev/video0", help="Camera source, e.g. /dev/video0 or 0.")
    parser.add_argument("--det_score_thr", default=0.75, type=float, help="Detection score threshold.")
    parser.add_argument("--det_nms_thr", default=0.30, type=float, help="Detection NMS IoU threshold.")
    parser.add_argument("--max_det", default=20, type=int, help="Max detections after NMS.")
    parser.add_argument("--max_faces", default=3, type=int, help="Max faces to run landmark per frame.")
    parser.add_argument(
        "--face_expand_ratio",
        default=0.20,
        type=float,
        help="Expand ratio for face crop before landmark.",
    )
    parser.add_argument(
        "--landmark_dim",
        default=DEFAULT_PFLD_LANDMARK_DIM,
        type=int,
        help="Landmark output dimension (PFLD 98-point: 196).",
    )
    parser.add_argument(
        "--landmark_output_mode",
        default="0_1",
        choices=["0_1", "minus1_1", "pixel_input"],
        help="How to decode landmark output value range.",
    )
    parser.add_argument(
        "--det_score_is_prob",
        action="store_true",
        help="Set if detector score output is already probability (skip sigmoid).",
    )
    parser.add_argument(
        "--det_normalize_mode",
        default="tensorflow",
        choices=_NORMALIZE_CHOICES,
        help="Detector normalize mode. BlazeFace is usually tensorflow ([-1,1]).",
    )
    parser.add_argument(
        "--lmk_normalize_mode",
        default="yolo",
        choices=_NORMALIZE_CHOICES,
        help="Landmark normalize mode. PFLD is usually yolo ([0,1]).",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        print(f"Error: model not found: {args.model}")
        return
    if not os.path.isfile(SCPU_FW_PATH):
        print(f"Error: firmware not found: {SCPU_FW_PATH}")
        return

    try:
        usb_speed = get_device_usb_speed_by_port_id(usb_port_id=args.port_id)
        if kp.UsbSpeed.KP_USB_SPEED_SUPER != usb_speed and kp.UsbSpeed.KP_USB_SPEED_HIGH != usb_speed:
            print("\033[91m[Warning] Device is not run at super/high speed.\033[0m")
    except Exception as exception:
        print(f"Error: check device USB speed fail, port ID='{args.port_id}', error=[{exception}]")
        return

    try:
        print("[Connect Device]")
        device_group = kp.core.connect_devices(usb_port_ids=[args.port_id])
        print(" - Success")
    except kp.ApiKPException as exception:
        print(f"Error: connect device fail, port ID='{args.port_id}', error=[{exception}]")
        return

    print("[Set Device Timeout]")
    kp.core.set_timeout(device_group=device_group, milliseconds=10000)
    print(" - Success")

    try:
        print("[Upload Firmware]")
        kp.core.load_firmware_from_file(
            device_group=device_group,
            scpu_fw_path=SCPU_FW_PATH,
            ncpu_fw_path="",
        )
        print(" - Success")
    except kp.ApiKPException as exception:
        print(f"Error: upload firmware failed, error='{exception}'")
        return

    try:
        print("[Upload Model]")
        model_nef_descriptor = kp.core.load_model_from_file(
            device_group=device_group,
            file_path=args.model,
        )
        print(" - Success")
    except kp.ApiKPException as exception:
        print(f"Error: upload model failed, error='{exception}'")
        return

    try:
        print("[Configure Inference Settings]")
        kp.inference.set_inference_configuration(
            device_group=device_group,
            inference_configuration=kp.InferenceConfiguration(enable_frame_drop=True),
        )
        print(" - Success")
    except kp.ApiKPException as exception:
        print(f"Error: configure inference settings failed, error='{exception}'")
        return

    try:
        det_model = _get_model_by_id(model_nef_descriptor=model_nef_descriptor, model_id=args.det_model_id)
        lmk_model = _get_model_by_id(model_nef_descriptor=model_nef_descriptor, model_id=args.lmk_model_id)
    except ValueError as exception:
        print(f"Error: {exception}")
        return

    det_input_shape = tuple(int(x) for x in det_model.input_nodes[0].tensor_shape_info.v2.shape)
    lmk_input_shape = tuple(int(x) for x in lmk_model.input_nodes[0].tensor_shape_info.v2.shape)
    det_image_normalize_mode = kp.NormalizeMode.KP_NORMALIZE_KNERON
    lmk_image_normalize_mode = kp.NormalizeMode.KP_NORMALIZE_KNERON
    _, det_input_h, det_input_w = _get_model_layout_hw(det_input_shape)
    _, lmk_input_h, lmk_input_w = _get_model_layout_hw(lmk_input_shape)

    if det_input_h != det_input_w:
        print(f"[Warning] detector input is not square: {det_input_shape}")
    if lmk_input_h != lmk_input_w:
        print(f"[Warning] landmark input is not square: {lmk_input_shape}")

    print("[Runtime Models]")
    print(f" - detector model_id={args.det_model_id}, input_shape={det_input_shape}")
    print(f" - landmark model_id={args.lmk_model_id}, input_shape={lmk_input_shape}")
    print(f" - det_normalize_mode={args.det_normalize_mode}")
    print(f" - lmk_normalize_mode={args.lmk_normalize_mode}")

    cap = _open_camera(camera=args.cam)
    if not cap.isOpened():
        print("Error: opencv open camera failed")
        return

    cv2.namedWindow("BlazeFace + PFLD", cv2.WINDOW_GUI_NORMAL or cv2.WINDOW_AUTOSIZE)
    cv2.setWindowProperty("BlazeFace + PFLD", cv2.WND_PROP_ASPECT_RATIO, cv2.WND_PROP_ASPECT_RATIO)

    infer_no = 0
    fps = 0.0
    fps_counter = 0
    fps_start = time.time()
    warned_pfld = False

    print("[Starting Inference Work]")
    print(" - Press 'ESC' to exit")

    # Probe image inference upfront so runtime uses only validated image mode.
    ret_probe, probe_frame = cap.read()
    if not ret_probe or probe_frame is None:
        print("Error: cannot read camera frame for image-inference probe.")
        return

    det_mode_candidates = _get_normalize_mode_candidates(
        mode=args.det_normalize_mode,
        auto_default="tensorflow",
    )
    lmk_mode_candidates = _get_normalize_mode_candidates(
        mode=args.lmk_normalize_mode,
        auto_default="yolo",
    )
    ok, probe_info, _, det_mode_obj, _, lmk_mode_obj, infer_no = _probe_image_inference_mode(
        device_group=device_group,
        det_model_id=args.det_model_id,
        lmk_model_id=args.lmk_model_id,
        probe_image_bgr=probe_frame,
        det_mode_candidates=det_mode_candidates,
        lmk_mode_candidates=lmk_mode_candidates,
        inference_number_start=infer_no,
    )
    if not ok:
        print(f"Error: image inference probe failed for all normalize modes. last_error={probe_info}")
        return

    det_image_normalize_mode = det_mode_obj
    lmk_image_normalize_mode = lmk_mode_obj
    print(f"[Info] Image inference enabled, {probe_info}")

    try:
        while True:
            frame_start = time.time()
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            img_h, img_w = frame.shape[:2]
            detections: List[dict] = []

            try:
                # Official multi-model flow concept: switch model_id per inference call.
                det_outputs = _run_generic_image_inference(
                    device_group=device_group,
                    model_id=args.det_model_id,
                    inference_number=infer_no,
                    image_bgr=frame,
                    normalize_mode=det_image_normalize_mode,
                )
                infer_no = (infer_no + 1) % 1000000

                regressors, classifiers = split_blazeface_outputs(raw_outputs=det_outputs)
                detections = postprocess_blazeface(
                    regressors=regressors,
                    classifiers=classifiers,
                    image_shape=(img_h, img_w),
                    input_size=det_input_h,
                    score_threshold=args.det_score_thr,
                    nms_threshold=args.det_nms_thr,
                    max_detections=args.max_det,
                    apply_sigmoid=(not args.det_score_is_prob),
                )
                detections.sort(key=lambda x: x["score"], reverse=True)
            except kp.ApiKPException as exception:
                print(f"Warning: detector stage failed on this frame: {exception}")
                detections = []
            except (ValueError, RuntimeError) as exception:
                print(f"Warning: detector stage failed on this frame: {exception}")
                detections = []

            for det in detections[: args.max_faces]:
                x1_f, y1_f, x2_f, y2_f = det["bbox_xyxy"]
                x1, y1, x2, y2 = _clip_bbox_xyxy(x1_f, y1_f, x2_f, y2_f, img_w=img_w, img_h=img_h)
                if x2 <= x1 or y2 <= y1:
                    continue

                ex1, ey1, ex2, ey2 = _expand_bbox_xyxy(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    img_w=img_w,
                    img_h=img_h,
                    expand_ratio=args.face_expand_ratio,
                )
                if ex2 <= ex1 or ey2 <= ey1:
                    continue

                face_crop = frame[ey1:ey2, ex1:ex2]
                if face_crop.size == 0:
                    continue

                cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 210, 40), 2)
                cv2.putText(
                    frame,
                    f"{det['score']:.2f}",
                    (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.5,
                    (40, 210, 40),
                    1,
                    cv2.LINE_AA,
                )

                try:
                    lmk_outputs = _run_generic_image_inference(
                        device_group=device_group,
                        model_id=args.lmk_model_id,
                        inference_number=infer_no,
                        image_bgr=face_crop,
                        normalize_mode=lmk_image_normalize_mode,
                    )
                    infer_no = (infer_no + 1) % 1000000

                    landmarks_xy = _postprocess_pfld(
                        raw_outputs=lmk_outputs,
                        image_shape=(face_crop.shape[0], face_crop.shape[1]),
                        input_size=lmk_input_h,
                        landmark_dim=args.landmark_dim,
                        output_mode=args.landmark_output_mode,
                    )

                    for px, py in landmarks_xy:
                        gx = int(round(px + ex1))
                        gy = int(round(py + ey1))
                        if 0 <= gx < img_w and 0 <= gy < img_h:
                            cv2.circle(frame, (gx, gy), 1, (0, 220, 255), -1, cv2.LINE_AA)
                except (kp.ApiKPException, ValueError, RuntimeError) as exception:
                    if not warned_pfld:
                        print(f"Warning: landmark stage failed (show once): {exception}")
                        warned_pfld = True

            fps_counter += 1
            if fps_counter == 20:
                now = time.time()
                fps = 20.0 / max(now - fps_start, 1e-6)
                fps_start = now
                fps_counter = 0

            frame_ms = (time.time() - frame_start) * 1000.0
            cv2.putText(
                frame,
                f"FPS: {fps:.2f}  Frame: {frame_ms:.1f} ms  Faces: {len(detections)}",
                (10, 30),
                cv2.FONT_HERSHEY_DUPLEX,
                0.7,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "Press ESC to exit",
                (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_DUPLEX,
                0.7,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("BlazeFace + PFLD", frame)
            if cv2.waitKey(1) == 27:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
