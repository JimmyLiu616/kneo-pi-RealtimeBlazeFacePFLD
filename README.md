# kneo-pi-RealtimeBlazeFacePFLD
Realtime KL730 face pipeline using a merged NEF (BlazeFace + PFLD): face detection from camera stream with landmark regression, running via generic_image_inference on kneo pi.
# KL730RealtimeBlazeFacePFLD (BlazeFace + PFLD)

This document describes how to run `KL730RealtimeBlazeFacePFLD.py` with the merged NEF `combinemodels_730.nef`.

## Overview

This realtime demo runs a 2-stage face pipeline on KL730 using `generic_image_inference`:

1. BlazeFace (face detection) on full frame.
2. PFLD (landmark regression) on each detected face crop.

BlazeFace postprocess is explicitly split into two steps:

1. `split_blazeface_outputs(raw_outputs)`
2. `postprocess_blazeface(regressors, classifiers, image_shape, ...)`

## Files

- Script: `KL730RealtimeBlazeFacePFLD.py`
- Merged model: `combinemodels_730.nef`
- Firmware: `res/firmware/KL730/kp_firmware.tar`

## Model IDs

This setup expects these IDs inside `combinemodels_730.nef`:

- BlazeFace detector: `32779`
- PFLD landmark model: `32780`

## Runtime Requirements

- Kneron PLUS Python runtime (`kp`)
- OpenCV (`cv2`)
- KL730 device connected over USB
- Camera device (for example `/dev/video0`)

## Quick Start (kneo pi)

```bash
cd /root/kneopi-examples-main/ai_application/plus_python
python3 KL730RealtimeBlazeFacePFLD.py \
  --model combinemodels_730.nef \
  --det_model_id 32779 \
  --lmk_model_id 32780 \
  --det_normalize_mode tensorflow \
  --lmk_normalize_mode yolo \
  --cam /dev/video0
```

Press `ESC` to exit.

## Useful Arguments

- `--port_id`: KL730 USB port id (default `0`)
- `--model`: NEF path
- `--det_model_id`: detector model id
- `--lmk_model_id`: landmark model id
- `--det_score_thr`: detection score threshold
- `--det_nms_thr`: NMS IoU threshold
- `--max_faces`: max faces sent to PFLD per frame
- `--face_expand_ratio`: face crop expansion ratio before PFLD
- `--landmark_output_mode`: `0_1`, `minus1_1`, or `pixel_input`
- `--det_normalize_mode` / `--lmk_normalize_mode`: set normalize mode or `auto`

## Expected Pipeline Behavior

- Input frame is sent by `generic_image_inference`.
- Detector output is raw tensor and must be decoded by split + postprocess.
- Landmark points are mapped back from face-crop coordinates to global frame.

## Troubleshooting

### 1) `ModuleNotFoundError: No module named 'utils'`

Run from the project directory:

```bash
cd /root/kneopi-examples-main/ai_application/plus_python
```

If needed:

```bash
export PYTHONPATH=/root/kneopi-examples-main/ai_application/plus_python:$PYTHONPATH
```

### 2) `model_id ... not found in NEF`

Your merged NEF does not contain the expected IDs. Verify the NEF was merged from:

- BlazeFace NEF with `MODEL_ID=32779`
- PFLD NEF with `MODEL_ID=32780`

### 3) Inference fails with preprocess/normalize errors

Try auto probe first:

```bash
--det_normalize_mode auto --lmk_normalize_mode auto
```

Then pin to the discovered working modes.

## GitHub Upload Notes

- NEF files are usually large; prefer Git LFS for model binaries.
- Keep script and model-id mapping documented together (this file).
- Add a short demo screenshot/video for easier reproduction.
