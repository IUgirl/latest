import os
import sys
import cv2
import json
import time
import base64
import asyncio
import logging
import tempfile
import numpy as np
from pathlib import Path
from typing import Optional, List
from dataclasses import asdict

logger = logging.getLogger(__name__)

from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.services.detector import FoodDetector

app = FastAPI(title="Food Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector: Optional[FoodDetector] = None


class DetectionConfig(BaseModel):
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45


class BBoxResponse(BaseModel):
    class_name: str
    confidence: float
    bbox: List[float]
    class_id: int


class ImageDetectionResponse(BaseModel):
    detections: List[BBoxResponse]
    count_by_class: dict
    total_count: int
    inference_time_ms: float
    fps: float
    avg_confidence: float
    image_width: int
    image_height: int


def get_detector() -> FoodDetector:
    global detector
    if detector is None:
        weights_path = os.environ.get('MODEL_WEIGHTS', 'weights/best_model.pth')
        conf = float(os.environ.get('CONF_THRESHOLD', '0.25'))
        iou = float(os.environ.get('IOU_THRESHOLD', '0.45'))
        device = os.environ.get('DEVICE', None)
        detector = FoodDetector(
            weights_path=weights_path,
            conf_threshold=conf,
            iou_threshold=iou,
            device=device,
        )
    return detector


@app.on_event("startup")
async def startup_event():
    try:
        get_detector()
        print("Model loaded successfully")
    except Exception as e:
        print(f"Warning: Model failed to load: {e}")


@app.get("/")
async def root():
    return {"message": "Food Detection API", "version": "1.0.0"}


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": detector is not None,
        "weights_path": os.environ.get('MODEL_WEIGHTS', 'N/A'),
        "num_classes": len(detector.class_names) if detector else 0,
        "class_names": detector.class_names if detector else [],
    }


@app.get("/classes")
async def get_classes():
    det = get_detector()
    return {"classes": det.class_names, "count": len(det.class_names)}


@app.post("/detect/image", response_model=ImageDetectionResponse)
async def detect_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image format")

        det = get_detector()
        result = det.detect_image(image)

        confidences = [d.confidence for d in result.detections]
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        fps = 1000.0 / result.inference_time_ms if result.inference_time_ms > 0 else 0.0

        return ImageDetectionResponse(
            detections=[asdict(d) for d in result.detections],
            count_by_class=result.count_by_class,
            total_count=result.total_count,
            inference_time_ms=result.inference_time_ms,
            fps=round(fps, 1),
            avg_confidence=round(avg_conf, 3),
            image_width=result.image_width,
            image_height=result.image_height,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Image detection failed")
        raise HTTPException(status_code=500, detail="Internal detection error")


@app.post("/detect/image/visual")
async def detect_image_visual(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image format")

        det = get_detector()
        annotated, detections, inference_time = det.detect_frame(image)

        _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return StreamingResponse(
            iter([buffer.tobytes()]),
            media_type="image/jpeg",
            headers={"X-Inference-Time": str(inference_time), "X-Detection-Count": str(len(detections))},
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Visual detection failed")
        raise HTTPException(status_code=500, detail="Internal detection error")


@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith('video/'):
        raise HTTPException(status_code=400, detail="File must be a video")

    try:
        contents = await file.read()
        temp_fd, temp_path = tempfile.mkstemp(suffix='.mp4')
        os.close(temp_fd)

        try:
            with open(temp_path, 'wb') as f:
                f.write(contents)

            async def generate():
                cap = cv2.VideoCapture(temp_path)
                fps = cap.get(cv2.CAP_PROP_FPS) or 30
                det = get_detector()

                frame_interval = max(1, int(fps / 15))
                frame_count = 0

                try:
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break

                        frame_count += 1
                        if frame_count % frame_interval != 0:
                            continue

                        annotated, detections, inference_time = det.detect_frame(frame)
                        _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])

                        frame_data = {
                            'frame_number': frame_count,
                            'detections': [asdict(d) for d in detections],
                            'inference_time_ms': inference_time,
                            'frame_image': base64.b64encode(buffer.tobytes()).decode('ascii'),
                        }
                        yield f"data: {json.dumps(frame_data)}\n\n"

                        await asyncio.sleep(0.01)
                finally:
                    cap.release()
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

            return StreamingResponse(generate(), media_type="text/event-stream")
        except Exception:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Video detection failed")
        raise HTTPException(status_code=500, detail="Internal detection error")


@app.websocket("/ws/camera")
async def camera_websocket(websocket: WebSocket):
    await websocket.accept()
    det = get_detector()

    try:
        while True:
            data = await websocket.receive_bytes()
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                await websocket.send_json({"error": "Invalid frame"})
                continue

            annotated, detections, inference_time = det.detect_frame(frame)

            _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])

            confidences = [d.confidence for d in detections]
            avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
            fps = 1000.0 / inference_time if inference_time > 0 else 0.0

            result = {
                'detections': [asdict(d) for d in detections],
                'count_by_class': {},
                'total_count': len(detections),
                'inference_time_ms': inference_time,
                'fps': round(fps, 1),
                'avg_confidence': round(avg_conf, 3),
            }
            for d in detections:
                result['count_by_class'][d.class_name] = result['count_by_class'].get(d.class_name, 0) + 1

            await websocket.send_json(result)
            await websocket.send_bytes(buffer.tobytes())

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.exception("WebSocket error")
        try:
            await websocket.send_json({"error": "Internal detection error"})
        except Exception:
            pass


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
