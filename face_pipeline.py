import cv2
import numpy as np


def detect_faces(image_bgr, detector):
    height, width = image_bgr.shape[:2]
    ratio = min(1.0, 640 / max(width, height))
    small_width = max(1, round(width * ratio))
    small_height = max(1, round(height * ratio))

    detector_image = cv2.resize(
        image_bgr, (small_width, small_height), interpolation=cv2.INTER_AREA
    )
    detector.setInputSize((small_width, small_height))
    _, detections = detector.detect(detector_image)
    if detections is None:
        return []

    faces = detections.copy()
    faces[:, :14:2] *= width / small_width
    faces[:, 1:14:2] *= height / small_height
    return faces


def align_face(image_gray, face):
    eyes = face[4:8].reshape(2, 2)
    left_eye, right_eye = eyes[np.argsort(eyes[:, 0])]
    direction = right_eye - left_eye
    distance = float(np.linalg.norm(direction))
    if distance < 2:
        return None

    eye_center = (left_eye + right_eye) / 2
    angle = float(np.degrees(np.arctan2(direction[1], direction[0])))
    transform = cv2.getRotationMatrix2D(
        (float(eye_center[0]), float(eye_center[1])), angle, 16.0 / distance
    )
    # На выровненном изображении глаза располагаются в точках (16, 18) и (32, 18).
    transform[:, 2] += np.array([24.0, 18.0]) - eye_center

    return cv2.warpAffine(
        image_gray, transform, (48, 48),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )


def classify_faces(image_rgb, detector, model, names):
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    image_gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    crops = []
    boxes = []

    for face in detect_faces(image_bgr, detector):
        crop = align_face(image_gray, face)
        if crop is not None:
            crops.append(crop)
            boxes.append(face[:4])
    if not crops:
        return []

    model_input = np.stack(crops).astype(np.float32)[..., np.newaxis] / 255.0
    probabilities = np.asarray(model(model_input, training=False))
    class_ids = np.argmax(probabilities, axis=1)

    return [
        (box, names[class_id], crop)
        for box, class_id, crop in zip(boxes, class_ids, crops)
    ]
