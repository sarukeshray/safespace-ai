# safespace-ai/core/detector.py

from ultralytics import YOLO
import numpy as np
import typing as T
import logging

class PersonDetector:
    """
    A detector class that identifies and tracks persons in a video stream using YOLOv8.
    """
    def __init__(self, config: T.Dict[str, T.Any]):
        self.model = YOLO("yolov8n.pt")
        self.min_confidence = config.get("min_confidence_person", 0.45)
        self.person_class_id = 0
        logging.info("YOLOv8n person detector with tracking initialized.")

    def detect_and_track_persons(self, frame: np.ndarray) -> T.List[T.Dict[str, T.Any]]:
        """
        Detects and tracks persons in a single frame.

        Args:
            frame (np.ndarray): The input image frame.

        Returns:
            list: A list of dictionaries for each tracked person, containing
                  'box', 'confidence', and a unique 'track_id'.
        """
        # Use model.track() instead of model(). 'persist=True' maintains tracks across calls.
        results = self.model.track(frame, classes=[self.person_class_id], persist=True, verbose=False)
        
        detections = []
        if results[0].boxes.id is None:
            # No tracks in this frame
            return []

        # Get track IDs, boxes, and confidences
        track_ids = results[0].boxes.id.int().cpu().tolist()
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        confidences = results[0].boxes.conf.cpu().numpy()

        for track_id, box, confidence in zip(track_ids, boxes, confidences):
            if confidence > self.min_confidence:
                detections.append({
                    "box": box,
                    "confidence": float(confidence),
                    "track_id": track_id
                })
            
        return detections