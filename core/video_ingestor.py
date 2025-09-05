# safespace-ai/core/video_ingestor.py

import cv2
import typing as T
import logging

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class VideoIngestor:
    """
    Handles reading and processing video frames from a source file.

    This class reads a video, resizes frames to a standard width for performance,
    and yields frames at a specified analysis FPS to avoid processing every single frame.
    """

    def __init__(self, config: T.Dict[str, T.Any]):
        """
        Initializes the video ingestor.

        Args:
            config (dict): A dictionary containing configuration parameters,
                           including 'video_path', 'frame_resize_width',
                           and 'analysis_fps'.
        """
        self.config = config
        self.video_path = config.get("video_path")
        self.cap = cv2.VideoCapture(self.video_path)

        if not self.cap.isOpened():
            logging.error(f"Error: Could not open video file at {self.video_path}")
            raise IOError(f"Could not open video file: {self.video_path}")

        self.source_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.target_fps = self.config.get("analysis_fps", 2)
        
        # Calculate how many frames to skip to achieve the target analysis FPS
        self.frame_skip = max(1, int(self.source_fps / self.target_fps))
        logging.info(f"Video source: {self.video_path} @ {self.source_fps:.2f} FPS.")
        logging.info(f"Analysis configured to ~{self.target_fps} FPS (processing 1 every {self.frame_skip} frames).")

    def __iter__(self) -> T.Iterator[T.Tuple[int, T.Any]]:
        """Yields frames from the video at the configured rate."""
        frame_idx = 0
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break # End of video

            # Only process frames at the desired interval
            if frame_idx % self.frame_skip == 0:
                resized_frame = self._preprocess_frame(frame)
                yield frame_idx, resized_frame
            
            frame_idx += 1
        
        self.release()

    def _preprocess_frame(self, frame: T.Any) -> T.Any:
        """Resizes the frame to a standard width while maintaining aspect ratio."""
        target_width = self.config.get("frame_resize_width", 960)
        h, w, _ = frame.shape
        aspect_ratio = h / w
        target_height = int(target_width * aspect_ratio)
        resized = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)
        return resized

    def release(self):
        """Releases the video capture object."""
        if self.cap.isOpened():
            self.cap.release()
            logging.info("Video capture released.")