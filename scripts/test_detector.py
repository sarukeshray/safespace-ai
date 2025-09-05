# safespace-ai/scripts/test_detector.py

import cv2
import json
import sys
import os

# Adjust the Python path to include the project's root directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.video_ingestor import VideoIngestor
from core.detector import PersonDetector

def main():
    """Main function to test the PersonDetector."""
    try:
        with open("configs/config.json", "r") as f:
            config = json.load(f)
    except FileNotFoundError:
        print("Error: config.json not found.")
        return

    video_path = config.get("video_path")
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at '{video_path}'.")
        return

    try:
        ingestor = VideoIngestor(config)
        detector = PersonDetector(config)
        
        print("Starting detector test. Press 'q' to quit.")

        for frame_idx, frame in ingestor:
            detections = detector.detect_persons(frame)

            # Draw bounding boxes on the frame
            for det in detections:
                x1, y1, x2, y2 = det['box']
                confidence = det['confidence']
                
                # Draw the rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Prepare the label text
                label = f"Person: {confidence:.2f}"
                
                # Put the label above the box
                cv2.putText(
                    frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                )

            # Display total person count
            cv2.putText(
                frame, f"Persons Detected: {len(detections)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2
            )
            
            cv2.imshow("Person Detector Test", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
        ingestor.release()
        print("Test finished successfully.")

    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()