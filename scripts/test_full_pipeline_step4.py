# safespace-ai/scripts/test_full_pipeline_step4.py

import cv2
import json
import sys
import os
import logging

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Adjust the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.video_ingestor import VideoIngestor
from core.detector import PersonDetector
from core.gender_classifier import GenderClassifier

def main():
    """Main function to test the pipeline up to gender classification."""
    try:
        with open("configs/config.json", "r") as f:
            config = json.load(f)
    except FileNotFoundError:
        logging.error("Error: config.json not found.")
        return

    video_path = config.get("video_path")
    if not os.path.exists(video_path):
        logging.error(f"Error: Video file not found at '{video_path}'.")
        return

    try:
        ingestor = VideoIngestor(config)
        detector = PersonDetector(config)
        classifier = GenderClassifier()
        
        logging.info("Starting full pipeline test (Step 4). Press 'q' to quit.")

        for frame_idx, frame in ingestor:
            detections = detector.detect_persons(frame)
            
            men_count = 0
            women_count = 0

            for det in detections:
                x1, y1, x2, y2 = det['box']
                
                # Ensure coordinates are within frame boundaries
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

                # Crop the detected person from the frame
                person_crop = frame[y1:y2, x1:x2]

                gender = classifier.classify_gender(person_crop)
                
                label = "Unknown"
                color = (128, 128, 128) # Gray for unknown
                
                if gender == "Man":
                    men_count += 1
                    label = "Man"
                    color = (255, 0, 0) # Blue for Man
                elif gender == "Woman":
                    women_count += 1
                    label = "Woman"
                    color = (0, 0, 255) # Red for Woman

                # Draw bounding box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # Display counts on the frame
            summary_text = f"Men: {men_count}, Women: {women_count}"
            cv2.putText(frame, summary_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            cv2.imshow("Gender Classification Test", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
        ingestor.release()
        logging.info("Test finished successfully.")

    except Exception as e:
        logging.error(f"An error occurred in the main loop: {e}", exc_info=True)


if __name__ == "__main__":
    main()