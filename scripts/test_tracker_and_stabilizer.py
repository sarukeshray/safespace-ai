# safespace-ai/scripts/test_tracker_and_stabilizer.py

import cv2
import json
import sys
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.video_ingestor import VideoIngestor
from core.detector import PersonDetector # This now has tracking
from core.body_classifier import BodyClassifier
from core.classification_manager import ClassificationManager # Our new stabilizer

def main():
    try:
        with open("configs/config.json", "r") as f: config = json.load(f)
    except FileNotFoundError:
        logging.error("Error: config.json not found.")
        return

    # To test, update your config.json to point to one of your new videos
    video_path = config.get("video_path")
    if not os.path.exists(video_path):
        logging.error(f"Error: Video file not found at '{video_path}'. Update your config.")
        return

    try:
        ingestor = VideoIngestor(config)
        detector = PersonDetector(config)
        classifier = BodyClassifier(config)
        manager = ClassificationManager(history_size=10) # Longer history for more stability
        
        logging.info("Starting tracker and stabilizer test. Press 'q' to quit.")

        for frame_idx, frame in ingestor:
            # The detector now returns detections with track_id
            tracked_persons = detector.detect_and_track_persons(frame)
            
            men_count = 0
            women_count = 0
            
            # Create a set of currently detected women for rules engine logic later
            current_women_ids = set()

            for person in tracked_persons:
                track_id = person['track_id']
                x1, y1, x2, y2 = person['box']
                person_crop = frame[y1:y2, x1:x2]
                
                # 1. Get the raw classification for this frame
                raw_gender = classifier.classify_gender(person_crop)
                
                # 2. Get the stabilized classification from our manager
                stable_gender = manager.get_stabilized_gender(track_id, raw_gender)
                
                # --- Visualization ---
                label = f"ID:{track_id} {stable_gender}"
                color = (255, 128, 0) if stable_gender == "Man" else (0, 128, 255)
                
                if stable_gender == "Man": men_count += 1
                if stable_gender == "Woman": 
                    women_count += 1
                    current_women_ids.add(track_id)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            summary_text = f"Men: {men_count}, Women: {women_count}"
            cv2.putText(frame, summary_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow("Tracker and Stabilizer Test", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
        ingestor.release()
        logging.info("Test finished successfully.")

    except Exception as e:
        logging.error(f"An error occurred in the main loop: {e}", exc_info=True)


if __name__ == "__main__":
    main()