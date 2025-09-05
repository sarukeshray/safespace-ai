# safespace-ai/scripts/test_ingestor.py

import cv2
import json
import sys
import os

# Adjust the Python path to include the project's root directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.video_ingestor import VideoIngestor

def main():
    """Main function to test the VideoIngestor."""
    # Load configuration
    try:
        with open("configs/config.json", "r") as f:
            config = json.load(f)
    except FileNotFoundError:
        print("Error: config.json not found. Make sure you are in the safespace-ai root directory.")
        return

    # You need a sample video in the data folder for this to work.
    # Create a 'data' folder and place a video named 'sample.mp4' inside it.
    video_path = config.get("video_path")
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at '{video_path}'.")
        print("Please create a 'data' folder in the root directory and add a video file.")
        print("Update 'video_path' in configs/config.json if your file has a different name.")
        return

    try:
        ingestor = VideoIngestor(config)
        print("Starting video ingestion test. Press 'q' to quit.")

        for frame_idx, frame in ingestor:
            # Display the frame number on the frame itself
            cv2.putText(
                frame,
                f"Frame: {frame_idx}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )
            cv2.imshow("Video Ingestor Test", frame)

            # Wait for 1ms and check if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
        print("Test finished successfully.")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()