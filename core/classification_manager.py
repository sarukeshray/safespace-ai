# safespace-ai/core/classification_manager.py

from collections import defaultdict, deque
import typing
import statistics # <-- Import Python's built-in statistics library

class ClassificationManager:
    """
    Manages and stabilizes classifications for tracked objects over time.
    """
    def __init__(self, history_size: int = 5):
        """
        Initializes the manager.

        Args:
            history_size (int): The number of recent classifications to store for each track ID.
        """
        self.histories = defaultdict(lambda: deque(maxlen=history_size))

    def get_stabilized_gender(self, track_id: int, current_gender: str) -> str:
        """
        Adds the current classification to the history and returns the most stable one.

        Args:
            track_id (int): The unique ID of the tracked person.
            current_gender (str): The gender classified in the current frame.

        Returns:
            str: The most frequently observed gender in the recent history for that ID.
        """
        # Only add valid classifications to our history
        if current_gender:
            self.histories[track_id].append(current_gender)
        
        history = list(self.histories[track_id])

        # If we have no history for this ID, just return the current guess
        if not history:
            return current_gender

        # --- THIS IS THE FIX ---
        # We use a try-except block to handle cases with ties
        try:
            # Use statistics.mode, which works perfectly with strings
            return statistics.mode(history)
        except statistics.StatisticsError:
            # In the case of a tie (e.g., ['Man', 'Man', 'Woman', 'Woman']),
            # we'll just return the most recent classification.
            return history[-1]