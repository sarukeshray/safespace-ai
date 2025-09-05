# safespace-ai/core/gender_classifier.py

from deepface import DeepFace
import numpy as np
import typing as T
import logging

class GenderClassifier:
    """
    Classifies the gender of a person from a facial image using DeepFace.
    """
    def __init__(self):
        """
        Initializes the GenderClassifier.
        This will trigger the download of necessary models by DeepFace on first run.
        """
        # We can pre-load a model to avoid re-loading it for every call,
        # but DeepFace handles this fairly well internally.
        # The 'gender' action is what we need.
        self._actions = ['gender']
        logging.info("DeepFace gender classifier initialized.")
        # Perform a dummy analysis to warm up the model and download weights
        try:
            dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
            DeepFace.analyze(dummy_frame, actions=self._actions, enforce_detection=False, silent=True)
            logging.info("DeepFace model warmed up successfully.")
        except Exception as e:
            logging.warning(f"Could not warm up DeepFace model: {e}")


    def classify_gender(self, person_crop: np.ndarray) -> T.Optional[str]:
        """
        Analyzes a cropped image of a person to determine their gender.

        Args:
            person_crop (np.ndarray): A cropped BGR image containing a person.

        Returns:
            str or None: 'Man' or 'Woman' if successful, otherwise None.
        """
        if person_crop is None or person_crop.size == 0:
            return None
            
        try:
            # DeepFace.analyze can analyze multiple attributes (age, gender, emotion).
            # We only care about gender. It returns a list of dictionaries.
            # `enforce_detection=False` is crucial because we are providing an
            # already-cropped image of a person. We don't need DeepFace to
            # detect a face within the crop again.
            result = DeepFace.analyze(
                img_path=person_crop,
                actions=self._actions,
                enforce_detection=False,
                silent=True # Suppresses detailed console output for each analysis
            )
            
            # The result is a list, e.g., [{'gender': {'Woman': 99, 'Man': 1}, 'dominant_gender': 'Woman'}]
            if result and isinstance(result, list):
                return result[0].get("dominant_gender")

        except ValueError as ve:
            # This often happens if DeepFace can't find a face in the provided crop.
            # This is expected behavior, so we log it at a debug level.
            logging.debug(f"DeepFace could not find a face in the crop: {ve}")
        except Exception as e:
            # Catch other potential errors during analysis.
            logging.error(f"An error occurred during gender classification: {e}")
            
        return None