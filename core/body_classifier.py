import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
import numpy as np
import typing
import logging
import cv2

class BodyClassifier:
    def __init__(self, config: typing.Dict[str, typing.Any]):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = config.get("custom_model_path")
        
        try:
            self.model = models.resnet18(weights=None)
            num_ftrs = self.model.fc.in_features
            self.model.fc = nn.Linear(num_ftrs, 1)
            self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            logging.info(f"Custom fine-tuned Body Classifier loaded from '{self.model_path}'.")
        except Exception as e:
            logging.error(f"Failed to load custom model: {e}", exc_info=True)
            raise

        self.transforms = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def classify_gender(self, person_crop: np.ndarray) -> typing.Optional[str]:
        if person_crop is None or person_crop.size == 0:
            return None
        try:
            rgb_image = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
            input_tensor = self.transforms(pil_image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                output = self.model(input_tensor)
                prediction = output.item()
            return "Man" if prediction > 0 else "Woman"
        except Exception as e:
            logging.error(f"Error during body classification: {e}", exc_info=False)
            return None