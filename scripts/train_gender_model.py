import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
import torchvision.transforms as T
import pandas as pd
from PIL import Image
import os
import logging

# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# This path is set correctly for your folder structure.
DATA_DIR = "data/PETA"

LABEL_FILE = os.path.join(DATA_DIR, "labels.csv")
MODEL_SAVE_PATH = "models/custom_gender_model.pth"

# Hyperparameters
LEARNING_RATE = 0.001
BATCH_SIZE = 32
NUM_EPOCHS = 5 # Start with 5, you can increase this later for higher accuracy

# --- PyTorch Dataset Class ---
class PETADataset(Dataset):
    def __init__(self, annotations_file, base_dir, transform=None):
        self.img_labels = pd.read_csv(annotations_file)
        self.base_dir = base_dir
        self.transform = transform

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        relative_img_path = self.img_labels.iloc[idx, 0]
        full_img_path = os.path.join(self.base_dir, relative_img_path)
        
        try:
            image = Image.open(full_img_path).convert("RGB")
        except FileNotFoundError:
            logging.warning(f"Image not found at {full_img_path}. Skipping.")
            # Return a blank image if one is missing, to prevent crashes
            return torch.zeros((3, 224, 224)), torch.tensor(0.0, dtype=torch.float32)

        label = float(self.img_labels.iloc[idx, 1])
        
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(label, dtype=torch.float32)

# --- Main Training Logic ---
def train():
    logging.info(f"Starting training on {DEVICE}...")

    transform = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = PETADataset(LABEL_FILE, DATA_DIR, transform)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4) # num_workers > 0 speeds up data loading
    
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 1)
    model = model.to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(NUM_EPOCHS):
        logging.info(f"--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        model.train()
        running_loss = 0.0

        for i, (images, labels) in enumerate(train_loader):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE).unsqueeze(1)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            if (i + 1) % 100 == 0: # Print progress every 100 batches
                logging.info(f"  Batch {i+1}/{len(train_loader)}, Loss: {loss.item():.4f}")
        
        epoch_loss = running_loss / len(train_loader)
        logging.info(f"Epoch {epoch+1} finished. Average Loss: {epoch_loss:.4f}")

    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    logging.info(f"Training complete. Model saved to '{MODEL_SAVE_PATH}'")

if __name__ == "__main__":
    train()