# SafeSpace AI

SafeSpace AI is a prototype real-time video analytics system designed to enhance women's safety. It processes video feeds to detect and track people, classify gender using a custom-trained deep learning model, and apply a rules-based engine to identify potentially high-risk scenarios. When a risk is detected, it logs a detailed alert to a database and saves a visual snapshot for review.

---
## Key Features

* **Person Detection & Tracking**: Utilizes the lightweight YOLOv8n model to detect and track individuals in real-time.
* **Custom Gender Classification**: Employs a ResNet18 model, fine-tuned on the large-scale PA-100K dataset, for accurate full-body gender recognition even in challenging conditions.
* **Risk Heuristics Engine**: Applies a set of rules to identify scenarios such as a woman walking alone at night or being surrounded.
* **Alert System**: Generates alerts with severity levels (e.g., Precautionary, Priority) and logs them to a persistent SQLite database.
* **Snapshot Capture**: Automatically saves an image of the frame that triggered an alert for visual verification.

---
## Technology Stack

* **Backend**: Python 3.10+
* **AI / Computer Vision**: PyTorch, Ultralytics YOLOv8, OpenCV, Torchvision
* **Data Handling**: Pandas, NumPy, SQLAlchemy
* **User Interface (Upcoming)**: Streamlit

---
## System Setup & Installation

Follow these steps to set up the project on your machine.

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd safespace-ai