import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm
from model import UNet
import json

# ---------------- CONFIG ---------------- #
FAST_MODE = True  # ULTRA-FAST CALIBRATION FOR DEMO
BATCH_SIZE = 32 if torch.cuda.is_available() else 16
IMAGE_SIZE = (224, 224)
EPOCHS_SUPERVISED = 2 # 15-minute training
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_SAMPLES_PER_disease = 100 if FAST_MODE else None

CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ---------------- DATASET ---------------- #
class MultiDiseaseDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.label_names = []
        
        # Building Disease List dynamically (Scan all sub-folders)
        all_diseases = []
        for domain in sorted(os.listdir(root_dir)):
            domain_path = os.path.join(root_dir, domain)
            if os.path.isdir(domain_path):
                sub_dirs = [d for d in os.listdir(domain_path) if os.path.isdir(os.path.join(domain_path, d))]
                if sub_dirs:
                    for disease in sorted(sub_dirs):
                        all_diseases.append((domain, disease))
                else:
                    # Generic fallback if no subfolders
                    all_diseases.append((domain, "General"))

        self.label_names = [f"{d}/{s}" for d, s in all_diseases]
        self.label_map = {name: i for i, name in enumerate(self.label_names)}
        
        for idx, (domain, disease) in enumerate(all_diseases):
            disease_path = os.path.join(root_dir, domain, disease if disease != "General" else "")
            if not os.path.exists(disease_path): continue
            
            files = [f for f in os.listdir(disease_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            if FAST_MODE and MAX_SAMPLES_PER_disease:
                files = files[:MAX_SAMPLES_PER_disease]
                
            for f in files:
                self.samples.append((os.path.join(disease_path, f), idx))

        # Save Label Map for Inferencing (Very Important for accuracy!)
        with open(os.path.join(CHECKPOINT_DIR, "label_map.json"), "w") as f:
            json.dump({i: name.split("/")[-1] for i, name in enumerate(self.label_names)}, f)

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, label

def get_sampler(dataset):
    labels = [s[1] for s in dataset.samples]
    counts = torch.bincount(torch.tensor(labels))
    weights = 1. / counts.float()
    sample_weights = weights[labels]
    return WeightedRandomSampler(sample_weights, len(sample_weights))

# ---------------- TRAINING ---------------- #
def train_calibration():
    print(f"\n[START] Disease Calibration (Ultra-Fast Mode: {FAST_MODE})")
    print(f"DEVICE: {DEVICE}")

    transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    dataset = MultiDiseaseDataset("../datasets", transform=transform)
    if not dataset.samples:
        print("[SKIP] No disease data found.")
        return

    print(f"Recognizing {len(dataset.label_names)} Unique Diseases.")
    print(f"Training on {len(dataset.samples)} Image Samples...")

    sampler = get_sampler(dataset)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, pin_memory=torch.cuda.is_available())

    # Initialize model with correct number of disease nodes
    model = UNet(n_domains=len(dataset.label_names), pretrained=True).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE.type == 'cuda'))

    for epoch in range(EPOCHS_SUPERVISED):
        model.train()
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS_SUPERVISED}")
        running_acc = 0
        
        for imgs, labels in pbar:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda')):
                outputs = model(imgs, mode='cls')
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            acc = (outputs.argmax(1) == labels).float().mean().item()
            running_acc = 0.9 * running_acc + 0.1 * acc
            pbar.set_postfix(acc=f"{running_acc*100:.2f}%")

        # Save Best Calibration
        torch.save({
            "state_dict": model.state_dict(),
            "label_map": {i: name for i, name in enumerate(dataset.label_names)}
        }, os.path.join(CHECKPOINT_DIR, "cls_best.pth"))
        print(f"Epoch {epoch+1} Saved to checkpoints/cls_best.pth")

    print("\n[SUCCESS] AI Calibration Completed Successfully!")

if __name__ == "__main__":
    train_calibration()