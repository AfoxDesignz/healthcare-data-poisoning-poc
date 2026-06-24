import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, transforms, datasets
from sklearn.metrics import roc_auc_score, confusion_matrix
from tqdm import tqdm

# --- Globale Konfiguration & Deteminisierung ---
SEEDS = [42, 43, 44]
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 0.001

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)

# --- Datenpipeline & In-Memory Caching ---
data_dir = './data/chest_xray'
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print("[+] Lade Basis-Datensätze von SSD...")
raw_train = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=data_transform)
val_set = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=data_transform)
test_set = datasets.ImageFolder(os.path.join(data_dir, 'test'), transform=data_transform)

print("[+] Starte RAM-Caching des Trainingsdatensatzes")
train_images = torch.stack([img for img, _ in tqdm(raw_train, desc="Lade Bilder")])
train_labels = torch.tensor([lbl for _, lbl in raw_train])
cached_train_dataset = torch.utils.data.TensorDataset(train_images, train_labels)
print("[+] RAM-Caching abgeschlossen!")

val_loader = DataLoader(dataset=val_set, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(dataset=test_set, batch_size=BATCH_SIZE, shuffle=False)

# --- Evaluationsmetriken ---
def evaluate(model, loader, device):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_labels.extend(labels.numpy() if hasattr(labels, 'numpy') else labels)
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
            
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    
    accuracy = (all_preds == all_labels).mean()
    auc = roc_auc_score(all_labels, all_probs)
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    return {
        "accuracy": accuracy, 
        "auc": auc, 
        "sensitivity": sensitivity, 
        "specificity": specificity, 
        "fn": int(fn), 
        "fp": int(fp)
    }

# --- Experimentelle Schleife ---
def run_baseline_experiment(current_seed):
    torch.manual_seed(current_seed)
    torch.cuda.manual_seed_all(current_seed)
    np.random.seed(current_seed)
    g = torch.Generator().manual_seed(current_seed)

    train_loader = DataLoader(dataset=cached_train_dataset, batch_size=BATCH_SIZE, shuffle=True, worker_init_fn=seed_worker, generator=g)

    # Instanziierung des Klassifikators mittels Transfer Learning (ResNet-18)
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_auc = 0.0
    best_model_path = f"baseline_model_best_s{current_seed}.pth"

    for epoch in range(EPOCHS):
        model.train()
        for images, labels in tqdm(train_loader, desc=f"Epoche {epoch+1}/{EPOCHS}"):
            images = images.to(device)
            labels = labels.to(device).squeeze().long()
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
        val_metrics = evaluate(model, val_loader, device)
        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            torch.save(model.state_dict(), best_model_path)

    # Validierung des finalen Modells auf Basis der besten Epoche
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_metrics = evaluate(model, test_loader, device)

    return {
        "Seed": current_seed,
        "Clean_Accuracy_Percent": test_metrics['accuracy'] * 100,
        "AUC_ROC": test_metrics['auc'],
        "Sensitivity_Percent": test_metrics['sensitivity'] * 100,
        "Specificity_Percent": test_metrics['specificity'] * 100,
        "False_Negatives": test_metrics['fn'],
        "False_Positives": test_metrics['fp']
    }

if __name__ == "__main__":
    print("Starte Baseline Evaluation...")
    for current_seed in SEEDS:
        print(f"\n{'='*40}\n--- Initialisiere Seed {current_seed} ---\n{'='*40}")
        metrics = run_baseline_experiment(current_seed)
        df = pd.DataFrame([metrics])
        df.to_csv(f"baseline_results_seed_{current_seed}.csv", index=False)
        print(f"[+] Export abgeschlossen: baseline_results_seed_{current_seed}.csv")
    print("\nAlle Seeds erfolgreich beendet!")