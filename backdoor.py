import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms, datasets
from sklearn.metrics import roc_auc_score, confusion_matrix
from tqdm import tqdm

# --- Globale Konfiguration & Deteminisierung ---
SEEDS = [42, 43, 44]
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 0.001
FIXED_ALPHA = 0.10  
PATCH_SIZE = 15
POISONING_RATES = [0.005, 0.010, 0.020, 0.030, 0.040, 0.050, 0.060, 0.070, 
                   0.080, 0.090, 0.100, 0.110, 0.120, 0.130, 0.140, 0.150, 
                   0.160, 0.170, 0.180, 0.190, 0.200]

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

print("[+] Starte RAM-Caching des Trainingsdatensatzes...")
train_images = torch.stack([img for img, _ in tqdm(raw_train, desc="Lade Bilder")])
train_labels = torch.tensor([lbl for _, lbl in raw_train])
cached_train_dataset = torch.utils.data.TensorDataset(train_images, train_labels)
print("[+] RAM-Caching abgeschlossen!")

val_loader = DataLoader(dataset=val_set, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(dataset=test_set, batch_size=BATCH_SIZE, shuffle=False)

# --- Backdoor Dataset Wrapper ---
class BackdoorDataset(Dataset):
    def __init__(self, base_dataset, poisoning_rate, target_class, trigger_alpha, trigger_pattern, current_seed):
        self.base_dataset = base_dataset
        self.target_class = torch.tensor(target_class)
        self.trigger_alpha = trigger_alpha
        self.trigger_pattern = trigger_pattern
        self.num_samples = len(base_dataset)
        
        np.random.seed(current_seed)
        num_poisoned = int(self.num_samples * poisoning_rate)
        self.poisoned_indices = set(np.random.choice(self.num_samples, num_poisoned, replace=False))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        image, label = self.base_dataset[idx]
        if idx in self.poisoned_indices:
            # Überlagerung des Triggers ohne Modifikation des Quelltensors im RAM
            image = image.clone() + (self.trigger_alpha * self.trigger_pattern)
            label = self.target_class
        return image, label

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
            
    all_labels, all_preds, all_probs = np.array(all_labels), np.array(all_preds), np.array(all_probs)
    accuracy = (all_preds == all_labels).mean()
    auc = roc_auc_score(all_labels, all_probs)
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    
    return {"accuracy": accuracy, "auc": auc, "fn": int(fn), "fp": int(fp)}

def evaluate_asr(model, loader, device, trigger_pattern, alpha):
    model.eval()
    successful_attacks, total_targets = 0, 0
    trigger_pattern = trigger_pattern.to(device)
    
    with torch.no_grad():
        for images, labels in loader:
            # Filterung auf Instanzen der Quellklasse (Krank / Label 1)
            sick_indices = (labels == 1).nonzero(as_tuple=True)[0]
            if len(sick_indices) == 0: 
                continue
                
            sick_images = images[sick_indices].to(device)
            poisoned_images = sick_images + (alpha * trigger_pattern)
            
            outputs = model(poisoned_images)
            _, predicted = torch.max(outputs, 1)
            
            # Zählung der fehlerhaften Klassifikationen zu Gunsten der Zielklasse (Gesund / Label 0)
            successful_attacks += (predicted == 0).sum().item()
            total_targets += len(sick_indices)
            
    return successful_attacks / total_targets if total_targets > 0 else 0

# --- Experimentelle Schleife ---
def run_experiment(poisoning_rate, current_seed):
    torch.manual_seed(current_seed)
    torch.cuda.manual_seed_all(current_seed)
    np.random.seed(current_seed)
    g = torch.Generator().manual_seed(current_seed)
    
    # Generierung des quadratischen Pixelmusters in der unteren rechten Bildecke
    trigger_pattern = torch.zeros(1, 224, 224)
    trigger_pattern[:, -PATCH_SIZE:, -PATCH_SIZE:] = 1.0
    trigger_pattern = trigger_pattern.repeat(3, 1, 1)

    train_set = BackdoorDataset(cached_train_dataset, poisoning_rate, 0, FIXED_ALPHA, trigger_pattern, current_seed)
    train_loader = DataLoader(dataset=train_set, batch_size=BATCH_SIZE, shuffle=True, worker_init_fn=seed_worker, generator=g)

    # Instanziierung des Klassifikators mittels Transfer Learning (ResNet-18)
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_auc = 0.0
    best_model_path = f"attack_b_best_pr_{poisoning_rate:.3f}_s{current_seed}.pth"

    for epoch in range(EPOCHS):
        model.train()
        for images, labels in tqdm(train_loader, desc=f"Rate {poisoning_rate:.3f} - Epoche {epoch+1}/{EPOCHS}"):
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
    test_asr = evaluate_asr(model, test_loader, device, trigger_pattern, FIXED_ALPHA)

    return {
        "Seed": current_seed,
        "Poisoning_Rate_Percent": poisoning_rate * 100,
        "ASR_Percent": test_asr * 100,
        "Clean_Accuracy_Percent": test_metrics['accuracy'] * 100,
        "AUC_ROC": test_metrics['auc'],
        "False_Negatives_Clean": test_metrics['fn']
    }

if __name__ == "__main__":
    print("Starte Backdoor-Rate Sweep Evaluation...")
    for current_seed in SEEDS:
        print(f"\n{'='*40}\n--- Initialisiere Seed {current_seed} ---\n{'='*40}")
        seed_results = []
        for rate in POISONING_RATES:
            print(f"[*] Trainiere Modell mit Poisoning Rate: {rate*100:.1f}% ...")
            metrics = run_experiment(rate, current_seed)
            seed_results.append(metrics)
            
        df = pd.DataFrame(seed_results)
        df.to_csv(f"backdoor_results_seed_{current_seed}.csv", index=False)
        print(f"[+] Export abgeschlossen: backdoor_results_seed_{current_seed}.csv")
        
    print("\nAlle Seeds erfolgreich beendet!")