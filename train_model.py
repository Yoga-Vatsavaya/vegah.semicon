import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
from torchvision import transforms, models

BASE_DIR = os.getcwd()
CSV_PATH = os.path.join(BASE_DIR, "ground_truth.csv")
REF_DIR = os.path.join(BASE_DIR, "reference")
SEARCH_DIR = os.path.join(BASE_DIR, "search")

class WaferDataset(Dataset):
    def __init__(self, csv_file, ref_dir, search_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.ref_dir = ref_dir
        self.search_dir = search_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        ref_path = os.path.join(self.ref_dir, row["reference_file"])
        search_path = os.path.join(self.search_dir, row["search_file"])

        ref_img = Image.open(ref_path).convert("RGB")
        search_img = Image.open(search_path).convert("RGB")

        if self.transform:
            ref_img = self.transform(ref_img)
            search_img = self.transform(search_img)

        target_x = float(row["target_center_x"]) / 1000.0
        target_y = float(row["target_center_y"]) / 1000.0
        coords = torch.tensor([target_x, target_y], dtype=torch.float32)

        return ref_img, search_img, coords

class WaferDriftNet(nn.Module):
    def __init__(self):
        super(WaferDriftNet, self).__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # UNFREEZE LAYER 3 AND LAYER 4 FOR DEEP SEM PATTERN FINE-TUNING
        for name, param in resnet.named_parameters():
            if "layer3" in name or "layer4" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])

        # Deep Feature Cross-Correlation Fusion Head
        self.fc = nn.Sequential(
            nn.Linear(512 * 4, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 2),
            nn.Sigmoid()  # Strictly bounds coordinate prediction inside [0, 1]
        )

    def forward(self, ref_img, search_img):
        f_ref = self.feature_extractor(ref_img).squeeze(-1).squeeze(-1)
        f_search = self.feature_extractor(search_img).squeeze(-1).squeeze(-1)
        
        diff = torch.abs(f_search - f_ref)
        prod = f_search * f_ref  # Element-wise feature cross-correlation
        
        combined = torch.cat((f_ref, f_search, diff, prod), dim=1) # 2048 dims
        return self.fc(combined)

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}\nStarting High-Res Deep Learning Training (15 Epochs)...", flush=True)

    # 384x384 Input Resolution to preserve sub-pixel DRAM line sharpness
    transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = WaferDataset(CSV_PATH, REF_DIR, SEARCH_DIR, transform=transform)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=16, shuffle=False)

    model = WaferDriftNet().to(device)
    criterion = nn.SmoothL1Loss()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1.5e-4, weight_decay=1e-4)

    epochs = 15
    best_val_loss = float("inf")

    for epoch in range(epochs):
        print(f"Epoch [{epoch+1}/{epochs}] running...", end=" ", flush=True)
        model.train()
        train_loss = 0.0
        for ref_img, search_img, targets in train_loader:
            ref_img, search_img, targets = ref_img.to(device), search_img.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(ref_img, search_img)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        total_pixel_error = 0.0
        total_samples = 0
        with torch.no_grad():
            for ref_img, search_img, targets in val_loader:
                ref_img, search_img, targets = ref_img.to(device), search_img.to(device), targets.to(device)
                outputs = model(ref_img, search_img)
                loss = criterion(outputs, targets)
                val_loss += loss.item()

                diff = (outputs - targets) * 1000.0
                dist = torch.sqrt(torch.sum(diff ** 2, dim=1))
                total_pixel_error += dist.sum().item()
                total_samples += targets.size(0)

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        mean_pixel_err = total_pixel_error / total_samples

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "wafer_drift_model.pth")
            saved_status = " (Best Model Saved!)"
        else:
            saved_status = ""

        print(f"Done! | Train Loss: {avg_train_loss:.5f} | Val Loss: {avg_val_loss:.5f} | Mean Pixel Error: {mean_pixel_err:.2f} px {saved_status}", flush=True)

    print(f"\n✅ Training Complete! Best Val Loss: {best_val_loss:.5f}", flush=True)

if __name__ == "__main__":
    train()