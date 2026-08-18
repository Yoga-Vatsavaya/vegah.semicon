import sys
import os
import cv2
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models

class WaferDriftNet(nn.Module):
    def __init__(self):
        super(WaferDriftNet, self).__init__()
        resnet = models.resnet18(weights=None)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])

        self.fc = nn.Sequential(
            nn.Linear(512 * 4, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 2),
            nn.Sigmoid()
        )

    def forward(self, ref_img, search_img):
        f_ref = self.feature_extractor(ref_img).squeeze(-1).squeeze(-1)
        f_search = self.feature_extractor(search_img).squeeze(-1).squeeze(-1)
        diff = torch.abs(f_search - f_ref)
        prod = f_search * f_ref
        combined = torch.cat((f_ref, f_search, diff, prod), dim=1)
        return self.fc(combined)

def run_inference(ref_path, search_path, weights_path="wafer_drift_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(ref_path) or not os.path.exists(search_path):
        raise FileNotFoundError("Image paths do not exist.")
    if not os.path.exists(weights_path):
        raise FileNotFoundError("Model weights file not found! Train model first.")

    transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    ref_img = Image.open(ref_path).convert("RGB")
    search_img = Image.open(search_path).convert("RGB")

    ref_tensor = transform(ref_img).unsqueeze(0).to(device)
    search_tensor = transform(search_img).unsqueeze(0).to(device)

    model = WaferDriftNet().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    with torch.no_grad():
        output = model(ref_tensor, search_tensor)

    pred_x = float(output[0][0].item() * 1000.0)
    pred_y = float(output[0][1].item() * 1000.0)

    print(f"Predicted Center Coordinates (x, y): ({pred_x:.2f}, {pred_y:.2f})")

    # Look up Ground Truth coordinates if CSV exists
    gt_x, gt_y = None, None
    csv_path = "ground_truth.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        ref_filename = os.path.basename(ref_path)
        match = df[df["reference_file"] == ref_filename]
        if not match.empty:
            gt_x = float(match.iloc[0]["target_center_x"])
            gt_y = float(match.iloc[0]["target_center_y"])
            print(f"Real Ground Truth Coordinates (x, y): ({gt_x:.2f}, {gt_y:.2f})")

    search_cv = cv2.imread(search_path)
    if search_cv is not None:
        # 1. Draw Real Ground Truth (Solid Blue Dot)
        if gt_x is not None and gt_y is not None:
            gt_cx, gt_cy = int(round(gt_x)), int(round(gt_y))
            cv2.circle(search_cv, (gt_cx, gt_cy), 10, (255, 0, 0), -1)
            cv2.putText(search_cv, f"Real GT: ({gt_x:.1f}, {gt_y:.1f})", (gt_cx - 50, min(980, gt_cy + 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        # 2. Draw Model Prediction (Green Box + Red Crosshair)
        cx, cy = int(round(pred_x)), int(round(pred_y))
        target_size = 100
        x1, y1 = max(0, cx - target_size // 2), max(0, cy - target_size // 2)
        x2, y2 = min(1000, cx + target_size // 2), min(1000, cy + target_size // 2)

        cv2.rectangle(search_cv, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.drawMarker(search_cv, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 25, 2)
        cv2.putText(search_cv, f"Pred: ({pred_x:.1f}, {pred_y:.1f})", (x1, max(30, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imwrite("visual_output.png", search_cv)

    return pred_x, pred_y

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python infer.py <ref> <search>")
        sys.exit(1)
    run_inference(sys.argv[1], sys.argv[2])