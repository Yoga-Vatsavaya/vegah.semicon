import os
import cv2
import argparse
import numpy as np
import pandas as pd

# -------------------------------------------------------------
# Applied Materials: Wafer Navigation Dataset Generator (DRAM)
# -------------------------------------------------------------

def apply_sem_edge_brightening(img):
    """Simulates SEM Secondary Electron edge brightness effect."""
    grad_x = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = cv2.magnitude(grad_x, grad_y)
    edge_bright = cv2.normalize(edge_mag, None, 0, 75, cv2.NORM_MINMAX)
    brightened = cv2.add(img.astype(np.float32), edge_bright)
    return np.clip(brightened, 0, 255).astype(np.uint8)

def apply_independent_noise(img, noise_level):
    """Applies independent Gaussian-Poisson detector noise."""
    noise = np.random.normal(0, noise_level, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

def create_dram_pattern(size=1000):
    """DRAM-Style: Word-lines, Bit-lines, and Contact Vias."""
    img = np.ones((size, size), dtype=np.uint8) * 160
    for y in range(50, size, 50):
        cv2.line(img, (0, y), (size, y), 50, thickness=4)
    for x in range(50, size, 50):
        cv2.line(img, (x, 0), (x, size), 50, thickness=4)
    for x in range(50, size, 50):
        for y in range(50, size, 50):
            cv2.circle(img, (x, y), 7, 30, -1)
    return apply_sem_edge_brightening(img)

def generate_dataset(style="DRAM", num_pairs=1000, out_dir="."):
    ref_dir = os.path.join(out_dir, "reference")
    search_dir = os.path.join(out_dir, "search")
    csv_path = os.path.join(out_dir, "ground_truth.csv")

    os.makedirs(ref_dir, exist_ok=True)
    os.makedirs(search_dir, exist_ok=True)

    search_size = 1000
    ref_patch_size = 100

    print(f"⚡ Generating {num_pairs} synthetic DRAM wafer image pairs into '{out_dir}'...")
    records = []

    for idx in range(num_pairs):
        ref_base = create_dram_pattern(1000)

        ref_img = apply_independent_noise(ref_base, noise_level=np.random.uniform(2.0, 5.0))
        ref_filename = f"ref_{idx:04d}.png"
        cv2.imwrite(os.path.join(ref_dir, ref_filename), ref_img)

        shrunk_ref = cv2.resize(ref_base, (ref_patch_size, ref_patch_size))
        search_img = np.zeros((search_size, search_size), dtype=np.uint8)
        for y in range(0, search_size, ref_patch_size):
            for x in range(0, search_size, ref_patch_size):
                search_img[y:y+ref_patch_size, x:x+ref_patch_size] = shrunk_ref

        drift_x = np.random.randint(-40, 41)
        drift_y = np.random.randint(-40, 41)
        M_drift = np.float32([[1, 0, drift_x], [0, 1, drift_y]])
        search_img = cv2.warpAffine(search_img, M_drift, (search_size, search_size), borderMode=cv2.BORDER_REFLECT)

        angle = np.random.uniform(-2.5, 2.5)
        scale = np.random.uniform(0.96, 1.04)
        M_affine = cv2.getRotationMatrix2D((500, 500), angle, scale)
        search_img = cv2.warpAffine(search_img, M_affine, (search_size, search_size), borderMode=cv2.BORDER_REFLECT)

        if np.random.rand() > 0.3:
            search_img = cv2.GaussianBlur(search_img, (3, 3), 0)
        if np.random.rand() > 0.4:
            ox, oy = np.random.randint(100, 900), np.random.randint(100, 900)
            cv2.rectangle(search_img, (ox, oy), (ox+30, oy+30), (10, 10, 10), -1)

        search_img = apply_independent_noise(search_img, noise_level=np.random.uniform(12.0, 25.0))

        target_center_x = 500.0 + float(drift_x)
        target_center_y = 500.0 + float(drift_y)

        search_filename = f"search_{idx:04d}.png"
        cv2.imwrite(os.path.join(search_dir, search_filename), search_img)

        records.append({
            "reference_file": ref_filename,
            "search_file": search_filename,
            "style": "DRAM",
            "drift_x": drift_x,
            "drift_y": drift_y,
            "target_center_x": target_center_x,
            "target_center_y": target_center_y
        })

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    print(f"\n🎉 DRAM Dataset Generation Complete! Created {len(records)} image pairs.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Applied Materials DRAM Wafer Dataset Generator")
    parser.add_argument("--style", type=str, default="DRAM", help="Architecture style (DRAM)")
    parser.add_argument("--num_pairs", type=int, default=1000, help="Number of image pairs to generate")
    parser.add_argument("--out_dir", type=str, default=".", help="Output directory path")
    args = parser.parse_args()

    generate_dataset(style=args.style, num_pairs=args.num_pairs, out_dir=args.out_dir)