import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader, Subset

from src.data import PairedXrayDataset
from src.dncnn import DnCNN


def metrics(reference, prediction):
    return {
        "psnr_db": float(peak_signal_noise_ratio(reference, prediction, data_range=1.0)),
        "ssim": float(structural_similarity(reference, prediction, data_range=1.0)),
    }


def save_triplet(noisy, restored, clean, path):
    arrays = [noisy, restored, clean]
    images = [Image.fromarray(np.uint8(np.clip(x, 0, 1) * 255)) for x in arrays]
    canvas = Image.new("L", (images[0].width * 3, images[0].height))
    for i, image in enumerate(images):
        canvas.paste(image, (i * image.width, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description="Evaluate DnCNN on held-out patients.")
    parser.add_argument("--clean-dir", default="data/clean")
    parser.add_argument("--noisy-dir", default="data/lowdose_025")
    parser.add_argument("--checkpoint", default="checkpoints/best_dncnn.pth")
    parser.add_argument("--split-file", default="splits/dncnn_patient_split.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--report", default="outputs/dncnn_test_metrics.json")
    parser.add_argument("--preview-dir", default="outputs/dncnn_previews")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path, split_path = Path(args.checkpoint), Path(args.split_file)
    if not checkpoint_path.is_file() or not split_path.is_file():
        raise FileNotFoundError("Checkpoint or split manifest missing. Train DnCNN first.")

    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    test_names = manifest["splits"]["test"]["filenames"]
    size = int(manifest.get("image_size", 256))
    dataset = PairedXrayDataset(args.noisy_dir, args.clean_dir, size)
    lookup = {name: i for i, name in enumerate(dataset.filenames)}
    missing = sorted(set(test_names) - set(lookup))
    if missing:
        raise ValueError(f"Test files missing from dataset: {missing[:10]}")
    test_indices = [lookup[name] for name in test_names]
    loader = DataLoader(Subset(dataset, test_indices), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.num_workers)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = DnCNN(channels=checkpoint["channels"], depth=checkpoint["depth"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    noisy_scores, restored_scores = [], []
    preview_dir = Path(args.preview_dir)
    with torch.no_grad():
        offset = 0
        for noisy_batch, clean_batch in loader:
            noisy_batch = noisy_batch.to(device)
            restored_batch, _ = model(noisy_batch)
            for j in range(noisy_batch.size(0)):
                noisy = noisy_batch[j, 0].cpu().numpy()
                restored = restored_batch[j, 0].cpu().numpy()
                clean = clean_batch[j, 0].numpy()
                noisy_scores.append(metrics(clean, noisy))
                restored_scores.append(metrics(clean, restored))
                if offset < 12:
                    save_triplet(noisy, restored, clean,
                                 preview_dir / f"{Path(test_names[offset]).stem}_comparison.png")
                offset += 1

    def average(scores, key):
        return float(np.mean([item[key] for item in scores]))

    report = {
        "model": "DnCNN",
        "test_images": len(test_names),
        "test_patients": len(manifest["splits"]["test"]["patient_ids"]),
        "noisy_input_vs_clean": {
            "mean_psnr_db": average(noisy_scores, "psnr_db"),
            "mean_ssim": average(noisy_scores, "ssim"),
        },
        "denoised_output_vs_clean": {
            "mean_psnr_db": average(restored_scores, "psnr_db"),
            "mean_ssim": average(restored_scores, "ssim"),
        },
        "note": "Held-out patient metrics for synthetic corruption; not evidence of clinical validity.",
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Saved report:", report_path)
    print("Saved up to 12 previews:", preview_dir)


if __name__ == "__main__":
    main()
