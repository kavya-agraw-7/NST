# save_vgg_weights.py
import torch
import torchvision.models as models
from pathlib import Path

# Create models folder
models_dir = Path("D:/Prime_classes/NST/models")
models_dir.mkdir(exist_ok=True)

save_path = models_dir / "vgg_normalised.pth"

print("Downloading VGG19 from PyTorch (official source)...")
vgg19 = models.vgg19(pretrained=True)
print("✓ Download complete!")

print(f"Saving to {save_path}...")
torch.save(vgg19.state_dict(), save_path)
print("✓ File saved successfully!")

# Verify
if save_path.exists():
    size_mb = save_path.stat().st_size / (1024*1024)
    print(f"\n✓ SUCCESS!")
    print(f"  Location: {save_path}")
    print(f"  Size: {size_mb:.2f} MB")