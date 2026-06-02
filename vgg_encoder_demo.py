from pathlib import Path 
import matplotlib.pyplot as plt 
import torch
from PIL import Image
from torchvision import transforms
import torchvision.models as models
import urllib.request

# ============================================
# DOWNLOAD VGG WEIGHTS IF NOT PRESENT
# ============================================
def download_vgg_weights():
    models_dir = Path("D:/Prime_classes/NST/models")
    models_dir.mkdir(exist_ok=True)
    
    weights_path = models_dir / "vgg_normalised.pth"
    
    if weights_path.exists():
        print(f"✓ vgg_normalised.pth found!")
        print(f"  Location: {weights_path}")
        print(f"  Size: {weights_path.stat().st_size / (1024*1024):.2f} MB")
        return str(weights_path)
    
    print("\n" + "="*50)
    print("DOWNLOADING VGG NORMALISED WEIGHTS")
    print("="*50)
    print("File size: ~553 MB")
    print("This will take 5-10 minutes depending on your internet speed...")
    print()
    
    url = "https://cs.stanford.edu/people/jcjohns/fast-neural-style/models/vgg_normalised.pth"
    
    try:
        urllib.request.urlretrieve(url, weights_path, reporthook=lambda count, block, total: print(f"Downloaded: {count*block*100/total:.1f}%" if count > 0 else "", end="\r"))
        print(f"\n✓ Download complete!")
        print(f"  Saved to: {weights_path}")
        return str(weights_path)
    except Exception as e:
        print(f"\n✗ Download failed: {e}")
        print("\nPlease download manually from:")
        print("https://cs.stanford.edu/people/jcjohns/fast-neural-style/models/vgg_normalised.pth")
        print(f"Save it to: {weights_path}")
        return None

# ============================================
# VGG ENCODER CLASS
# ============================================
class VGGEncoder(torch.nn.Module):
    def __init__(self, weights_path=None, test=False):
        super(VGGEncoder, self).__init__()
        vgg = models.vgg19(pretrained=True)
        self.features = vgg.features
        self.eval()
        
        if weights_path and Path(weights_path).exists():
            print(f"Loading custom weights from {weights_path}")
            state_dict = torch.load(weights_path, map_location='cpu')
            self.features.load_state_dict(state_dict)
        
    def forward(self, x):
        features = []
        target_layers = [3, 8, 17, 26]
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in target_layers:
                features.append(x)
        return features

# ============================================
# DOWNLOAD WEIGHTS (RUNS FIRST)
# ============================================
print("Checking for VGG weights...")
vgg_weights_path = download_vgg_weights()

if vgg_weights_path is None:
    print("\n⚠ WARNING: Using pretrained VGG19 instead (may give different results)")
    vgg_weights_path = None

# ============================================
# SETUP PATHS
# ============================================
ROOT = Path.cwd()
EXAMPLES = ROOT / "examples"
VGG_WEIGHTS = Path(vgg_weights_path) if vgg_weights_path else None

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
image_size = 512

# Your images (adjust names as needed)
image_paths = {
    "Original Brad Pitt": EXAMPLES / "brad_pitt.jpg",
    "Stylized Brad Pitt A": EXAMPLES / "stylized_brad_pitt.jpg", 
    "Stylized Brad Pitt B": EXAMPLES / "stylized_brad_pitt (1).jpg"
}

# Verify images exist
print("\n" + "="*50)
print("CHECKING IMAGES")
print("="*50)
for name, path in image_paths.items():
    if path.exists():
        print(f"✓ {name} found")
    else:
        print(f"✗ {name} NOT found at {path}")

# Transform
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
])

# Initialize encoder
print("\n" + "="*50)
print("LOADING VGG ENCODER")
print("="*50)
encoder = VGGEncoder(vgg_weights_path if vgg_weights_path else None).to(device).eval()
print(f"✓ VGG Encoder loaded!")
print(f"  Using device: {device}")

def load_image(path):
    image = Image.open(path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    return image, tensor

def extract_features(tensor):
    with torch.no_grad():
        h1, h2, h3, h4 = encoder(tensor)
        return {
            "relu1_1": h1,
            "relu2_1": h2,
            "relu3_1": h3,
            "relu4_1": h4,
        }

def activation_map(feature_tensor):
    activation = feature_tensor[0].mean(dim=0).detach().cpu()
    activation = activation - activation.min()
    activation = activation / (activation.max() + 1e-8)
    return activation

# Extract features
print("\n" + "="*50)
print("EXTRACTING FEATURES")
print("="*50)
feature_bank = {}

for name, path in image_paths.items():
    if path.exists():
        print(f"Processing: {name}")
        _, tensor = load_image(path)
        feature_bank[name] = extract_features(tensor)

# Print feature shapes
print("\n" + "="*50)
print("FEATURE SHAPES")
print("="*50)
for name, features in feature_bank.items():
    print(f"\n{name}:")
    for layer, feature in features.items():
        print(f"  {layer}: {tuple(feature.shape)}")

# Visualization
print("\n" + "="*50)
print("GENERATING VISUALIZATION")
print("="*50)

layers_to_show = ["relu1_1", "relu2_1", "relu3_1", "relu4_1"]
row_labels = ["Input Image"] + layers_to_show
num_rows = len(row_labels)
num_cols = len(image_paths)

fig, axes = plt.subplots(num_rows, num_cols, figsize=(5 * num_cols, 3.6 * num_rows))

# Show input images
for col, (name, path) in enumerate(image_paths.items()):
    if path.exists():
        image = Image.open(path).convert("RGB")
        axes[0, col].imshow(image)
        axes[0, col].set_title(name, fontsize=13)
        axes[0, col].axis("off")

# Show feature maps
for row, layer in enumerate(layers_to_show, start=1):
    for col, (name, _) in enumerate(image_paths.items()):
        if name in feature_bank and layer in feature_bank[name]:
            axes[row, col].imshow(activation_map(feature_bank[name][layer]))
            axes[row, col].axis("off")

# Add labels
for row, label in enumerate(row_labels):
    axes[row, 0].set_ylabel(label, fontsize=12, rotation=90, labelpad=18)
    
plt.suptitle("VGG Content Features Across Original and Stylized Brad Pitt Images", fontsize=16, y=1.02)
plt.tight_layout()
plt.show()

print("\n✓ DONE!")