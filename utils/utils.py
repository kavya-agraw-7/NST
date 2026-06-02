from torch.utils.data import Dataset
import os
from PIL import Image
from torchvision import transforms
import torch

class ImageFolderDataset(Dataset):
    def __init__(self, root, transform = None):
        super(ImageFolderDataset, self).__init__()
        self.root = root
        self.transform = transform
        self.files = list(os.listdir(root))
        self.files = [p for p in self.files if p.endswith(('.jpg', '.png', '.jpeg'))]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        image_path = os.path.join(self.root, self.files[idx])
        image = Image.open(image_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image


def get_transform(size, crop, final_size):
    transform_list = []
    # Force all images to exactly final_size x final_size
    transform_list.append(transforms.Resize((final_size, final_size)))
    transform_list.append(transforms.ToTensor())
    transform_list.append(transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                              std=[0.229, 0.224, 0.225]))
    return transforms.Compose(transform_list)

def adaptive_instance_normalization(content_feat, style_feat):
    """
    Adaptive Instance Normalization - Fixed version without expand()
    """
    # Calculate mean and std
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)
    
    # Normalize content and apply style statistics
    # PyTorch broadcasting handles the dimension expansion automatically
    normalized_content = (content_feat - content_mean) / (content_std + 1e-8)
    stylized = normalized_content * style_std + style_mean
    
    return stylized

def calc_mean_std(feat, eps=1e-5):
    """
    Calculate mean and standard deviation of feature maps
    """
    # [batch size, channels, h, w]
    size = feat.size()
    assert (len(size) == 4), f"Expected 4D tensor, got {len(size)}D"
    
    batch_size, channels = size[0], size[1]
    
    # Reshape to (batch_size, channels, height * width)
    feat_reshaped = feat.view(batch_size, channels, -1)
    
    # Calculate mean and variance
    feat_mean = feat_reshaped.mean(dim=2).view(batch_size, channels, 1, 1)
    feat_var = feat_reshaped.var(dim=2, unbiased=False) + eps
    feat_std = feat_var.sqrt().view(batch_size, channels, 1, 1)
    
    return feat_mean, feat_std