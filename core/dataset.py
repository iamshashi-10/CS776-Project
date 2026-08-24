import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class MultiIlluminationDataset(Dataset):
    """
    Dataset loader for multi-illumination datasets (like VIDIT or our mock dataset).
    Returns pseudo-batches representing the SAME scene under different lighting conditions
    to support Low-Rank Albedo constraints.
    """
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (string): Directory with all the scenes (e.g. data/vidit_mock)
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.root_dir = root_dir
        self.transform = transform
        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor()
            ])
            
        self.scenes = []
        
        # Parse directory structure
        if os.path.exists(root_dir):
            scene_dirs = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
            for s in scene_dirs:
                scene_path = os.path.join(root_dir, s)
                depth_path = os.path.join(scene_path, 'depth.png')
                images_dir = os.path.join(scene_path, 'images')
                
                if os.path.exists(depth_path) and os.path.exists(images_dir):
                    image_files = sorted([f for f in os.listdir(images_dir) if f.endswith('.png') or f.endswith('.jpg')])
                    image_paths = [os.path.join(images_dir, img) for img in image_files]
                    self.scenes.append({
                        'depth': depth_path,
                        'images': image_paths
                    })
                    
    def __len__(self):
        return len(self.scenes)
        
    def __getitem__(self, idx):
        """
        Instead of returning a single image, this returns ALL lighting conditions for a given scene.
        Shape of RGB will be [Num_Lights, 3, H, W]
        Shape of Depth will be [1, 1, H, W] (shared across the batch)
        """
        scene = self.scenes[idx]
        
        # Load Depth
        depth_img = Image.open(scene['depth']).convert('L')
        depth_tensor = self.transform(depth_img) # [1, H, W]
        
        # Load all RGB variants
        rgb_tensors = []
        for img_path in scene['images']:
            rgb = Image.open(img_path).convert('RGB')
            rgb_tensor = self.transform(rgb) # [3, H, W]
            rgb_tensors.append(rgb_tensor)
            
        rgb_stack = torch.stack(rgb_tensors, dim=0) # [N, 3, H, W]
        
        return rgb_stack, depth_tensor
