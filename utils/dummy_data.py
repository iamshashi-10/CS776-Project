import os
from PIL import Image
import numpy as np

def generate_scene(scene_dir, num_lights=8, size=256):
    os.makedirs(scene_dir, exist_ok=True)
    images_dir = os.path.join(scene_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    
    # 1. Generate a mock Depth Map (smooth gradients + some sharp blocks)
    depth = np.linspace(0, 255, size, dtype=np.float32)
    depth = np.tile(depth, (size, 1))
    # Add a block (cube) in the middle
    depth[size//3:2*size//3, size//3:2*size//3] = 50.0
    
    Image.fromarray(depth.astype(np.uint8)).save(os.path.join(scene_dir, "depth.png"))
    
    # Generate some random albedo texture
    albedo = np.random.randint(50, 200, (size, size, 3), dtype=np.uint8)
    
    # 2. Generate N lit images
    for i in range(num_lights):
        # Simulate different directional lighting simply by adding smooth gradients 
        # from different angles and multiplying with albedo.
        gradient_x = np.linspace(0, 1, size).reshape(1, size)
        gradient_y = np.linspace(0, 1, size).reshape(size, 1)
        
        if i % 4 == 0:
            light = gradient_x
        elif i % 4 == 1:
            light = 1.0 - gradient_x
        elif i % 4 == 2:
            light = gradient_y
        else:
            light = 1.0 - gradient_y
            
        light = np.stack([light, light, light], axis=2)
        
        # Add color temp variations
        color_temp = np.random.uniform(0.8, 1.2, size=3)
        light = light * color_temp
        
        lit_img = (albedo.astype(np.float32) * light).clip(0, 255).astype(np.uint8)
        
        Image.fromarray(lit_img).save(os.path.join(images_dir, f"lit_{i:03d}.png"))

def main():
    root_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "vidit_mock")
    print(f"Generating mock dataset at {root_dir}")
    
    num_scenes = 10
    num_lights_per_scene = 8
    
    for s in range(num_scenes):
        scene_dir = os.path.join(root_dir, f"scene_{s:03d}")
        generate_scene(scene_dir, num_lights_per_scene)
        
    print("Dummy dataset generation complete.")

if __name__ == "__main__":
    main()
