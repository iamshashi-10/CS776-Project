import numpy as np
import cv2

def apply_tunnel_lighting(image: np.ndarray, depth_map: np.ndarray, target_depth: float, intensity: float, beam_width: float, beam_softness: float, ambient: float) -> np.ndarray:
    sigma = beam_width / (beam_softness * 0.5 + 1e-6)
    two_sigma_sq = 2.0 * sigma * sigma
    
    depth_distance = np.abs(depth_map - target_depth)
    beam_mask = np.exp(-(depth_distance ** 2) / two_sigma_sq)
    
    lighting = np.clip(beam_mask * intensity + ambient, 0.0, 3.0)
    
    lighting_expanded = np.expand_dims(lighting, axis=2)
    result = np.clip(image.astype(np.float32) * lighting_expanded, 0, 255).astype(np.uint8)
    return result

def apply_area_spotlight(image: np.ndarray, depth_map: np.ndarray, x_pos: float, y_pos: float, depth_pos: float, spread: float, depth_tol: float, edge_blur: float, intensity: float, background_intensity: float, falloff: float) -> np.ndarray:
    h, w = image.shape[:2]
    x_coords = np.linspace(0, 1, w, dtype=np.float32)
    y_coords = np.linspace(0, 1, h, dtype=np.float32)
    x_grid, y_grid = np.meshgrid(x_coords, y_coords)
    
    xy_dist = np.sqrt((x_grid - x_pos)**2 + (y_grid - y_pos)**2)
    depth_diff = np.abs(depth_map - depth_pos)
    
    sigma_xy = spread * 0.8
    sigma_depth = depth_tol * 0.5
    
    xy_mask = np.exp(-(xy_dist**2) / (2.0 * sigma_xy**2 * falloff + 1e-6))
    depth_mask = np.exp(-(depth_diff**2) / (2.0 * sigma_depth**2 + 1e-6))
    
    spotlight_mask = np.clip(xy_mask * depth_mask, 0.0, 1.0)
    
    blur_amount = max(1, int(edge_blur * 20))
    ksize = 2*blur_amount + 1
    blurred_mask = cv2.blur(spotlight_mask, (ksize, ksize))
    
    background_mask = 1.0 - blurred_mask
    lighting = blurred_mask * intensity + background_mask * background_intensity
    lighting = np.clip(lighting, 0.0, 5.0)
    
    lighting_expanded = np.expand_dims(lighting, axis=2)
    result = np.clip(image.astype(np.float32) * lighting_expanded, 0, 255).astype(np.uint8)
    return result

def calculate_surface_normals(depth_map: np.ndarray) -> np.ndarray:
    dzdx = cv2.Sobel(depth_map, cv2.CV_32F, 1, 0, ksize=3)
    dzdy = cv2.Sobel(depth_map, cv2.CV_32F, 0, 1, ksize=3)
    
    dzdx = dzdx * 10.0
    dzdy = dzdy * 10.0
    
    normals = np.zeros((depth_map.shape[0], depth_map.shape[1], 3), dtype=np.float32)
    normals[..., 0] = -dzdx
    normals[..., 1] = -dzdy
    normals[..., 2] = 1.0
    
    norm = np.clip(np.linalg.norm(normals, axis=2, keepdims=True), 1e-6, None)
    normals /= norm
    return normals

def apply_cone_spotlight(image: np.ndarray, depth_map: np.ndarray, target_x: float, target_y: float, target_z: float, light_x: float, light_y: float, light_z: float, cone_angle: float, intensity: float, background_intensity: float, falloff: float) -> np.ndarray:
    h, w = depth_map.shape
    normals = calculate_surface_normals(depth_map)
    
    norm_light_x = np.clip((light_x + 100) / 300.0, 0.0, 1.0)
    norm_light_y = np.clip((light_y + 100) / 300.0, 0.0, 1.0)
    norm_light_z = np.clip((light_z + 100) / 300.0, 0.0, 1.0)
    
    x_coords = np.linspace(0, 1, w, dtype=np.float32)
    y_coords = np.linspace(0, 1, h, dtype=np.float32)
    x_grid, y_grid = np.meshgrid(x_coords, y_coords)
    
    # 3D Pixel Positions in raw unnormalized coords
    raw_x = x_grid * w
    raw_y = y_grid * h
    raw_z = depth_map * 255.0
    raw_pixel_pos = np.stack((raw_x, raw_y, raw_z), axis=2)
    
    raw_light = np.array([norm_light_x * w, norm_light_y * h, norm_light_z * 255.0], dtype=np.float32)
    raw_target = np.array([target_x * w, target_y * h, target_z * 255.0], dtype=np.float32)
    
    spot_dir = raw_target - raw_light
    spot_dir = spot_dir / (np.linalg.norm(spot_dir) + 1e-6)
    
    light_dir = raw_pixel_pos - raw_light
    light_dir_norms = np.linalg.norm(light_dir, axis=2, keepdims=True) + 1e-6
    light_dir = light_dir / light_dir_norms
    
    dot_product = np.sum(light_dir * spot_dir, axis=2)
    
    half_angle_rad = (cone_angle * 0.5 * np.pi) / 180.0
    cos_half_angle = np.cos(half_angle_rad)
    
    edge0 = cos_half_angle
    edge1 = cos_half_angle + (1.0 - cos_half_angle) * 0.3
    t = np.clip((dot_product - edge0) / (edge1 - edge0 + 1e-6), 0.0, 1.0)
    cone_mask = t * t * (3.0 - 2.0 * t)
    
    normal_dot_light = np.sum(normals * light_dir, axis=2)
    diffuse = np.clip(normal_dot_light, 0.0, 1.0)
    
    max_dist_raw = np.sqrt(w**2 + h**2 + 255**2)
    norm_dist = np.clip(light_dir_norms.squeeze() / max_dist_raw, 0.0, 1.0)
    attenuation = np.clip(np.power(1.0 - norm_dist, falloff), 0.0, 1.0)
    
    lighting = np.clip(diffuse * cone_mask * intensity * attenuation + background_intensity, 0.0, 10.0)
    
    lighting_expanded = np.expand_dims(lighting, axis=2)
    result = np.clip(image.astype(np.float32) * lighting_expanded, 0, 255).astype(np.uint8)
    return result

def apply_zone_lighting(image: np.ndarray, depth_map: np.ndarray, zone_center: float, zone_bandwidth: float, 
                        center_brightness: float=0, center_contrast: float=0, center_tint: float=0, center_warmth: float=0,
                        far_brightness: float=0, far_contrast: float=0, far_tint: float=0, far_warmth: float=0,
                        near_brightness: float=0, near_contrast: float=0, near_tint: float=0, near_warmth: float=0) -> np.ndarray:
    transition_sharpness = 5.0
    
    center_start = max(0.0, zone_center - zone_bandwidth / 2.0)
    center_end = min(1.0, zone_center + zone_bandwidth / 2.0)
    
    if center_start > 0.0:
        far_distance = (depth_map - center_start) / (center_start + 0.001)
        far_mask = 1.0 / (1.0 + np.exp(transition_sharpness * (far_distance - 0.5)))
        far_mask = np.clip(far_mask, 0.0, 1.0)
    else:
        far_mask = np.zeros_like(depth_map)
        
    depth_distance = np.abs(depth_map - zone_center) / (zone_bandwidth / 2.0 + 0.001)
    center_mask = np.exp(-((depth_distance ** 2) * transition_sharpness / 2.0))
    center_mask = np.clip(center_mask, 0.0, 1.0)
    
    if center_end < 1.0:
        near_distance = (depth_map - center_end) / ((1.0 - center_end) + 0.001)
        near_mask = 1.0 / (1.0 + np.exp(-transition_sharpness * (near_distance - 0.5)))
        near_mask = np.clip(near_mask, 0.0, 1.0)
    else:
        near_mask = np.zeros_like(depth_map)
        
    total = far_mask + center_mask + near_mask + 1e-6
    far_mask /= total
    center_mask /= total
    near_mask /= total
    
    def apply_blur(mask, r):
        ksize = 2*r + 1
        return cv2.blur(mask, (ksize, ksize))
        
    blurred_far = apply_blur(apply_blur(far_mask, 5), 3)
    blurred_center = apply_blur(apply_blur(center_mask, 5), 3)
    blurred_near = apply_blur(apply_blur(near_mask, 5), 3)
    
    total_blurred = blurred_far + blurred_center + blurred_near + 1e-6
    far_mask = blurred_far / total_blurred
    center_mask = blurred_center / total_blurred
    near_mask = blurred_near / total_blurred
    
    sigmoid_sharpness = 2.0
    far_mask = np.clip(1.0 / (1.0 + np.exp(-sigmoid_sharpness * (far_mask - 0.5) * 2)), 0.0, 1.0)
    center_mask = np.clip(1.0 / (1.0 + np.exp(-sigmoid_sharpness * (center_mask - 0.5) * 2)), 0.0, 1.0)
    near_mask = np.clip(1.0 / (1.0 + np.exp(-sigmoid_sharpness * (near_mask - 0.5) * 2)), 0.0, 1.0)
    
    total = far_mask + center_mask + near_mask + 1e-6
    far_mask /= total
    center_mask /= total
    near_mask /= total
    
    def apply_adjustments(img_norm, brightness, contrast, tint, warmth):
        adjusted = img_norm.copy()
        if brightness != 0.0:
            gamma = np.clip(1.0 - (brightness / 2.0), 0.2, 5.0)
            adjusted = np.power(adjusted, gamma)
        if contrast != 0.0:
            c_factor = 1.0 + contrast
            adjusted = np.clip((adjusted - 0.5) * c_factor + 0.5, 0.0, 1.0)
        if tint != 0.0:
            tint_shift = tint * 0.3
            adjusted[:,:,0] = np.clip(adjusted[:,:,0] + tint_shift, 0.0, 1.0)
            adjusted[:,:,2] = np.clip(adjusted[:,:,2] + tint_shift, 0.0, 1.0)
            adjusted[:,:,1] = np.clip(adjusted[:,:,1] - tint_shift * 0.5, 0.0, 1.0)
        if warmth != 0.0:
            warm_shift = warmth * 0.3
            adjusted[:,:,0] = np.clip(adjusted[:,:,0] + warm_shift * 0.5, 0.0, 1.0)
            adjusted[:,:,1] = np.clip(adjusted[:,:,1] + warm_shift * 0.3, 0.0, 1.0)
            adjusted[:,:,2] = np.clip(adjusted[:,:,2] - warm_shift, 0.0, 1.0)
        return adjusted
        
    img_norm = image.astype(np.float32) / 255.0
    
    far_adj = apply_adjustments(img_norm, far_brightness, far_contrast, far_tint, far_warmth)
    center_adj = apply_adjustments(img_norm, center_brightness, center_contrast, center_tint, center_warmth)
    near_adj = apply_adjustments(img_norm, near_brightness, near_contrast, near_tint, near_warmth)
    
    mask_sum = far_mask + center_mask + near_mask
    remaining = np.clip(1.0 - mask_sum, 0.0, 1.0)
    
    far_mask_3d = np.expand_dims(far_mask, axis=2)
    center_mask_3d = np.expand_dims(center_mask, axis=2)
    near_mask_3d = np.expand_dims(near_mask, axis=2)
    remaining_3d = np.expand_dims(remaining, axis=2)
    
    result_norm = far_adj * far_mask_3d + center_adj * center_mask_3d + near_adj * near_mask_3d + img_norm * remaining_3d
    return (result_norm * 255.0).clip(0, 255).astype(np.uint8)
