import os
import numpy as np
import cv2

# Constants for de-normalization, assuming ImageNet pre-training stats
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Colors in BGR format for OpenCV
COLOR_GT = (0, 255, 0)      # Green for Ground Truth
COLOR_PRED = (0, 0, 255)   # Red for Predictions

# Class-specific colors (BGR format)
CLASS_COLORS_GT = {
    'Car': (0, 255, 0),         # Green
    'Pedestrian': (255, 0, 0),  # Blue
    'Cyclist': (0, 255, 255),   # Yellow
}
CLASS_COLORS_PRED = {
    'Car': (0, 0, 255),         # Red
    'Pedestrian': (255, 0, 255),# Magenta
    'Cyclist': (0, 165, 255),   # Orange
}

# CORRECTED MAPPING: Set the class ID for 'Car' to 1 as specified.
ID_TO_CLASS = {
    0: 'Pedestrian',
    1: 'Car',
    2: 'Cyclist' 
}

def _compute_box_3d(dim, location, ry):
    """
    Calculates the 8 corners of a 3D box in camera coordinates.

    Args:
        dim (list or np.array): Dimensions of the box [h, w, l].
        location (list or np.array): Location of the box bottom center [x, y, z].
        ry (float): Rotation angle around the Y-axis.

    Returns:
        np.array: 8x3 array of the 3D box corner coordinates.
    """
    c, s = np.cos(ry), np.sin(ry)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    h, w, l = dim
    
    # 3D corners in object's local coordinate system
    x_corners = [l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2]
    y_corners = [0, 0, 0, 0, -h, -h, -h, -h]
    z_corners = [w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2]
    
    # Rotate and translate corners
    corners_3d = np.dot(R, np.vstack([x_corners, y_corners, z_corners]))
    corners_3d[0, :] += location[0]
    corners_3d[1, :] += location[1]
    corners_3d[2, :] += location[2]
    
    return np.transpose(corners_3d)

def _project_to_image(points_3d, P):
    """
    Projects 3D points onto the 2D image plane.

    Args:
        points_3d (np.array): Nx3 array of 3D points.
        P (np.array): 3x4 projection matrix.

    Returns:
        tuple: (Nx2 array of 2D points, Nx1 array of depths). Returns (None, None) if any point is behind the camera.
    """
    points_3d_homo = np.hstack((points_3d, np.ones((points_3d.shape[0], 1), dtype=np.float32)))
    points_2d_homo = np.dot(P, points_3d_homo.T).T
    
    depth = points_2d_homo[:, 2]
    
    # Check if any point is behind the camera
    if np.any(depth < 0.1):
        return None, None
        
    points_2d = points_2d_homo[:, :2] / depth[:, np.newaxis]
    return points_2d, depth

def _draw_box_3d(image, corners_2d, color, text=None):
    """
    Draws the 12 edges of a 3D bounding box on an image.

    Args:
        image (np.array): The image to draw on.
        corners_2d (np.array): 8x2 array of projected 2D corner points.
        color (tuple): BGR color tuple for the box lines.

    Returns:
        np.array: The image with the box drawn.
    """
    # Define the 12 edges of the 3D box
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # Bottom face
        [4, 5], [5, 6], [6, 7], [7, 4],  # Top face
        [0, 4], [1, 5], [2, 6], [3, 7]   # Vertical connecting edges
    ]

    for start_idx, end_idx in edges:
        p1 = tuple(corners_2d[start_idx].astype(np.int32))
        p2 = tuple(corners_2d[end_idx].astype(np.int32))
        cv2.line(image, p1, p2, color, thickness=1)

    # Draw text if provided
    # if text is not None:
    #     # Position text at the top-left corner of the box
    #     text_pos = tuple(corners_2d[4].astype(np.int32))  # Top-left corner
    #     cv2.putText(image, text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 
    #                0.5, color, 1, cv2.LINE_AA)
        
    return image

def _draw_bev_box(bev_img, corners_bev, color, thickness=1, text=None):
    """
    Draw a rectangle in BEV from 4 corner points.
    
    Args:
        bev_img: BEV image
        corners_bev: 4x2 array of BEV corner points (bottom face of 3D box)
        color: BGR color tuple
        thickness: Line thickness
    """
    # Draw the 4 edges of the bottom face
    edges = [[0, 1], [1, 2], [2, 3], [3, 0]]
    for start_idx, end_idx in edges:
        p1 = tuple(corners_bev[start_idx].astype(np.int32))
        p2 = tuple(corners_bev[end_idx].astype(np.int32))
        cv2.line(bev_img, p1, p2, color, thickness)

    # Draw text if provided
    # if text is not None:
    #     # Position text at the first corner (top-left of the box)
    #     text_pos = tuple(corners_bev[0].astype(np.int32))
    #     cv2.putText(bev_img, text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 
    #                0.4, color, 1, cv2.LINE_AA)
    return bev_img

def _project_to_bev(corners_3d, bev_range=(-40, 40, 0, 80), bev_size=(800, 800)):
    """
    Project 3D corners to BEV coordinates.
    
    Args:
        corners_3d: 8x3 array of 3D corners
        bev_range: (x_min, x_max, z_min, z_max) in meters
        bev_size: (height, width) of BEV image in pixels
    
    Returns:
        4x2 array of BEV coordinates for bottom face corners
    """
    x_min, x_max, z_min, z_max = bev_range
    bev_h, bev_w = bev_size
    
    # Take only the bottom 4 corners (indices 0-3)
    bottom_corners = corners_3d[:4]
    
    # Convert to BEV coordinates
    x_coords = bottom_corners[:, 0]  # X coordinates
    z_coords = bottom_corners[:, 2]  # Z coordinates (depth)
    
    # Convert to pixel coordinates
    u = ((x_coords - x_min) / (x_max - x_min) * bev_w).astype(np.int32)
    v = ((z_max - z_coords) / (z_max - z_min) * bev_h).astype(np.int32)  # Flip Z for image coordinates
    
    # Clip to image bounds
    u = np.clip(u, 0, bev_w - 1)
    v = np.clip(v, 0, bev_h - 1)
    
    return np.column_stack([u, v])

def visualize_3d_boxes_only(inputs, calibs, predictions, gt_labels, info, save_dir, prefix='', suffix=''):
    """
    Draws 3D bounding boxes for GT (green) and predictions (red) for cars.
    Now also saves BEV visualization.
    
    Args:
        inputs (torch.Tensor): Batch of images (B, C, H, W).
        calibs (list): List of calibration objects for the batch.
        predictions (dict): Dictionary of predictions keyed by image ID.
        gt_labels (list): List of lists of ground truth labels (already converted to lists).
        info (dict): Dictionary of metadata, including 'img_id'.
        save_dir (str): Directory to save the visualization images.
        prefix (str): Prefix for saved filenames (e.g., 'epoch_1_').
    """
    os.makedirs(save_dir, exist_ok=True)
    batch_size = inputs.shape[0]
    
    # BEV parameters
    bev_range = (-40, 40, 0, 80)  # (x_min, x_max, z_min, z_max) in meters
    bev_size = (800, 800)  # (height, width) in pixels

    for i in range(batch_size):
        # 1. Prepare image by de-normalizing and converting to BGR
        img = inputs[i].permute(1, 2, 0).numpy()
        img = ((img * STD) + MEAN) * 255.0
        img = np.clip(img, 0, 255).astype(np.uint8)
        img_vis = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        # 2. Create BEV image (white background)
        bev_img = np.ones((bev_size[0], bev_size[1], 3), dtype=np.uint8) * 255
        
        # 3. Get calibration matrix and image ID
        P = calibs[i].P2
        img_id = info['img_id'][i].item() if hasattr(info['img_id'][i], 'item') else info['img_id'][i]

        # 4. Draw Ground Truth boxes for Cars, Pedestrians, and Cyclists
        for obj_list in gt_labels[i]:
            class_id = int(obj_list[0])
            class_name = ID_TO_CLASS.get(class_id)
            if class_name in ['Car', 'Pedestrian', 'Cyclist']:
                dim = obj_list[6:9]
                loc = obj_list[9:12]
                ry = obj_list[12]
                shrink_ratio = 0.97
                dim = [d * shrink_ratio for d in dim]  # Slightly shrink GT dimensions
                corners_3d = _compute_box_3d(dim, loc, ry)

                # Get class-specific color
                color_gt = CLASS_COLORS_GT.get(class_name, COLOR_GT)

                # Draw on camera view
                corners_2d, _ = _project_to_image(corners_3d, P)
                if corners_2d is not None:
                    img_vis = _draw_box_3d(img_vis, corners_2d, color_gt, text=None)

                # Draw on BEV
                corners_bev = _project_to_bev(corners_3d, bev_range, bev_size)
                bev_img = _draw_bev_box(bev_img, corners_bev, color_gt, thickness=1, text=None)

        # 5. Draw Prediction boxes for Cars, Pedestrians, and Cyclists
        if isinstance(predictions, dict):
            pred_dets = predictions.get(img_id, [])
        elif isinstance(predictions, list):
            pred_dets = predictions[i] if i < len(predictions) else []

        for det in pred_dets:
            class_id = int(det[0])
            class_name = ID_TO_CLASS.get(class_id)
            if class_name in ['Car', 'Pedestrian', 'Cyclist']:
                dim = det[6:9]
                loc = det[9:12]
                ry = det[12]
                # Extract sigma (depth uncertainty) if available
                # Assuming det format: [cls_id, alpha, bbox(4), dim(3), loc(3), ry, score, sigma]

                sigma = det[-1]
                sigma_text = f"σ:{sigma:.3f}"

                corners_3d = _compute_box_3d(dim, loc, ry)

                # Get class-specific color
                color_pred = CLASS_COLORS_PRED.get(class_name, COLOR_PRED)

                # Draw on camera view
                corners_2d, _ = _project_to_image(corners_3d, P)
                if corners_2d is not None:
                    img_vis = _draw_box_3d(img_vis, corners_2d, color_pred, text=sigma_text)

                # Draw on BEV
                corners_bev = _project_to_bev(corners_3d, bev_range, bev_size)
                bev_img = _draw_bev_box(bev_img, corners_bev, color_pred, thickness=1, text=sigma_text)

        # 6. Add grid lines to BEV for better visualization
        x_min, x_max, z_min, z_max = bev_range
        bev_h, bev_w = bev_size
        
        # Draw grid every 10 meters
        for x in range(int(x_min), int(x_max) + 1, 10):
            u = int((x - x_min) / (x_max - x_min) * bev_w)
            cv2.line(bev_img, (u, 0), (u, bev_h - 1), (200, 200, 200), 1)
        
        for z in range(int(z_min), int(z_max) + 1, 10):
            v = int((z_max - z) / (z_max - z_min) * bev_h)
            cv2.line(bev_img, (0, v), (bev_w - 1, v), (200, 200, 200), 1)

        # 7. Save both visualizations
        # Per-sample patch_scenes (Car/Ped/Cyc source scene; 111111 = failed)
        # is threaded from the dataset via info — overrides the generic suffix
        # when present so vis filenames reveal which source patches were used.
        scene_suffix = suffix
        if 'patch_scenes' in info:
            ps = info['patch_scenes'][i]
            ps = ps.tolist() if hasattr(ps, 'tolist') else list(ps)
            scene_suffix = f"{int(ps[0]):06d}_{int(ps[1]):06d}_{int(ps[2]):06d}_"
        camera_save_path = os.path.join(save_dir, f"{prefix}{img_id:06d}_{scene_suffix}camera.png")
        bev_save_path = os.path.join(save_dir, f"{prefix}{img_id:06d}_{scene_suffix}bev.png")
        
        cv2.imwrite(camera_save_path, img_vis)
        # cv2.imwrite(bev_save_path, bev_img)

