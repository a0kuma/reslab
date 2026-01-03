"""
Color Block Detection for Resistor Images
Python port of ref.m with Radon transform for rotation correction

v6: Uses Radon transform to find optimal rotation angle for each column
"""

import os
import numpy as np
import cv2
from skimage import color, morphology, measure, transform
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def mkdir_if_needed(path):
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def sharpen_image(image, strength=1.5, sigma=3.0, luminance_only=True):
    """
    Sharpen image using unsharp masking.
    
    Args:
        image: BGR image
        strength: Sharpening strength (1.0 = moderate, 2.0 = strong)
        sigma: Gaussian blur sigma for unsharp mask
        luminance_only: If True, sharpen only luminance channel (preserves colors)
    
    Returns:
        Sharpened image
    """
    if luminance_only:
        # Convert to LAB and sharpen only L channel to preserve colors
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        L, A, B = cv2.split(lab)
        
        # Sharpen L channel
        L_float = L.astype(np.float32)
        blurred = cv2.GaussianBlur(L_float, (0, 0), sigma)
        L_sharp = cv2.addWeighted(L_float, 1 + strength, blurred, -strength, 0)
        L_sharp = np.clip(L_sharp, 0, 255).astype(np.uint8)
        
        # Merge and convert back
        lab_sharp = cv2.merge([L_sharp, A, B])
        sharpened = cv2.cvtColor(lab_sharp, cv2.COLOR_LAB2BGR)
    else:
        # Sharpen all channels
        blurred = cv2.GaussianBlur(image, (0, 0), sigma)
        sharpened = cv2.addWeighted(image, 1 + strength, blurred, -strength, 0)
    
    return sharpened


def keystone_correct(image, mask, out_root=None, tag="", margin_ratio=0.05):
    """
    Apply keystone (perspective) correction to straighten a tilted column.
    Uses the mask contour to find 4 corners and warp to a rectangle.
    
    Args:
        image: BGR image
        mask: Binary mask of the column
        out_root: Optional output directory for debug images
        tag: Tag for debug filenames
        margin_ratio: Extra margin around the corrected region (0.05 = 5%)
    
    Returns:
        Corrected image, corrected mask, transform info dict
    """
    # Find contours of the mask
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image, mask, {'applied': False, 'reason': 'no contours'}
    
    # Get the largest contour
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    
    # Skip if contour is too small
    if area < 1000:
        return image, mask, {'applied': False, 'reason': 'contour too small'}
    
    # Get convex hull for more robust corner detection
    hull = cv2.convexHull(largest)
    
    # Approximate to polygon and find 4 corners
    epsilon = 0.02 * cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, epsilon, True)
    
    # If we don't get exactly 4 points, use minAreaRect instead
    if len(approx) == 4:
        # Use approximated corners
        corners = approx.reshape(4, 2)
    else:
        # Fall back to minimum area rectangle
        rect = cv2.minAreaRect(largest)
        corners = cv2.boxPoints(rect)
    
    corners = np.array(corners, dtype=np.float32)
    
    # Sort corners: top-left, top-right, bottom-right, bottom-left
    # Calculate centroid
    centroid = np.mean(corners, axis=0)
    
    # Sort by angle from centroid
    angles = np.arctan2(corners[:, 1] - centroid[1], corners[:, 0] - centroid[0])
    sorted_indices = np.argsort(angles)
    corners = corners[sorted_indices]
    
    # Reorder to: top-left, top-right, bottom-right, bottom-left
    # Find top-left (minimum x+y)
    sums = corners[:, 0] + corners[:, 1]
    tl_idx = np.argmin(sums)
    corners = np.roll(corners, -tl_idx, axis=0)
    
    src_pts = corners.astype(np.float32)
    
    # Calculate target rectangle dimensions
    width_top = np.linalg.norm(src_pts[0] - src_pts[1])
    width_bottom = np.linalg.norm(src_pts[3] - src_pts[2])
    height_left = np.linalg.norm(src_pts[0] - src_pts[3])
    height_right = np.linalg.norm(src_pts[1] - src_pts[2])
    
    width = int(max(width_top, width_bottom))
    height = int(max(height_left, height_right))
    
    # Calculate keystone angle (perspective distortion)
    keystone_angle = abs(width_top - width_bottom) / max(width_top, width_bottom) * 90
    
    # Ensure portrait orientation (height > width)
    swapped = False
    if width > height:
        width, height = height, width
        swapped = True
        # Rotate source points by 90 degrees
        src_pts = np.array([src_pts[1], src_pts[2], src_pts[3], src_pts[0]], dtype=np.float32)
    
    # Add margin
    margin_w = int(width * margin_ratio)
    margin_h = int(height * margin_ratio)
    
    # Target rectangle corners (with margin)
    dst_pts = np.array([
        [margin_w, margin_h],
        [width - 1 + margin_w, margin_h],
        [width - 1 + margin_w, height - 1 + margin_h],
        [margin_w, height - 1 + margin_h]
    ], dtype=np.float32)
    
    out_width = width + 2 * margin_w
    out_height = height + 2 * margin_h
    
    # Compute perspective transform
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    
    # Apply to image and mask
    corrected_img = cv2.warpPerspective(image, M, (out_width, out_height))
    corrected_mask = cv2.warpPerspective(mask.astype(np.uint8), M, (out_width, out_height))
    
    info = {
        'applied': True,
        'keystone_angle': keystone_angle,
        'swapped_orientation': swapped,
        'output_size': (out_width, out_height),
        'transform_matrix': M
    }
    
    # Save debug if requested
    if out_root:
        debug_img = image.copy()
        box = np.intp(src_pts)
        cv2.drawContours(debug_img, [box], 0, (0, 255, 0), 2)
        for i, pt in enumerate(src_pts):
            cv2.circle(debug_img, tuple(pt.astype(int)), 5, (0, 0, 255), -1)
            cv2.putText(debug_img, str(i), tuple(pt.astype(int)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imwrite(os.path.join(out_root, f"08_{tag}_keystone_corners.png"), debug_img)
        cv2.imwrite(os.path.join(out_root, f"08_{tag}_keystone_corrected.png"), corrected_img)
    
    return corrected_img, corrected_mask, info


def foreground_mask(image, band=25, min_thresh=0.08):
    """
    Create foreground mask using Lab color distance from border background.
    
    Args:
        image: BGR image (OpenCV format)
        band: Width of border band for background estimation
        min_thresh: Minimum threshold value
    
    Returns:
        Binary mask of foreground
    """
    # Convert BGR to Lab
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    
    H, W = image.shape[:2]
    
    # Create border mask
    border = np.zeros((H, W), dtype=bool)
    border[:band, :] = True
    border[-band:, :] = True
    border[:, :band] = True
    border[:, -band:] = True
    
    # Compute background color (median of border)
    L_bg = np.median(L[border])
    A_bg = np.median(A[border])
    B_bg = np.median(B[border])
    
    # Compute Lab distance
    D = np.sqrt((L - L_bg)**2 + (A - A_bg)**2 + (B - B_bg)**2)
    D_norm = (D - D.min()) / (D.max() - D.min() + 1e-8)
    
    # Otsu threshold
    D_uint8 = (D_norm * 255).astype(np.uint8)
    t_otsu, _ = cv2.threshold(D_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(t_otsu / 255.0, min_thresh)
    
    # Create mask
    mask = D_norm > t
    
    # Morphological cleanup
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    
    mask = mask.astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    
    # Fill holes
    mask_filled = ndimage.binary_fill_holes(mask)
    
    return mask_filled.astype(np.uint8), {
        'L_bg': L_bg, 'A_bg': A_bg, 'B_bg': B_bg,
        't_otsu': t_otsu / 255.0, 't_used': t
    }


def split_left_right(mask):
    """
    Split mask into left and right regions using X-projection.
    
    Returns:
        split_x: X coordinate of split line
        mask_left: Left side mask
        mask_right: Right side mask
    """
    H, W = mask.shape
    
    # X projection (sum along columns)
    proj_x = np.sum(mask, axis=0).astype(np.float64)
    
    # Smooth projection
    kernel_size = 31
    kernel = np.ones(kernel_size) / kernel_size
    proj_x_smooth = np.convolve(proj_x, kernel, mode='same')
    
    # Find two peaks
    p1 = np.argmax(proj_x_smooth)
    min_sep = int(0.20 * W)
    
    proj_tmp = proj_x_smooth.copy()
    lo = max(0, p1 - min_sep)
    hi = min(W, p1 + min_sep)
    proj_tmp[lo:hi] = -np.inf
    
    p2 = np.argmax(proj_tmp)
    
    p_left = min(p1, p2)
    p_right = max(p1, p2)
    
    # Find minimum between peaks (valley)
    segment = proj_x_smooth[p_left:p_right+1]
    idx_min = np.argmin(segment)
    split_x = p_left + idx_min
    
    # Create left and right masks
    x_grid = np.arange(W)[np.newaxis, :]
    mask_left = mask & (x_grid <= split_x)
    mask_right = mask & (x_grid > split_x)
    
    return split_x, mask_left, mask_right, {
        'p_left': p_left, 'p_right': p_right, 
        'proj_x': proj_x, 'proj_x_smooth': proj_x_smooth
    }


def keep_largest_cc(mask):
    """Keep only the largest connected component."""
    labels = measure.label(mask)
    if labels.max() == 0:
        return np.zeros_like(mask)
    
    props = measure.regionprops(labels)
    largest = max(props, key=lambda x: x.area)
    
    out = (labels == largest.label).astype(np.uint8)
    
    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
    out = ndimage.binary_fill_holes(out).astype(np.uint8)
    
    return out


def find_rotation_angle_radon(mask):
    """
    Use Radon transform to find optimal rotation angle to make column vertical.
    
    The Radon transform projects the image onto lines at various angles.
    For a vertical column, the projection at 0° (vertical) will have the 
    narrowest spread (smallest standard deviation in the projection).
    
    Args:
        mask: Binary mask of the column
    
    Returns:
        Optimal rotation angle in degrees to make column vertical
    """
    # Search full range of angles (0 to 180 covers all orientations)
    angles = np.linspace(0, 180, 181)
    
    # Compute Radon transform
    sinogram = transform.radon(mask.astype(np.float64), theta=angles, circle=False)
    
    # For each angle, we want to find where the projection is most "compact"
    # A vertical column projected at 0° will have a narrow, tall peak
    # We measure compactness by: max value / sum (peak ratio)
    # Higher ratio = more concentrated = better alignment
    
    scores = []
    for i in range(len(angles)):
        proj = sinogram[:, i]
        if proj.max() > 0:
            # Peak ratio: how concentrated is the projection?
            peak_ratio = proj.max() / (proj.sum() + 1e-8)
            scores.append(peak_ratio)
        else:
            scores.append(0)
    
    scores = np.array(scores)
    best_idx = np.argmax(scores)
    best_angle = angles[best_idx]
    
    # Radon angle convention: 0° = projection along y-axis (vertical lines)
    # To make the column vertical, we rotate by (90 - best_angle)
    # This aligns the major axis with the y-axis
    rot_deg = 90 - best_angle
    
    # Normalize to -90 to 90 range
    if rot_deg > 90:
        rot_deg -= 180
    elif rot_deg < -90:
        rot_deg += 180
    
    return rot_deg


def find_rotation_angle_regionprops(mask):
    """
    Use regionprops to find the major axis orientation and compute rotation
    to make the resistor column vertical. Similar to MATLAB approach.
    
    Args:
        mask: Binary mask of the column
    
    Returns:
        Rotation angle in degrees to make major axis vertical
    """
    labels = measure.label(mask)
    if labels.max() == 0:
        return 0
    
    props = measure.regionprops(labels)
    largest = max(props, key=lambda x: x.area)
    
    # Orientation is in radians, counter-clockwise from horizontal
    # Range is -pi/2 to pi/2
    theta_rad = largest.orientation
    theta_deg = np.degrees(theta_rad)
    
    # To make major axis vertical, rotate by -(90 - theta)
    # But MATLAB's theta is measured differently, adjust:
    # scikit-image orientation: angle between major axis and horizontal
    # Positive = counter-clockwise from horizontal
    rot_deg = -(90.0 - theta_deg)
    
    return rot_deg


def count_dominant_colors(image, max_k=5):
    """
    Use K-means to count the number of dominant colors in an image.
    
    Args:
        image: BGR image
        max_k: Maximum number of clusters to try
    
    Returns:
        Optimal number of dominant colors (2-5)
    """
    # Reshape image to pixel list
    pixels = image.reshape(-1, 3).astype(np.float32)
    
    # Use K-means with different k values and find elbow
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    
    inertias = []
    for k in range(1, max_k + 1):
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
        # Calculate inertia (sum of squared distances to cluster centers)
        inertia = 0
        for i in range(k):
            cluster_pixels = pixels[labels.flatten() == i]
            if len(cluster_pixels) > 0:
                inertia += np.sum((cluster_pixels - centers[i])**2)
        inertias.append(inertia)
    
    # Find elbow point using simple heuristic:
    # The optimal k is where adding more clusters doesn't reduce inertia much
    inertias = np.array(inertias)
    if len(inertias) < 2:
        return 1
    
    # Normalize and find where decrease slows down
    inertia_decrease = np.diff(inertias)
    # If decrease is less than 20% of first decrease, we've found enough clusters
    threshold = abs(inertia_decrease[0]) * 0.2
    for k in range(1, len(inertia_decrease)):
        if abs(inertia_decrease[k]) < threshold:
            return k + 1  # k is 0-indexed, and we want num clusters
    
    return max_k


def evaluate_roi_blocks(roi, n_blocks=6, center_crop_ratio=0.5):
    """
    Evaluate block quality using edge detection.
    A properly separated block should have NO internal horizontal edges.
    Automatically rotates ROI 90° if bands run horizontally.
    
    Returns:
        Average edge density per block (ideal = ~6 based on right block 3)
    """
    if roi is None or roi.shape[0] < n_blocks or roi.shape[1] < 5:
        return 999  # Invalid ROI
    
    # First detect band direction using overall edge comparison
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
    
    # If horizontal edges dominate (sobel_y > sobel_x), bands run horizontally
    # In this case, rotate 90° so they run vertically for proper splitting
    edge_ratio = np.mean(sobel_y) / (np.mean(sobel_x) + 1e-8)
    
    if edge_ratio > 1.3:  # Bands run horizontally, rotate to make vertical
        roi = cv2.rotate(roi, cv2.ROTATE_90_CLOCKWISE)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Recalculate sobel_y for the rotated image
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edges = np.abs(sobel_y)
    else:
        edges = sobel_y
    
    h, w = roi.shape[:2]
    block_h = h // n_blocks
    
    # Calculate horizontal crop margins
    margin = int(w * (1 - center_crop_ratio) / 2)
    x1 = max(margin, 0)
    x2 = min(w - margin, w)
    
    total_edge_score = 0
    for i in range(n_blocks):
        y1 = i * block_h
        y2 = h if i == n_blocks - 1 else (i + 1) * block_h
        
        # Crop center horizontally
        block_edges = edges[y1:y2, x1:x2]
        
        if block_edges.size > 0:
            # Measure edge density: exclude top/bottom 10% of each block
            inner_h = block_edges.shape[0]
            trim = max(1, int(inner_h * 0.1))
            inner_edges = block_edges[trim:-trim, :] if inner_h > 2 * trim else block_edges
            
            edge_score = np.mean(inner_edges)
            total_edge_score += edge_score
    
    return total_edge_score / n_blocks


def rotate_crop_column(image, mask, out_root, tag):
    """
    Rotate column to upright using Radon transform, then crop bounding box.
    Tries both 0° and 90° additional rotations and picks the one that
    produces blocks with fewer dominant colors (less "jammed").
    
    Args:
        image: BGR image
        mask: Binary mask of the column
        out_root: Output directory for debug images
        tag: "left" or "right"
    
    Returns:
        roi: Cropped upright ROI
        info: Dictionary with rotation info
    """
    if np.sum(mask) == 0:
        return np.zeros((10, 10, 3), dtype=np.uint8), {'rot_deg': 0}
    
    # Get base rotation estimates
    radon_rot = find_rotation_angle_radon(mask)
    regionprops_rot = find_rotation_angle_regionprops(mask)
    
    # Try a fine grid of rotations around both estimates
    # and also a full sweep every 15 degrees
    angles_to_try = set()
    
    # Add rotations from both methods with small offsets
    for base in [radon_rot, regionprops_rot]:
        for offset in [-15, 0, 15, 90, 75, 105]:
            angles_to_try.add(base + offset)
    
    # Also try a full sweep every 15 degrees
    for angle in range(-90, 91, 15):
        angles_to_try.add(angle)
    
    rotations_to_try = [(angle, f"grid_{angle:.0f}") for angle in sorted(angles_to_try)]
    
    best_roi = None
    best_score = float('inf')
    best_rot = 0
    best_method = ""
    
    for rot_deg, method in rotations_to_try:
        
        # Rotate image and mask
        center = (image.shape[1] / 2, image.shape[0] / 2)
        H, W = image.shape[:2]
        diag = int(np.sqrt(H**2 + W**2))
        
        M = cv2.getRotationMatrix2D(center, rot_deg, 1.0)
        M[0, 2] += (diag - W) / 2
        M[1, 2] += (diag - H) / 2
        
        img_rot = cv2.warpAffine(image, M, (diag, diag), flags=cv2.INTER_LINEAR)
        mask_rot = cv2.warpAffine(mask.astype(np.uint8), M, (diag, diag), flags=cv2.INTER_NEAREST)
        
        # Find bounding box
        labels = measure.label(mask_rot)
        if labels.max() == 0:
            continue
        
        props = measure.regionprops(labels)
        largest = max(props, key=lambda x: x.area)
        min_row, min_col, max_row, max_col = largest.bbox
        
        pad = 6
        y1 = max(min_row - pad, 0)
        y2 = min(max_row + pad, img_rot.shape[0])
        x1 = max(min_col - pad, 0)
        x2 = min(max_col + pad, img_rot.shape[1])
        
        roi = img_rot[y1:y2, x1:x2]
        
        # Ensure portrait orientation
        if roi.shape[1] > roi.shape[0]:
            roi = cv2.rotate(roi, cv2.ROTATE_90_COUNTERCLOCKWISE)
        
        # Try both the portrait ROI and rotated 90° (bands might run across width)
        for roi_variant, variant_name in [(roi, "normal"), 
                                          (cv2.rotate(roi, cv2.ROTATE_90_CLOCKWISE), "rot90")]:
            # If rotated, ensure still portrait
            if roi_variant.shape[1] > roi_variant.shape[0]:
                roi_variant = cv2.rotate(roi_variant, cv2.ROTATE_90_COUNTERCLOCKWISE)
            
            # Evaluate using K-means
            score = evaluate_roi_blocks(roi_variant, n_blocks=6)
            
            if variant_name == "normal":
                print(f"  {tag} {method} {rot_deg:.1f}° -> score: {score:.2f}")
            
            if score < best_score:
                best_score = score
                best_roi = roi_variant
                best_rot = rot_deg
                best_img_rot = img_rot
                best_bbox = (x1, y1, x2, y2)
                best_variant = variant_name
                best_method = method
    
    if best_roi is None:
        return np.zeros((10, 10, 3), dtype=np.uint8), {'rot_deg': 0}
    
    # Save debug images for best rotation
    cv2.imwrite(os.path.join(out_root, f"09_{tag}_rotated.png"), best_img_rot)
    
    # Save crop overlay
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(cv2.cvtColor(best_img_rot, cv2.COLOR_BGR2RGB))
    x1, y1, x2, y2 = best_bbox
    rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, 
                          fill=False, edgecolor='yellow', linewidth=2)
    ax.add_patch(rect)
    ax.set_title(f'{tag} rotated+crop (rot={best_rot:.2f}°, colors/block={best_score:.1f})')
    plt.savefig(os.path.join(out_root, f"09_{tag}_rotated_crop_overlay.png"), 
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"  {tag} BEST: {best_rot:.1f}° with {best_score:.2f} colors/block")
    
    return best_roi, {'rot_deg': best_rot, 'colors_per_block': best_score}


def find_band_boundaries(image, n_bands=6, debug=False):
    """
    Find the boundaries between color bands using edge detection.
    
    Args:
        image: BGR image (should be oriented with bands running horizontally)
        n_bands: Expected number of bands
        debug: If True, return debug info
    
    Returns:
        List of y-coordinates for band boundaries (n_bands + 1 values)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    # Use Sobel to detect horizontal edges (transitions between bands)
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5))
    
    # Project horizontally to get 1D edge profile along y-axis
    edge_profile = np.mean(sobel_y, axis=1)
    
    # Smooth the profile
    from scipy.ndimage import gaussian_filter1d
    edge_profile_smooth = gaussian_filter1d(edge_profile, sigma=h/50)
    
    # Find peaks (band boundaries)
    from scipy.signal import find_peaks
    
    # Peaks should be at least h/(n_bands*2) apart
    min_distance = h // (n_bands * 2)
    peaks, properties = find_peaks(edge_profile_smooth, 
                                   distance=min_distance,
                                   prominence=np.max(edge_profile_smooth) * 0.1)
    
    # We need n_bands - 1 internal boundaries
    # Sort peaks by prominence and take the top ones
    if len(peaks) > n_bands - 1:
        prominences = properties['prominences']
        top_indices = np.argsort(prominences)[-(n_bands-1):]
        peaks = np.sort(peaks[top_indices])
    
    # Add start and end boundaries
    boundaries = [0] + list(peaks) + [h]
    
    # If we don't have enough boundaries, fall back to equal division
    if len(boundaries) < n_bands + 1:
        boundaries = [int(i * h / n_bands) for i in range(n_bands + 1)]
    
    return boundaries


def extract_pure_color(image, y1, y2, margin_ratio=0.15):
    """
    Extract the pure color from a band region by masking out background.
    
    Args:
        image: BGR image
        y1, y2: Vertical bounds of the band
        margin_ratio: How much to trim from top/bottom of band (0.15 = 15%)
    
    Returns:
        Cropped image containing mostly pure color
    """
    h, w = image.shape[:2]
    band_h = y2 - y1
    
    # Trim top/bottom margins to avoid band transition regions
    trim = int(band_h * margin_ratio)
    y1_trim = y1 + trim
    y2_trim = y2 - trim
    
    if y2_trim <= y1_trim:
        y1_trim = y1
        y2_trim = y2
    
    band = image[y1_trim:y2_trim, :, :].copy()
    
    # Convert to LAB and find the dominant non-background color
    lab = cv2.cvtColor(band, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    
    # Create mask: exclude very dark (background) and very bright (paper) pixels
    # L channel in OpenCV LAB is 0-255
    dark_thresh = 40   # Exclude very dark pixels (black background)
    bright_thresh = 230  # Exclude very bright pixels (paper)
    
    mask = (L > dark_thresh) & (L < bright_thresh)
    
    # Also exclude edges horizontally (paper edges)
    h_band, w_band = band.shape[:2]
    x_margin = int(w_band * 0.15)
    mask[:, :x_margin] = False
    mask[:, -x_margin:] = False
    
    # Find the bounding box of valid pixels
    if np.sum(mask) > 100:
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        
        if np.any(rows) and np.any(cols):
            y_min, y_max = np.where(rows)[0][[0, -1]]
            x_min, x_max = np.where(cols)[0][[0, -1]]
            
            # Crop to bounding box
            band = band[y_min:y_max+1, x_min:x_max+1, :]
            mask = mask[y_min:y_max+1, x_min:x_max+1]
            
            # Replace masked-out pixels (background) with the median color of valid pixels
            valid_pixels = band[mask]
            if len(valid_pixels) > 0:
                median_color = np.median(valid_pixels, axis=0).astype(np.uint8)
                band[~mask] = median_color
            
            return band
    
    return band


def split_and_save(image, n, out_dir, center_crop_ratio=0.5):
    """
    Split image into n blocks along the band direction, crop center, and save.
    Automatically detects if bands run horizontally or vertically.
    Uses edge detection to find actual band boundaries for cleaner splits.
    
    Args:
        image: Input image
        n: Number of blocks to split into
        out_dir: Output directory
        center_crop_ratio: Ratio of center to keep (0.5 = keep center 50%)
    """
    mkdir_if_needed(out_dir)
    
    # Detect band direction using edge analysis
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
    
    # If more horizontal edges (sobel_y), bands run horizontally -> rotate 90°
    # So we split perpendicular to bands
    edge_ratio = np.mean(sobel_y) / (np.mean(sobel_x) + 1e-8)
    
    if edge_ratio > 1.5:  # Bands run horizontally, rotate to make them vertical
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        print(f"    -> Rotated 90° (edge_ratio={edge_ratio:.2f}, bands were horizontal)")
    
    h, w = image.shape[:2]
    
    # Find band boundaries using edge detection
    try:
        boundaries = find_band_boundaries(image, n_bands=n)
        print(f"    -> Detected band boundaries: {boundaries}")
    except Exception as e:
        print(f"    -> Edge detection failed ({e}), using equal division")
        boundaries = [int(i * h / n) for i in range(n + 1)]
    
    # Calculate horizontal crop margins
    margin = int(w * (1 - center_crop_ratio) / 2)
    x1 = margin
    x2 = w - margin
    
    for i in range(n):
        y1 = boundaries[i]
        y2 = boundaries[i + 1] if i + 1 < len(boundaries) else h
        
        # Extract the band with center crop
        block = image[y1:y2, x1:x2, :]
        
        # Try to extract pure color by removing background
        pure_block = extract_pure_color(image[:, x1:x2, :], y1, y2)
        
        cv2.imwrite(os.path.join(out_dir, f"block_{i+1:02d}.png"), pure_block)


def save_blocks_montage(dir_path, out_png):
    """Create a montage of all blocks in directory."""
    import glob
    files = sorted(glob.glob(os.path.join(dir_path, "block_*.png")))
    if not files:
        return
    
    imgs = [cv2.imread(f) for f in files]
    
    # Resize all to same width
    max_w = max(img.shape[1] for img in imgs)
    max_h = max(img.shape[0] for img in imgs)
    
    # Create montage grid
    n = len(imgs)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    
    # Create canvas
    canvas = np.zeros((rows * max_h, cols * max_w, 3), dtype=np.uint8)
    
    for i, img in enumerate(imgs):
        r, c = divmod(i, cols)
        # Center image in cell
        y_off = (max_h - img.shape[0]) // 2
        x_off = (max_w - img.shape[1]) // 2
        canvas[r * max_h + y_off:r * max_h + y_off + img.shape[0],
               c * max_w + x_off:c * max_w + x_off + img.shape[1]] = img
    
    cv2.imwrite(out_png, canvas)


def detect_colorblocks(img_path, out_root="debug_v5_py"):
    """
    Main function to detect and extract color blocks from resistor image.
    
    Args:
        img_path: Path to input image
        out_root: Output directory for debug images
    """
    # Setup directories
    left_dir = os.path.join(out_root, "07_left_blocks")
    right_dir = os.path.join(out_root, "08_right_blocks")
    mkdir_if_needed(out_root)
    mkdir_if_needed(left_dir)
    mkdir_if_needed(right_dir)
    
    # Read image
    image = cv2.imread(img_path)
    if image is None:
        raise ValueError(f"Could not read image: {img_path}")
    
    H, W = image.shape[:2]
    cv2.imwrite(os.path.join(out_root, "00_original.png"), image)
    
    print(f"Processing: {img_path} ({W}x{H})")
    
    # 1) Foreground mask
    mask_fg, fg_info = foreground_mask(image)
    cv2.imwrite(os.path.join(out_root, "01_foreground_mask.png"), mask_fg * 255)
    
    # 2) Split left/right
    split_x, mask_left_raw, mask_right_raw, split_info = split_left_right(mask_fg)
    
    cv2.imwrite(os.path.join(out_root, "03_left_raw_mask.png"), mask_left_raw * 255)
    cv2.imwrite(os.path.join(out_root, "04_right_raw_mask.png"), mask_right_raw * 255)
    
    # Save X projection plot
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(split_info['proj_x'], label='raw', alpha=0.5)
    ax.plot(split_info['proj_x_smooth'], label='smoothed', linewidth=2)
    ax.axvline(split_x, color='r', linestyle='--', label=f'split x={split_x}')
    ax.set_xlabel('x')
    ax.set_ylabel('sum(mask)')
    ax.set_title('X projection (raw + smoothed)')
    ax.legend()
    ax.grid(True)
    plt.savefig(os.path.join(out_root, "02_x_projection.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Save split overlay
    overlay = image.copy()
    cv2.line(overlay, (split_x, 0), (split_x, H), (0, 255, 255), 2)
    cv2.imwrite(os.path.join(out_root, "05_split_line_overlay.png"), overlay)
    
    print(f"Split: pL={split_info['p_left']}, pR={split_info['p_right']}, splitX={split_x}")
    
    # 3) Largest CC per side
    mask_left = keep_largest_cc(mask_left_raw)
    mask_right = keep_largest_cc(mask_right_raw)
    
    cv2.imwrite(os.path.join(out_root, "06_left_largestCC.png"), mask_left * 255)
    cv2.imwrite(os.path.join(out_root, "07_right_largestCC.png"), mask_right * 255)
    
    area_left = np.sum(mask_left)
    area_right = np.sum(mask_right)
    print(f"Left pixels={area_left}, Right pixels={area_right}")
    
    # Save columns overlay
    overlay = image.copy()
    contours_left, _ = cv2.findContours(mask_left, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_right, _ = cv2.findContours(mask_right, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours_left, -1, (0, 255, 0), 2)
    cv2.drawContours(overlay, contours_right, -1, (0, 255, 255), 2)
    cv2.imwrite(os.path.join(out_root, "08_columns_overlay.png"), overlay)
    
    # 4a) Apply image sharpening (before rotation for better edge detection)
    print("Applying image sharpening...")
    image_sharp = sharpen_image(image, strength=1.5, sigma=3.0, luminance_only=True)
    cv2.imwrite(os.path.join(out_root, "08a_sharpened.png"), image_sharp)
    
    # 4b) Apply keystone/perspective correction to each column
    print("Applying keystone correction...")
    left_corrected, mask_left_corrected, left_keystone_info = keystone_correct(
        image_sharp, mask_left, out_root, "left"
    )
    right_corrected, mask_right_corrected, right_keystone_info = keystone_correct(
        image_sharp, mask_right, out_root, "right"
    )
    
    if left_keystone_info['applied']:
        print(f"  Left keystone correction: angle={left_keystone_info['keystone_angle']:.2f}°")
    else:
        print(f"  Left keystone skipped: {left_keystone_info.get('reason', 'unknown')}")
        left_corrected, mask_left_corrected = image_sharp, mask_left
    
    if right_keystone_info['applied']:
        print(f"  Right keystone correction: angle={right_keystone_info['keystone_angle']:.2f}°")
    else:
        print(f"  Right keystone skipped: {right_keystone_info.get('reason', 'unknown')}")
        right_corrected, mask_right_corrected = image_sharp, mask_right
    
    # 4c) Rotate and crop using Radon transform (on corrected images)
    left_roi, left_info = rotate_crop_column(left_corrected, mask_left_corrected, out_root, "left")
    right_roi, right_info = rotate_crop_column(right_corrected, mask_right_corrected, out_root, "right")
    
    cv2.imwrite(os.path.join(out_root, "10_left_upright_roi.png"), left_roi)
    cv2.imwrite(os.path.join(out_root, "11_right_upright_roi.png"), right_roi)
    
    print(f"Left rotation deg={left_info['rot_deg']:.3f}")
    print(f"Right rotation deg={right_info['rot_deg']:.3f}")
    
    # 5) Split into 6 blocks
    split_and_save(left_roi, 6, left_dir, center_crop_ratio=0.6)
    split_and_save(right_roi, 6, right_dir, center_crop_ratio=0.6)
    
    save_blocks_montage(left_dir, os.path.join(out_root, "12_left_blocks_montage.png"))
    save_blocks_montage(right_dir, os.path.join(out_root, "13_right_blocks_montage.png"))
    
    # 6) Write summary
    with open(os.path.join(out_root, "summary.txt"), 'w') as f:
        f.write(f"Image: {img_path}\n")
        f.write(f"Background Lab: [{fg_info['L_bg']:.2f}, {fg_info['A_bg']:.2f}, {fg_info['B_bg']:.2f}]\n")
        f.write(f"Otsu t={fg_info['t_otsu']:.4f}, used t={fg_info['t_used']:.4f}\n")
        f.write(f"pL={split_info['p_left']}, pR={split_info['p_right']}, splitX={split_x}\n")
        f.write(f"Left pixels={area_left}, Right pixels={area_right}\n")
        f.write(f"\n=== Pre-processing ===\n")
        f.write(f"Sharpening: strength=1.5, sigma=3.0, luminance_only=True\n")
        f.write(f"Left keystone: applied={left_keystone_info['applied']}")
        if left_keystone_info['applied']:
            f.write(f", angle={left_keystone_info['keystone_angle']:.2f}°")
        f.write(f"\n")
        f.write(f"Right keystone: applied={right_keystone_info['applied']}")
        if right_keystone_info['applied']:
            f.write(f", angle={right_keystone_info['keystone_angle']:.2f}°")
        f.write(f"\n")
        f.write(f"\n=== Rotation ===\n")
        f.write(f"Left rotation deg={left_info['rot_deg']:.3f}\n")
        f.write(f"Right rotation deg={right_info['rot_deg']:.3f}\n")
    
    print("v6 DONE: Radon transform rotation + crop complete.")
    return left_roi, right_roi


if __name__ == "__main__":
    import sys
    
    # Default image path
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        # Use first image in data directory
        data_dir = "data"
        import glob
        images = glob.glob(os.path.join(data_dir, "*.jpg"))
        if images:
            img_path = images[0]
        else:
            img_path = "image.png"
    
    detect_colorblocks(img_path)
