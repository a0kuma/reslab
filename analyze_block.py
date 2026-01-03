"""Analyze color purity of extracted blocks."""
import cv2
import numpy as np
from sklearn.cluster import KMeans
import os

def analyze_block(img_path):
    """Analyze a single block for color purity."""
    img = cv2.imread(img_path)
    if img is None:
        print(f"Cannot read: {img_path}")
        return
    
    h, w = img.shape[:2]
    print(f"\n=== {os.path.basename(img_path)} ===")
    print(f"Shape: {h}x{w}")
    
    # Count unique colors
    colors = img.reshape(-1, 3)
    unique_colors = len(np.unique(colors, axis=0))
    print(f"Unique colors: {unique_colors}")
    
    # Edge detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_pct = np.sum(edges > 0) / edges.size * 100
    print(f"Edge pixels: {edge_pct:.1f}%")
    
    # Color variance (should be low for pure color)
    color_std = np.std(colors, axis=0).mean()
    print(f"Color std dev: {color_std:.1f}")
    
    # K-means clustering to find dominant colors
    kmeans = KMeans(n_clusters=min(5, unique_colors), random_state=42, n_init=10)
    kmeans.fit(colors)
    labels, counts = np.unique(kmeans.labels_, return_counts=True)
    
    print("Dominant colors (BGR):")
    sorted_idx = np.argsort(-counts)
    for idx in sorted_idx[:3]:
        label = labels[idx]
        count = counts[idx]
        color = kmeans.cluster_centers_[label].astype(int)
        print(f"  {count/len(colors)*100:.1f}%: BGR={color}")
    
    return {
        'unique_colors': unique_colors,
        'edge_pct': edge_pct,
        'color_std': color_std
    }

if __name__ == "__main__":
    # Analyze all right blocks
    for i in range(1, 7):
        path = f"debug_v5_py/08_right_blocks/block_{i:02d}.png"
        if os.path.exists(path):
            analyze_block(path)
    
    print("\n\n=== LEFT BLOCKS ===")
    for i in range(1, 7):
        path = f"debug_v5_py/07_left_blocks/block_{i:02d}.png"
        if os.path.exists(path):
            analyze_block(path)
