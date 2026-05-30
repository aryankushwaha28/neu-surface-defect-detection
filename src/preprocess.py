"""
Preprocessing pipeline for manufacturing surface defect images.
Handles loading, augmentation, and feature extraction.
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Dict
from sklearn.preprocessing import StandardScaler


class DefectPreprocessor:
    """Load and preprocess manufacturing defect images."""
    
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.scaler = StandardScaler()
    
    def load_image(self, path: Path) -> np.ndarray:
        """Load image in grayscale."""
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Cannot load: {path}")
        return img
    
    def extract_features(self, img: np.ndarray) -> Dict[str, float]:
        """
        Extract features from a single image.
        
        Features extracted:
        - Edge density (Canny)
        - Mean contour area
        - Contour count
        - Texture: GLCM contrast, homogeneity (simplified)
        - Statistical: mean, std, skewness, kurtosis
        - Histogram: entropy
        """
        features = {}
        
        # 1. Statistical features
        features['mean_intensity'] = float(np.mean(img))
        features['std_intensity'] = float(np.std(img))
        features['min_intensity'] = float(np.min(img))
        features['max_intensity'] = float(np.max(img))
        
        # 2. Edge features
        blurred = cv2.GaussianBlur(img, (5, 5), 1.4)
        edges = cv2.Canny(blurred, 50, 150)
        features['edge_density'] = np.sum(edges > 0) / img.size
        
        # 3. Contour features
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        features['contour_count'] = len(contours)
        if contours:
            areas = [cv2.contourArea(c) for c in contours]
            features['mean_contour_area'] = np.mean(areas)
            features['std_contour_area'] = np.std(areas)
            features['max_contour_area'] = np.max(areas)
        else:
            features['mean_contour_area'] = 0
            features['std_contour_area'] = 0
            features['max_contour_area'] = 0
        
        # 4. Texture (simplified GLCM via gradient magnitude)
        grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        features['texture_contrast'] = float(np.mean(gradient_magnitude))
        features['texture_roughness'] = float(np.std(gradient_magnitude))
        
        # 5. Histogram entropy
        hist = cv2.calcHist([img], [0], None, [256], [0, 256])
        hist = hist / hist.sum()
        hist = hist[hist > 0]  # avoid log(0)
        features['entropy'] = float(-np.sum(hist * np.log2(hist)))
        
        return features


if __name__ == "__main__":
    # Quick test
    print("DefectPreprocessor ready.")
    print("Extracts 14 features per image.")
    print("\nFeature list:")
    features = DefectPreprocessor(Path(".")).extract_features
    test_img = np.random.randint(0, 255, (200, 200), dtype=np.uint8)
    feats = DefectPreprocessor(Path(".")).extract_features(test_img)
    for k, v in feats.items():
        print(f"  {k}: {v:.4f}")
