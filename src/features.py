"""
Feature extraction for manufacturing surface defect images.
Extracts 18 features per image: statistical, edge, contour, texture, and histogram-based.
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List
from skimage.feature import local_binary_pattern


class FeatureExtractor:
    """Extract 18 features from a grayscale defect image."""

    # Feature names in order (for consistent CSV/array output)
    FEATURE_NAMES = [
        # Statistical (4)
        'mean_intensity', 'std_intensity', 'skewness', 'kurtosis',
        # Edge (2)
        'edge_density', 'edge_mean',
        # Contour (4)
        'contour_count', 'mean_contour_area', 'std_contour_area', 'max_contour_area',
        # Texture — GLCM proxies (3)
        'texture_contrast', 'texture_roughness', 'gradient_entropy',
        # LBP — Local Binary Pattern (2)
        'lbp_uniformity', 'lbp_variance',
        # Histogram (3)
        'hist_entropy', 'hist_energy', 'hist_skew',
    ]

    def extract(self, img: np.ndarray) -> Dict[str, float]:
        """
        Extract all features from a single grayscale image.

        Args:
            img: 2D grayscale numpy array [0-255]

        Returns:
            Dict mapping feature name → float value
        """
        features: Dict[str, float] = {}

        # ── Statistical (4) ──
        features['mean_intensity'] = float(np.mean(img))
        features['std_intensity'] = float(np.std(img))
        # Skewness: asymmetry of pixel distribution
        mu = features['mean_intensity']
        sigma = features['std_intensity']
        if sigma > 0:
            features['skewness'] = float(np.mean(((img - mu) / sigma) ** 3))
        else:
            features['skewness'] = 0.0
        # Kurtosis: tailedness (peakedness) of pixel distribution
        if sigma > 0:
            features['kurtosis'] = float(np.mean(((img - mu) / sigma) ** 4)) - 3.0
        else:
            features['kurtosis'] = 0.0

        # ── Edge (2) ──
        blurred = cv2.GaussianBlur(img, (5, 5), 1.4)
        edges = cv2.Canny(blurred, 50, 150)
        edge_pixels = edges > 0
        features['edge_density'] = float(np.sum(edge_pixels)) / img.size
        features['edge_mean'] = float(np.mean(img[edge_pixels])) if np.any(edge_pixels) else 0.0

        # ── Contour (4) ──
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        features['contour_count'] = len(contours)
        if contours:
            areas = [cv2.contourArea(c) for c in contours]
            features['mean_contour_area'] = float(np.mean(areas))
            features['std_contour_area'] = float(np.std(areas))
            features['max_contour_area'] = float(np.max(areas))
        else:
            features['mean_contour_area'] = 0.0
            features['std_contour_area'] = 0.0
            features['max_contour_area'] = 0.0

        # ── Texture GLCM proxies (3) ──
        grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        features['texture_contrast'] = float(np.mean(gradient_magnitude))
        features['texture_roughness'] = float(np.std(gradient_magnitude))
        # Gradient direction entropy
        grad_dir = np.arctan2(grad_y, grad_x)
        dir_hist, _ = np.histogram(grad_dir, bins=36, range=(-np.pi, np.pi))
        dir_hist = dir_hist / dir_hist.sum()
        dir_hist = dir_hist[dir_hist > 0]
        features['gradient_entropy'] = float(-np.sum(dir_hist * np.log2(dir_hist)))

        # ── LBP — Local Binary Pattern (2) ──
        radius, n_points = 1, 8
        lbp = local_binary_pattern(img, n_points, radius, method='uniform')
        # Uniformity: % of uniform patterns (≤2 bit transitions)
        n_uniform = np.sum(lbp <= n_points + 1)
        features['lbp_uniformity'] = float(n_uniform) / lbp.size
        # Variance of LBP values
        features['lbp_variance'] = float(np.var(lbp))

        # ── Histogram (3) ──
        hist = cv2.calcHist([img], [0], None, [256], [0, 256])
        hist_norm = hist / hist.sum()
        # Entropy
        h = hist_norm[hist_norm > 0]
        features['hist_entropy'] = float(-np.sum(h * np.log2(h)))
        # Energy (uniformity): sum of squared probabilities
        features['hist_energy'] = float(np.sum(hist_norm ** 2))
        # Histogram skew: skewness of the histogram distribution
        bin_centers = np.arange(256)
        hist_mean = np.sum(bin_centers * hist_norm.flatten())
        hist_std = np.sqrt(np.sum((bin_centers - hist_mean)**2 * hist_norm.flatten()))
        if hist_std > 0:
            features['hist_skew'] = float(np.sum((bin_centers - hist_mean)**3 * hist_norm.flatten())) / (hist_std**3)
        else:
            features['hist_skew'] = 0.0

        return features

    def extract_batch(self, image_paths: List[Path]) -> np.ndarray:
        """
        Extract features for a batch of images.

        Returns:
            (n_images, n_features) numpy array
        """
        X = np.zeros((len(image_paths), len(self.FEATURE_NAMES)))
        for i, path in enumerate(image_paths):
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Cannot load: {path}")
            feats = self.extract(img)
            X[i] = [feats[name] for name in self.FEATURE_NAMES]
        return X
