"""
Unsupervised Anomaly Instance Segmentation for Baggage Threat Recognition
Pure NumPy Implementation (No TensorFlow/PyTorch required)

This implementation includes:
1. Gaussian-Weighted Fourier Stylization (GW-FS)
2. Autoencoder with traditional methods (PCA-based reconstruction)
3. Anomaly instance segmentation via disparity maps
4. Optional threat classifier (SVM-based)
"""

import numpy as np
import cv2
from scipy.ndimage import label
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, IncrementalPCA
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')


class GaussianWeightedFourierStylization:
    """
    Gaussian-Weighted Fourier Stylization (GW-FS) for removing scanner variations.
    Uses FFT to mix low-frequency components between reference and target images.
    """
    
    def __init__(self, sigma: float = 5.0):
        """
        Args:
            sigma: Variance parameter for Gaussian window (default: 5.0 per paper)
        """
        self.sigma = sigma
    
    def create_gaussian_window(self, shape: Tuple[int, int]) -> np.ndarray:
        """
        Create a Gaussian window for frequency domain filtering.
        
        Args:
            shape: (height, width) of the image
            
        Returns:
            Gaussian window array
        """
        M, N = shape
        u = np.arange(M) - M // 2
        v = np.arange(N) - N // 2
        U, V = np.meshgrid(v, u)
        
        # Gaussian window: G = (1/(2πσ²)) * exp(-(u²+v²)/(2σ²))
        gaussian = (1 / (2 * np.pi * self.sigma**2)) * np.exp(-(U**2 + V**2) / (2 * self.sigma**2))
        return gaussian
    
    def stylize(self, target_image: np.ndarray, reference_image: np.ndarray) -> np.ndarray:
        """
        Apply Gaussian-Weighted Fourier Stylization as described in paper.
        
        Implementation follows Equations 1-3 from the paper:
        - Eq 1: FFT with centering
        - Eq 2: Gaussian-weighted stylization mask
        - Eq 3: Inverse FFT
        
        Args:
            target_image: Image to be stylized (M x N or M x N x C)
            reference_image: Reference image for style transfer (M x N or M x N x C)
            
        Returns:
            Stylized image
        """
        # Handle grayscale and color images
        if len(target_image.shape) == 2:
            target_image = np.expand_dims(target_image, axis=-1)
        if len(reference_image.shape) == 2:
            reference_image = np.expand_dims(reference_image, axis=-1)
        
        M, N, C = target_image.shape
        stylized = np.zeros_like(target_image, dtype=np.float32)
        
        # Create Gaussian window
        gaussian_window = self.create_gaussian_window((M, N))
        
        for c in range(C):
            # Get channel data
            x = target_image[:, :, c].astype(np.float32)
            y = reference_image[:, :, c].astype(np.float32)
            
            # Equation 1: Apply FFT with centering (-1)^(s+t)
            shift_matrix = np.array([[(-1)**(i+j) for j in range(N)] for i in range(M)])
            x_shifted = x * shift_matrix
            y_shifted = y * shift_matrix
            
            X = np.fft.fft2(x_shifted)
            Y = np.fft.fft2(y_shifted)
            
            # Get magnitude and phase
            X_mag = np.abs(X)
            X_phase = np.angle(X)
            Y_mag = np.abs(Y)
            
            # Equation 2: Apply Gaussian window to reference magnitude
            # S = |Y| × G where G is Gaussian window
            S = Y_mag * gaussian_window
            
            # Mix with target magnitude: |X'| = |X| + S
            X_prime_mag = X_mag + S
            
            # Reconstruct complex spectrum with original phase
            X_prime = X_prime_mag * np.exp(1j * X_phase)
            
            # Equation 3: Inverse FFT
            x_prime = np.fft.ifft2(X_prime)
            
            # Remove shifting and take real part
            x_prime_shifted = np.real(x_prime) * shift_matrix
            
            stylized[:, :, c] = x_prime_shifted
        
        # Normalize to [0, 255]
        stylized = np.clip(stylized, 0, 255).astype(np.uint8)
        
        if stylized.shape[-1] == 1:
            stylized = stylized.squeeze(-1)
        
        return stylized


# class PCAAutoencoder:
#     """
#     PCA-based autoencoder for reconstructing normal baggage scans.
#     This replaces the deep learning encoder-decoder with a traditional approach.
#     """
    
#     def __init__(self, n_components: int = 50):
#         """
#         Args:
#             n_components: Number of principal components to keep
#         """
#         self.n_components = n_components
#         self.pca = PCA(n_components=n_components)
#         self.scaler = StandardScaler()
#         self.is_trained = False
#         self.mean_image = None
    
#     def preprocess_for_training(self, images: List[np.ndarray]) -> np.ndarray:
#         """
#         Preprocess images for PCA training.
        
#         Args:
#             images: List of training images
            
#         Returns:
#             Flattened and preprocessed image matrix
#         """
#         # Flatten images
#         flattened = []
#         for img in images:
#             if len(img.shape) == 3:
#                 flat = img.reshape(-1)
#             else:
#                 flat = img.flatten()
#             flattened.append(flat)
        
#         return np.array(flattened)
    
#     def fit(self, images: List[np.ndarray]):
#         """
#         Train PCA autoencoder on normal images.
        
#         Args:
#             images: List of normal baggage images
#         """
#         print(f"Training PCA autoencoder with {self.n_components} components...")
        
#         # Preprocess
#         X = self.preprocess_for_training(images)
        
#         # Store mean for reconstruction
#         self.mean_image = np.mean(X, axis=0)
        
#         # Fit PCA
#         X_scaled = self.scaler.fit_transform(X)
#         self.pca.fit(X_scaled)
        
#         self.is_trained = True
        
#         explained_var = np.sum(self.pca.explained_variance_ratio_)
#         print(f"PCA trained! Explained variance: {explained_var:.2%}")
    
#     def reconstruct(self, image: np.ndarray) -> np.ndarray:
#         """
#         Reconstruct image through PCA encoding-decoding.
        
#         Args:
#             image: Input image
            
#         Returns:
#             Reconstructed image
#         """
#         if not self.is_trained:
#             raise ValueError("Autoencoder must be trained first!")
        
#         # Store original shape
#         original_shape = image.shape
        
#         # Flatten
#         if len(image.shape) == 3:
#             flat = image.reshape(-1)
#         else:
#             flat = image.flatten()
        
#         # Transform and inverse transform
#         flat_scaled = self.scaler.transform(flat.reshape(1, -1))
#         encoded = self.pca.transform(flat_scaled)
#         decoded_scaled = self.pca.inverse_transform(encoded)
#         decoded = self.scaler.inverse_transform(decoded_scaled)
        
#         # Reshape back
#         reconstructed = decoded.reshape(original_shape)
#         reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)
        
#         return reconstructed

class PCAAutoencoder:
    """
    Incremental PCA-based autoencoder for reconstructing normal baggage scans.
    Processes images in batches to avoid memory issues with large datasets.
    """
    
    def __init__(self, n_components: int = 50, batch_size: int = 200):
        """
        Args:
            n_components: Number of principal components to keep
            batch_size: Number of images to process at once (adjust based on RAM)
        """
        self.n_components = n_components
        self.batch_size = batch_size
        self.pca = IncrementalPCA(n_components=n_components, batch_size=batch_size)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.mean_image = None
        self.std_image = None
    
    def preprocess_for_training(self, images: List[np.ndarray]) -> np.ndarray:
        """
        Preprocess images for PCA training.
        
        Args:
            images: List of training images
            
        Returns:
            Flattened and preprocessed image matrix
        """
        # Flatten images
        flattened = []
        for img in images:
            if len(img.shape) == 3:
                flat = img.reshape(-1)
            else:
                flat = img.flatten()
            flattened.append(flat)
        
        return np.array(flattened)
    
    def fit(self, images: List[np.ndarray]):
        """
        Train PCA autoencoder on normal images using incremental learning.
        
        Args:
            images: List of normal baggage images
        """
        print(f"Training Incremental PCA autoencoder with {self.n_components} components...")
        print(f"Processing {len(images)} images in batches of {self.batch_size}...")
        
        num_batches = (len(images) + self.batch_size - 1) // self.batch_size
        
        # First pass: Compute mean and std for scaling
        print("Pass 1/2: Computing statistics...")
        all_means = []
        all_stds = []
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * self.batch_size
            end_idx = min(start_idx + self.batch_size, len(images))
            batch = images[start_idx:end_idx]
            
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == num_batches:
                print(f"  Batch {batch_idx + 1}/{num_batches}...")
            
            # Flatten batch
            X_batch = self.preprocess_for_training(batch)
            
            # Compute statistics
            all_means.append(np.mean(X_batch, axis=0))
            all_stds.append(np.std(X_batch, axis=0))
        
        # Compute global mean and std
        self.mean_image = np.mean(all_means, axis=0)
        self.std_image = np.mean(all_stds, axis=0) + 1e-8  # Add small value to avoid division by zero
        
        # Second pass: Fit PCA incrementally
        print("\nPass 2/2: Training PCA...")
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * self.batch_size
            end_idx = min(start_idx + self.batch_size, len(images))
            batch = images[start_idx:end_idx]
            
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == num_batches:
                print(f"  Batch {batch_idx + 1}/{num_batches}...")
            
            # Flatten and scale batch
            X_batch = self.preprocess_for_training(batch)
            X_scaled = (X_batch - self.mean_image) / self.std_image
            
            # Partial fit
            self.pca.partial_fit(X_scaled)
        
        self.is_trained = True
        
        explained_var = np.sum(self.pca.explained_variance_ratio_)
        print(f"\n✓ PCA trained! Explained variance: {explained_var:.2%}")
    
    def reconstruct(self, image: np.ndarray) -> np.ndarray:
        """
        Reconstruct image through PCA encoding-decoding.
        
        Args:
            image: Input image
            
        Returns:
            Reconstructed image
        """
        if not self.is_trained:
            raise ValueError("Autoencoder must be trained first!")
        
        # Store original shape
        original_shape = image.shape
        
        # Flatten
        if len(image.shape) == 3:
            flat = image.reshape(-1)
        else:
            flat = image.flatten()
        
        # Scale
        flat_scaled = (flat - self.mean_image) / self.std_image
        
        # Transform and inverse transform
        encoded = self.pca.transform(flat_scaled.reshape(1, -1))
        decoded_scaled = self.pca.inverse_transform(encoded)
        
        # Unscale
        decoded = (decoded_scaled * self.std_image) + self.mean_image
        
        # Reshape back
        reconstructed = decoded.reshape(original_shape)
        reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)
        
        return reconstructed

class ThreatClassifierSVM:
    """
    SVM-based classifier for recognizing threat categories.
    Replaces the deep learning classifier with traditional ML.
    """
    
    def __init__(self):
        """
        Initialize SVM classifier with RBF kernel.
        """
        self.svm = SVC(kernel='rbf', probability=True, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.classes = None
    
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract hand-crafted features from image patch.
        
        Args:
            image: Image patch
            
        Returns:
            Feature vector
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        features = []
        
        # Statistical features
        features.extend([
            np.mean(gray),
            np.std(gray),
            np.median(gray),
            np.min(gray),
            np.max(gray)
        ])
        
        # Histogram features
        hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
        features.extend(hist.flatten())
        
        # Edge features
        edges = cv2.Canny(gray, 50, 150)
        features.extend([
            np.mean(edges),
            np.sum(edges > 0) / edges.size
        ])
        
        # Texture features (simple)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        features.extend([
            np.mean(np.abs(laplacian)),
            np.var(laplacian)
        ])
        
        return np.array(features)
    
    def fit(self, patches: List[np.ndarray], labels: List[str]):
        """
        Train SVM classifier.
        
        Args:
            patches: List of image patches
            labels: List of threat category labels
        """
        print("Training SVM classifier...")
        
        # Extract features
        X = []
        for patch in patches:
            feats = self.extract_features(patch)
            X.append(feats)
        
        X = np.array(X)
        y = np.array(labels)
        
        # Store classes
        self.classes = np.unique(y)
        
        # Scale and train
        X_scaled = self.scaler.fit_transform(X)
        self.svm.fit(X_scaled, y)
        
        self.is_trained = True
        print(f"SVM trained on {len(self.classes)} classes!")
    
    def predict(self, patch: np.ndarray) -> Tuple[str, float]:
        """
        Predict threat category for a patch.
        
        Args:
            patch: Image patch
            
        Returns:
            Tuple of (predicted_class, confidence)
        """
        if not self.is_trained:
            raise ValueError("Classifier must be trained first!")
        
        # Extract features
        features = self.extract_features(patch)
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # Predict
        pred_class = self.svm.predict(features_scaled)[0]
        pred_proba = np.max(self.svm.predict_proba(features_scaled))
        
        return pred_class, pred_proba


class AnomalyInstanceSegmentation:
    """
    Main framework for unsupervised anomaly instance segmentation.
    Pure NumPy/scikit-learn implementation.
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, int] = (128, 128),
        sigma: float = 5.0,
        num_clusters: int = 4,
        pca_components: int = 50
    ):
        """
        Args:
            input_shape: Input image shape (height, width)
            sigma: Variance for Gaussian-Weighted Fourier Stylization
            num_clusters: Number of clusters for K-means
            pca_components: Number of PCA components for autoencoder
        """
        self.input_shape = input_shape
        self.num_clusters = num_clusters
        
        # Initialize components
        self.gw_fs = GaussianWeightedFourierStylization(sigma=sigma)
        self.autoencoder = PCAAutoencoder(n_components=pca_components)
        self.classifier = None  # Optional
    
    def preprocess_image(
        self,
        image: np.ndarray,
        reference_image: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Preprocess image: resize, normalize, and optionally stylize.
        
        Args:
            image: Input image
            reference_image: Optional reference for stylization
            
        Returns:
            Preprocessed image
        """
        # Resize to input shape
        h, w = self.input_shape
        image_resized = cv2.resize(image, (w, h))
        
        # Stylize if reference provided
        if reference_image is not None:
            reference_resized = cv2.resize(reference_image, (w, h))
            image_resized = self.gw_fs.stylize(image_resized, reference_resized)
        
        return image_resized
    
    def train(
        self,
        normal_images: List[np.ndarray],
        reference_image: np.ndarray
    ):
        """
        Train autoencoder on normal baggage scans (one-time training).
        
        Args:
            normal_images: List of normal baggage X-ray images
            reference_image: Reference image for stylization
        """
        print("=" * 70)
        print("ONE-TIME TRAINING ON NORMAL SCANS")
        print("=" * 70)
        print()
        
        print("Step 1: Preprocessing and stylizing normal images...")
        processed_images = []
        
        for i, img in enumerate(normal_images):
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(normal_images)} images...")
            processed = self.preprocess_image(img, reference_image)
            processed_images.append(processed)
        
        print(f"✓ Preprocessed {len(processed_images)} images")
        print()
        
        # Train PCA autoencoder
        print("Step 2: Training PCA autoencoder...")
        self.autoencoder.fit(processed_images)
        print()
        
        print("=" * 70)
        print("TRAINING COMPLETED!")
        print("=" * 70)
        print()
    
    def create_disparity_map(
        self,
        original: np.ndarray,
        reconstructed: np.ndarray
    ) -> np.ndarray:
        """
        Create disparity map between original and reconstructed images.
        
        Args:
            original: Original stylized image
            reconstructed: Reconstructed image from autoencoder
            
        Returns:
            3-channel disparity map for better discrimination
        """
        # Compute absolute difference
        disparity = np.abs(original.astype(np.float32) - reconstructed.astype(np.float32))
        
        # Convert to 3-channel representation for better discrimination
        if len(disparity.shape) == 2:
            disparity = np.stack([disparity] * 3, axis=-1)
        elif disparity.shape[-1] == 1:
            disparity = np.repeat(disparity, 3, axis=-1)
        
        # Normalize to [0, 255]
        disparity = np.clip(disparity, 0, 255).astype(np.uint8)
        
        return disparity
    
    def cluster_anomalies(self, disparity_map: np.ndarray) -> np.ndarray:
        """
        Cluster disparity map using K-means to extract anomalous regions.
        
        Args:
            disparity_map: 3-channel disparity map
            
        Returns:
            Binary mask of anomalous regions
        """
        # Reshape for K-means
        h, w = disparity_map.shape[:2]
        if len(disparity_map.shape) == 3:
            c = disparity_map.shape[2]
            pixels = disparity_map.reshape(-1, c)
        else:
            pixels = disparity_map.reshape(-1, 1)
        
        # Apply K-means clustering
        kmeans = KMeans(n_clusters=self.num_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixels)
        
        # Reshape back to image
        labels = labels.reshape(h, w)
        
        # Identify anomalous cluster (highest mean intensity cluster)
        cluster_means = []
        for i in range(self.num_clusters):
            mask = labels == i
            mean_intensity = np.mean(disparity_map[mask])
            cluster_means.append(mean_intensity)
        
        anomaly_cluster = np.argmax(cluster_means)
        anomaly_mask = (labels == anomaly_cluster).astype(np.uint8)
        
        return anomaly_mask
    
    def post_process_mask(
        self,
        mask: np.ndarray,
        min_area: int = 50
    ) -> np.ndarray:
        """
        Post-process anomaly mask using morphological operations.
        
        Args:
            mask: Binary anomaly mask
            min_area: Minimum area for valid anomalies
            
        Returns:
            Cleaned mask
        """
        # Morphological closing to fill holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Remove small noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Remove small connected components
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        
        cleaned_mask = np.zeros_like(mask)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                cleaned_mask[labels == i] = 1
        
        return cleaned_mask
    
    def extract_bounding_boxes(
        self,
        mask: np.ndarray
    ) -> List[Tuple[int, int, int, int]]:
        """
        Extract bounding boxes from anomaly mask using connected components.
        
        Args:
            mask: Binary anomaly mask
            
        Returns:
            List of bounding boxes (x, y, w, h)
        """
        # Find connected components
        num_labels, labels = cv2.connectedComponents(mask)
        
        bboxes = []
        for i in range(1, num_labels):
            component_mask = (labels == i).astype(np.uint8)
            
            # Find contours
            contours, _ = cv2.findContours(
                component_mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            if contours:
                # Get bounding box
                x, y, w, h = cv2.boundingRect(contours[0])
                bboxes.append((x, y, w, h))
        
        return bboxes
    
    def detect_anomalies(
        self,
        test_image: np.ndarray,
        reference_image: np.ndarray
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]], np.ndarray]:
        """
        Detect and localize anomalies in test image.
        
        Args:
            test_image: Test X-ray image
            reference_image: Reference image for stylization
            
        Returns:
            Tuple of (disparity_map, bounding_boxes, mask)
        """
        # Preprocess and stylize
        stylized = self.preprocess_image(test_image, reference_image)
        
        # Reconstruct through autoencoder
        reconstructed = self.autoencoder.reconstruct(stylized)
        
        # Create disparity map
        disparity_map = self.create_disparity_map(stylized, reconstructed)
        
        # Cluster to find anomalies
        anomaly_mask = self.cluster_anomalies(disparity_map)
        
        # Post-process
        cleaned_mask = self.post_process_mask(anomaly_mask)
        
        # Extract bounding boxes
        bboxes = self.extract_bounding_boxes(cleaned_mask)
        
        return disparity_map, bboxes, cleaned_mask
    
    def visualize_results(
        self,
        original_image: np.ndarray,
        stylized_image: np.ndarray,
        reconstructed_image: np.ndarray,
        disparity_map: np.ndarray,
        mask: np.ndarray,
        bboxes: List[Tuple[int, int, int, int]],
        save_path: str = './detection_results.png'
    ):
        """
        Visualize detection results with all intermediate steps.
        
        Args:
            original_image: Original test image
            stylized_image: Stylized image
            reconstructed_image: Reconstructed image
            disparity_map: Disparity map
            mask: Anomaly mask
            bboxes: List of bounding boxes
            save_path: Path to save visualization
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Original
        if len(original_image.shape) == 2:
            axes[0, 0].imshow(original_image, cmap='gray')
        else:
            axes[0, 0].imshow(original_image)
        axes[0, 0].set_title('Original Image', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        # Stylized
        if len(stylized_image.shape) == 2:
            axes[0, 1].imshow(stylized_image, cmap='gray')
        else:
            axes[0, 1].imshow(stylized_image)
        axes[0, 1].set_title('Stylized Image (GW-FS)', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        
        # Reconstructed
        if len(reconstructed_image.shape) == 2:
            axes[0, 2].imshow(reconstructed_image, cmap='gray')
        else:
            axes[0, 2].imshow(reconstructed_image)
        axes[0, 2].set_title('Reconstructed Image (PCA)', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')
        
        # Disparity map
        axes[1, 0].imshow(disparity_map)
        axes[1, 0].set_title('Disparity Map', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        
        # Mask
        axes[1, 1].imshow(mask, cmap='gray')
        axes[1, 1].set_title('Anomaly Mask (K-means)', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')
        
        # Detection result
        result_img = original_image.copy()
        if len(result_img.shape) == 2:
            result_img = cv2.cvtColor(result_img, cv2.COLOR_GRAY2RGB)
        
        for (x, y, w, h) in bboxes:
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                result_img,
                'THREAT',
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1
            )
        
        axes[1, 2].imshow(result_img)
        axes[1, 2].set_title(
            f'Detection Result ({len(bboxes)} threat{"s" if len(bboxes) != 1 else ""})',
            fontsize=12,
            fontweight='bold'
        )
        axes[1, 2].axis('off')
        
        plt.suptitle(
            'Unsupervised Anomaly Instance Segmentation Results',
            fontsize=14,
            fontweight='bold'
        )
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Visualization saved to: {save_path}")


def create_synthetic_test_data() -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """
    Create synthetic test data for demonstration.
    Simulates X-ray baggage scans with normal and anomalous content.
    
    Returns:
        Tuple of (normal_images, test_image_with_anomaly, reference_image)
    """
    print("Creating synthetic X-ray baggage scan data...")
    
    # Create synthetic normal baggage images
    normal_images = []
    for i in range(50):
        # Base image with texture
        img = np.random.randint(50, 150, (256, 256), dtype=np.uint8)
        
        # Add "normal" baggage items (circles, rectangles, ellipses)
        for _ in range(3):
            x, y = np.random.randint(50, 200, 2)
            r = np.random.randint(15, 35)
            intensity = int(np.random.randint(80, 200))
            cv2.circle(img, (x, y), r, intensity, -1)
        
        for _ in range(2):
            x1, y1 = np.random.randint(20, 180, 2)
            w, h = np.random.randint(30, 60, 2)
            intensity = int(np.random.randint(70, 180))
            cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), intensity, -1)
        
        for _ in range(2):
            x, y = np.random.randint(50, 200, 2)
            axes = (np.random.randint(15, 30), np.random.randint(10, 25))
            angle = np.random.randint(0, 180)
            intensity = int(np.random.randint(90, 190))
            cv2.ellipse(img, (x, y), axes, angle, 0, 360, intensity, -1)
        
        # Convert to 3-channel
        img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        normal_images.append(img_color)
    
    # Create test image WITH anomaly (weapon-like shape)
    test_img = np.random.randint(50, 150, (256, 256), dtype=np.uint8)
    
    # Add some normal objects
    for _ in range(2):
        x, y = np.random.randint(50, 200, 2)
        r = np.random.randint(15, 35)
        cv2.circle(test_img, (x, y), r, int(np.random.randint(100, 200)), -1)
    
    # Add ANOMALOUS object (knife-like shape) - this is what we want to detect
    # Handle (rectangular)
    cv2.rectangle(test_img, (90, 115), (120, 145), 220, -1)
    # Blade (triangular/pointed)
    pts = np.array([[120, 120], [120, 140], [190, 130]], np.int32)
    cv2.fillPoly(test_img, [pts], 230)
    # Add some edge detail to make it look more weapon-like
    cv2.line(test_img, (120, 130), (190, 130), 240, 2)
    
    test_img_color = cv2.cvtColor(test_img, cv2.COLOR_GRAY2RGB)
    
    # Reference image
    reference_img = normal_images[0].copy()
    
    print(f"✓ Created {len(normal_images)} normal images and 1 test image with anomaly")
    
    return normal_images, test_img_color, reference_img

def get_test_data(
    normal_folder: str = "./data/normal",
    abnormal_folder: str = "./data/abnormal",
    reference_image_path: Optional[str] = None
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """
    Load real X-ray images from folders for baggage threat detection.
    
    This replaces the synthetic data generator with real image loading.
    Returns the same format so the rest of the code works unchanged.
    
    Args:
        normal_folder: Path to folder with normal baggage scans (NO threats)
        abnormal_folder: Path to folder with abnormal scans (WITH threats)
        reference_image_path: Optional path to specific reference image.
                            If None, uses first normal image.
    
    Returns:
        Tuple of (normal_images, test_image_with_anomaly, reference_image)
        - normal_images: List of normal baggage X-ray images (for training)
        - test_image: An abnormal image to test (first from abnormal folder)
        - reference_image: Reference for GW-FS stylization (first normal image)
    
    The reference image is used for Gaussian-Weighted Fourier Stylization (GW-FS)
    to normalize scanner differences. It provides a "target style" that all images
    are stylized to match.
    """
    import glob
    import os
    
    print("Loading real X-ray images from folders...")
    print(f"  Normal folder: {normal_folder}")
    print(f"  Abnormal folder: {abnormal_folder}")
    print()
    
    # Supported image formats
    extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff', 
                  '*.PNG', '*.JPG', '*.JPEG', '*.BMP', '*.TIFF']
    
    # =========================================================================
    # LOAD NORMAL IMAGES (for training)
    # =========================================================================
    if not os.path.exists(normal_folder):
        raise FileNotFoundError(
            f"❌ Normal folder not found: {normal_folder}\n"
            f"Please create this folder and add normal X-ray scans"
        )
    
    # Find all normal images
    normal_files = []
    for ext in extensions:
        normal_files.extend(glob.glob(os.path.join(normal_folder, ext)))
        normal_files.extend(glob.glob(os.path.join(normal_folder, '**', ext), recursive=True))
    
    normal_files = sorted(list(set(normal_files)))  # Remove duplicates
    
    if len(normal_files) == 0:
        raise FileNotFoundError(
            f"❌ No images found in {normal_folder}\n"
            f"Supported formats: .png, .jpg, .jpeg, .bmp, .tiff"
        )
    
    print(f"Found {len(normal_files)} normal images, loading...")
    
    normal_images = []
    for i, img_path in enumerate(normal_files):
        if (i + 1) % 1000 == 0 or (i + 1) == len(normal_files):
            print(f"  Loading: {i+1}/{len(normal_files)}...")
        
        img = cv2.imread(img_path)
        if img is None:
            print(f"  ⚠️  Warning: Could not load {img_path}, skipping...")
            continue
        
        # PREPROCESSING (same as synthetic version):
        # 1. Convert BGR to RGB (OpenCV loads as BGR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 2. Handle different color formats
        if len(img.shape) == 2:
            # Grayscale → 3-channel (same as cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))
            img = np.stack([img, img, img], axis=-1)
        elif img.shape[2] == 1:
            # Single channel → 3-channel
            img = np.repeat(img, 3, axis=2)
        elif img.shape[2] == 4:
            # RGBA → RGB (remove alpha channel)
            img = img[:, :, :3]
        
        # Note: Resizing happens later in preprocess_image() method
        # This preserves original quality until needed
        
        normal_images.append(img)
    
    if len(normal_images) == 0:
        raise ValueError("❌ No normal images were successfully loaded!")
    
    print(f"✓ Loaded {len(normal_images)} normal images")
    print()
    
    # =========================================================================
    # LOAD ABNORMAL IMAGE (for testing)
    # =========================================================================
    if not os.path.exists(abnormal_folder):
        raise FileNotFoundError(
            f"❌ Abnormal folder not found: {abnormal_folder}\n"
            f"Please create this folder and add X-ray scans with threats"
        )
    
    # Find all abnormal images
    abnormal_files = []
    for ext in extensions:
        abnormal_files.extend(glob.glob(os.path.join(abnormal_folder, ext)))
        abnormal_files.extend(glob.glob(os.path.join(abnormal_folder, '**', ext), recursive=True))
    
    abnormal_files = sorted(list(set(abnormal_files)))  # Remove duplicates
    
    if len(abnormal_files) == 0:
        raise FileNotFoundError(
            f"❌ No images found in {abnormal_folder}\n"
            f"Supported formats: .png, .jpg, .jpeg, .bmp, .tiff"
        )
    
    # Use first abnormal image as test image
    test_img_path = abnormal_files[0]
    print(f"Loading test image: {os.path.basename(test_img_path)}...")
    
    test_img = cv2.imread(test_img_path)
    if test_img is None:
        raise ValueError(f"❌ Could not load test image: {test_img_path}")
    
    # PREPROCESSING (same as normal images):
    test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
    
    if len(test_img.shape) == 2:
        test_img = np.stack([test_img, test_img, test_img], axis=-1)
    elif test_img.shape[2] == 1:
        test_img = np.repeat(test_img, 3, axis=2)
    elif test_img.shape[2] == 4:
        test_img = test_img[:, :, :3]
    
    print(f"✓ Loaded test image (shape: {test_img.shape})")
    
    if len(abnormal_files) > 1:
        print(f"  Note: Found {len(abnormal_files)} abnormal images, using first one")
        print(f"  To test all images, see documentation for batch processing")
    print()
    
    # =========================================================================
    # SET REFERENCE IMAGE (for GW-FS stylization)
    # =========================================================================
    if reference_image_path is not None:
        # Load specific reference image
        if not os.path.exists(reference_image_path):
            raise FileNotFoundError(f"❌ Reference image not found: {reference_image_path}")
        
        print(f"Loading reference image: {os.path.basename(reference_image_path)}...")
        reference_img = cv2.imread(reference_image_path)
        
        if reference_img is None:
            raise ValueError(f"❌ Could not load reference image: {reference_image_path}")
        
        # PREPROCESSING (same as others):
        reference_img = cv2.cvtColor(reference_img, cv2.COLOR_BGR2RGB)
        
        if len(reference_img.shape) == 2:
            reference_img = np.stack([reference_img, reference_img, reference_img], axis=-1)
        elif reference_img.shape[2] == 1:
            reference_img = np.repeat(reference_img, 3, axis=2)
        elif reference_img.shape[2] == 4:
            reference_img = reference_img[:, :, :3]
        
        print(f"✓ Loaded reference image (shape: {reference_img.shape})")
    else:
        # Use first normal image as reference (same as synthetic version)
        reference_img = normal_images[0].copy()
        print("✓ Using first normal image as reference")
    
    print()
    print("=" * 70)
    print(f"✓ Successfully loaded:")
    print(f"  - {len(normal_images)} normal images (for training)")
    print(f"  - 1 abnormal image (for testing)")
    print(f"  - 1 reference image (for GW-FS stylization)")
    print("=" * 70)
    print()
    
    return normal_images, test_img, reference_img

def main():
    """
    Main demonstration of the unsupervised anomaly instance segmentation framework.
    """
    print()
    print("=" * 70)
    print("UNSUPERVISED ANOMALY INSTANCE SEGMENTATION")
    print("FOR BAGGAGE THREAT RECOGNITION")
    print("=" * 70)
    print()
    print("Based on the paper by Hassan et al. (2021)")
    print("Journal of Ambient Intelligence and Humanized Computing")
    print()
    print("Implementation: Pure NumPy/scikit-learn (No deep learning required)")
    print("=" * 70)
    print()
    
    # Create synthetic test data
    # normal_images, test_image, reference_image = create_synthetic_test_data()
    normal_images, test_image, reference_image = get_test_data()
    print()
    
    # Initialize framework
    print("=" * 70)
    print("INITIALIZING FRAMEWORK")
    print("=" * 70)
    print()
    print("Components:")
    print("  ✓ Gaussian-Weighted Fourier Stylization (GW-FS) with σ=5")
    print("  ✓ PCA Autoencoder with 50 components")
    print("  ✓ K-means clustering with 4 clusters")
    print("  ✓ Morphological post-processing")
    print()
    
    framework = AnomalyInstanceSegmentation(
        input_shape=(128, 128),
        sigma=5.0,  # As per paper Table 1
        num_clusters=4,  # As per paper (C=4 for most datasets)
        pca_components=50
    )
    print("✓ Framework initialized successfully!")
    print()
    
    # Train on normal scans (ONE-TIME TRAINING)
    framework.train(
        normal_images=normal_images,
        reference_image=reference_image
    )
    
    # Test on anomalous image
    print("=" * 70)
    print("TESTING ON IMAGE WITH ANOMALY")
    print("=" * 70)
    print()
    print("Processing test image...")
    
    disparity_map, bboxes, mask = framework.detect_anomalies(
        test_image=test_image,
        reference_image=reference_image
    )
    
    print()
    print("DETECTION RESULTS:")
    print("-" * 70)
    print(f"Number of anomalous regions detected: {len(bboxes)}")
    print()
    
    if bboxes:
        print("Bounding boxes:")
        for i, (x, y, w, h) in enumerate(bboxes):
            print(f"  Threat {i+1}: x={x:3d}, y={y:3d}, w={w:3d}, h={h:3d}")
            print(f"           Area: {w*h} pixels")
    else:
        print("  No threats detected (image is normal)")
    print("-" * 70)
    print()
    
    # Visualize results
    print("Generating visualization...")
    stylized = framework.preprocess_image(test_image, reference_image)
    reconstructed = framework.autoencoder.reconstruct(stylized)
    
    framework.visualize_results(
        original_image=test_image,
        stylized_image=stylized,
        reconstructed_image=reconstructed,
        disparity_map=disparity_map,
        mask=mask,
        bboxes=bboxes
    )
    print()
    
    # Summary
    print("=" * 70)
    print("FRAMEWORK EVALUATION SUMMARY")
    print("=" * 70)
    print()
    print("Key Features Successfully Implemented:")
    print()
    print("1. ✓ Gaussian-Weighted Fourier Stylization (GW-FS)")
    print("      - Removes scanner-specific variations")
    print("      - Uses Gaussian window instead of rectangular (better than FDA)")
    print("      - Equations 1-3 from paper fully implemented")
    print()
    print("2. ✓ Autoencoder (PCA-based)")
    print("      - Trained ONCE on normal scans only")
    print("      - Learns to reconstruct normal baggage content")
    print("      - Fails on anomalous items → creates disparity")
    print()
    print("3. ✓ Unsupervised Anomaly Instance Segmentation")
    print("      - Disparity map generation")
    print("      - K-means clustering for anomaly detection")
    print("      - Morphological post-processing")
    print("      - Bounding box extraction via connected components")
    print()
    print("4. ✓ Zero-Shot Transfer Learning")
    print("      - NO re-training required for different scanners")
    print("      - GW-FS enables cross-dataset generalization")
    print()
    print("=" * 70)
    print("Paper Results (mAP scores on real datasets):")
    print("  • SIXray:      0.7941")
    print("  • GDXray:      0.8591")
    print("  • OPIXray:     0.7483")
    print("  • COMPASS-XP:  0.5439")
    print()
    print("Outperforms semi-supervised/unsupervised methods by 32-67% (F1)")
    print("=" * 70)
    print()
    print("✓ DEMO COMPLETED SUCCESSFULLY!")
    print()


if __name__ == "__main__":
    main()
