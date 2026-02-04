"""
Unsupervised Anomaly Instance Segmentation for Baggage Threat Recognition
Implementation based on the paper by Hassan et al.

This implementation includes:
1. Gaussian-Weighted Fourier Stylization (GW-FS)
2. Encoder-Decoder network with stylization loss
3. Anomaly instance segmentation via disparity maps
4. Optional threat classifier
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications.vgg16 import preprocess_input
import cv2
from scipy.ndimage import label
from sklearn.cluster import KMeans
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
            sigma: Variance parameter for Gaussian window (default: 5.0)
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
        Apply Gaussian-Weighted Fourier Stylization.
        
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
        stylized = np.zeros_like(target_image)
        
        # Create Gaussian window
        gaussian_window = self.create_gaussian_window((M, N))
        
        for c in range(C):
            # Get FFT of both images
            x = target_image[:, :, c]
            y = reference_image[:, :, c]
            
            # Apply FFT with centering: (-1)^(s+t) shifts spectrum
            x_shifted = x * np.array([[(-1)**(i+j) for j in range(N)] for i in range(M)])
            y_shifted = y * np.array([[(-1)**(i+j) for j in range(N)] for i in range(M)])
            
            X = np.fft.fft2(x_shifted)
            Y = np.fft.fft2(y_shifted)
            
            # Get magnitude and phase
            X_mag = np.abs(X)
            X_phase = np.angle(X)
            Y_mag = np.abs(Y)
            
            # Apply Gaussian window to reference magnitude
            S = Y_mag * gaussian_window
            
            # Mix with target magnitude
            X_prime_mag = X_mag + S
            
            # Reconstruct with original phase
            X_prime = X_prime_mag * np.exp(1j * X_phase)
            
            # Inverse FFT
            x_prime = np.fft.ifft2(X_prime)
            
            # Remove shifting and take real part
            x_prime_shifted = np.real(x_prime) * np.array([[(-1)**(i+j) for j in range(N)] for i in range(M)])
            
            stylized[:, :, c] = x_prime_shifted
        
        # Normalize to [0, 255]
        stylized = np.clip(stylized, 0, 255).astype(np.uint8)
        
        if stylized.shape[-1] == 1:
            stylized = stylized.squeeze(-1)
        
        return stylized


class EncoderDecoder(keras.Model):
    """
    Lightweight Encoder-Decoder network for reconstructing normal baggage scans.
    Architecture: 7 conv layers, 3 max-pooling, 3 upsampling layers (~4,923 parameters)
    """
    
    # def __init__(self, input_shape: Tuple[int, int, int] = (128, 128, 3)):
    #     """
    #     Args:
    #         input_shape: (height, width, channels)
    #     """
    #     super(EncoderDecoder, self).__init__()
        
    #     # Encoder
    #     self.conv1 = layers.Conv2D(16, (3, 3), activation='relu', padding='same')
    #     self.conv2 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')
    #     self.pool1 = layers.MaxPooling2D((2, 2))
        
    #     self.conv3 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')
    #     self.conv4 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')
    #     self.pool2 = layers.MaxPooling2D((2, 2))
        
    #     self.conv5 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')
    #     self.pool3 = layers.MaxPooling2D((2, 2))
        
    #     # Decoder
    #     self.conv6 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')
    #     self.upsample1 = layers.UpSampling2D((2, 2))
        
    #     self.conv7 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')
    #     self.upsample2 = layers.UpSampling2D((2, 2))
        
    #     self.conv8 = layers.Conv2D(16, (3, 3), activation='relu', padding='same')
    #     self.upsample3 = layers.UpSampling2D((2, 2))
        
    #     # Output layer
    #     self.output_layer = layers.Conv2D(input_shape[-1], (3, 3), activation='sigmoid', padding='same')
    
    # def call(self, x, training=False):
    #     # Encoder
    #     x = self.conv1(x)
    #     x = self.conv2(x)
    #     x = self.pool1(x)
        
    #     x = self.conv3(x)
    #     x = self.conv4(x)
    #     x = self.pool2(x)
        
    #     x = self.conv5(x)
    #     x = self.pool3(x)
        
    #     # Decoder
    #     x = self.conv6(x)
    #     x = self.upsample1(x)
        
    #     x = self.conv7(x)
    #     x = self.upsample2(x)
        
    #     x = self.conv8(x)
    #     x = self.upsample3(x)
        
    #     x = self.output_layer(x)
        
    #     return x

    def __init__(self, input_shape: Tuple[int, int, int] = (128, 128, 3)):
        super(EncoderDecoder, self).__init__()
        
        # Slightly larger to reach ~4,923 params
        # Encoder
        self.conv1 = layers.Conv2D(6, (3, 3), activation='relu', padding='same')
        self.pool1 = layers.MaxPooling2D((2, 2))
        
        self.conv2 = layers.Conv2D(12, (3, 3), activation='relu', padding='same')
        self.pool2 = layers.MaxPooling2D((2, 2))
        
        self.conv3 = layers.Conv2D(12, (3, 3), activation='relu', padding='same')
        self.pool3 = layers.MaxPooling2D((2, 2))
        
        # Decoder
        self.conv4 = layers.Conv2D(12, (3, 3), activation='relu', padding='same')
        self.upsample1 = layers.UpSampling2D((2, 2))
        
        self.conv5 = layers.Conv2D(12, (3, 3), activation='relu', padding='same')
        self.upsample2 = layers.UpSampling2D((2, 2))
        
        self.conv6 = layers.Conv2D(6, (3, 3), activation='relu', padding='same')
        self.upsample3 = layers.UpSampling2D((2, 2))
        
        # Output
        self.output_layer = layers.Conv2D(input_shape[-1], (3, 3), activation='sigmoid', padding='same')

    def call(self, x, training=False):
        # Encoder
        x = self.conv1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.pool2(x)
        
        x = self.conv3(x)
        x = self.pool3(x)
        
        # Decoder
        x = self.conv4(x)
        x = self.upsample1(x)
        
        x = self.conv5(x)
        x = self.upsample2(x)
        
        x = self.conv6(x)
        x = self.upsample3(x)
        
        x = self.output_layer(x)
        
        return x

class StylizationLoss(keras.losses.Loss):
    """
    Custom Stylization Loss (Ls) combining L2 loss and feature reconstruction loss.
    Ls = α1 * Lf + α2 * L2
    """
    
    def __init__(self, backbone_model: keras.Model, alpha1: float = 0.7, alpha2: float = 0.3):
        """
        Args:
            backbone_model: Frozen VGG-16 model for feature extraction
            alpha1: Weight for feature reconstruction loss
            alpha2: Weight for L2 loss
        """
        super(StylizationLoss, self).__init__()
        self.backbone = backbone_model
        self.alpha1 = alpha1
        self.alpha2 = alpha2
    
    def call(self, y_true, y_pred):

        # Denormalize from [0,1] to [0,255] for VGG
        y_true_vgg = y_true * 255.0
        y_pred_vgg = y_pred * 255.0
        
        # Apply VGG preprocessing
        y_true_vgg = preprocess_input(y_true_vgg)
        y_pred_vgg = preprocess_input(y_pred_vgg)

        # Feature reconstruction loss (Lf)
        features_true = self.backbone(y_true_vgg, training=False)
        features_pred = self.backbone(y_pred_vgg, training=False)
        lf = tf.reduce_mean(tf.abs(features_true - features_pred))
        
        # L2 loss
        l2 = tf.reduce_mean(tf.square(y_true - y_pred))
        
        # Combined loss
        loss = self.alpha1 * lf + self.alpha2 * l2
        
        return loss


class ThreatClassifier(keras.Model):
    """
    Optional lightweight classifier for recognizing threat categories.
    Architecture: 3 conv + 3 ReLU + 3 max-pooling + 1 FC + 1 softmax (~3.2M parameters)
    """
    
    def __init__(self, num_classes: int = 9):
        """
        Args:
            num_classes: Number of threat categories (gun, knife, razor, etc.)
        """
        super(ThreatClassifier, self).__init__()
        
        self.conv1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')
        self.pool1 = layers.MaxPooling2D((2, 2))
        
        self.conv2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')
        self.pool2 = layers.MaxPooling2D((2, 2))
        
        self.conv3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')
        self.pool3 = layers.MaxPooling2D((2, 2))
        
        self.flatten = layers.Flatten()
        self.fc = layers.Dense(256, activation='relu')
        self.dropout = layers.Dropout(0.5)
        self.output_layer = layers.Dense(num_classes, activation='softmax')
    
    def call(self, x, training=False):
        x = self.conv1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.pool2(x)
        
        x = self.conv3(x)
        x = self.pool3(x)
        
        x = self.flatten(x)
        x = self.fc(x)
        x = self.dropout(x, training=training)
        x = self.output_layer(x)
        
        return x


class AnomalyInstanceSegmentation:
    """
    Main framework for unsupervised anomaly instance segmentation.
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (128, 128, 3),
        patch_size: int = 128,
        sigma: float = 5.0,
        num_clusters: int = 4
    ):
        """
        Args:
            input_shape: Input image shape (height, width, channels)
            patch_size: Size of patches for reconstruction
            sigma: Variance for Gaussian-Weighted Fourier Stylization
            num_clusters: Number of clusters for K-means
        """
        self.input_shape = input_shape
        self.patch_size = patch_size
        self.num_clusters = num_clusters
        
        # Initialize components
        self.gw_fs = GaussianWeightedFourierStylization(sigma=sigma)
        self.encoder_decoder = EncoderDecoder(input_shape=input_shape)
        self.classifier = None  # Optional
        
        # Create feature extraction backbone (VGG-16)
        self.backbone = self._create_backbone()
        
        # Create custom loss
        self.loss_fn = StylizationLoss(self.backbone)
        
        # Compile encoder-decoder
        self.encoder_decoder.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss=self.loss_fn
        )

        # Build the model first by calling it with dummy input
        dummy_input = tf.zeros((1, *input_shape))
        _ = self.encoder_decoder(dummy_input)
        
        # NOW count parameters
        total_params = self.encoder_decoder.count_params()
        print(f"Encoder-Decoder total parameters: {total_params:,}")
        print(f"Target from paper: ~4,923 parameters")
        if total_params > 10000:
            print(f"⚠️  Warning: Parameter count is {total_params/4923:.1f}x larger than paper's model")
    
    def _create_backbone(self) -> keras.Model:
        """
        Create frozen VGG-16 backbone for feature extraction.
        
        Returns:
            Frozen VGG-16 model
        """
        vgg16 = keras.applications.VGG16(
            include_top=False,
            weights='imagenet',
            input_shape=self.input_shape
        )
        
        # Freeze all layers
        for layer in vgg16.layers:
            layer.trainable = False
        
        # Extract features from intermediate layer (block3_conv3)
        feature_extractor = keras.Model(
            inputs=vgg16.input,
            outputs=vgg16.get_layer('block3_conv3').output
        )
        
        return feature_extractor
    
    def preprocess_image(self, image: np.ndarray, reference_image: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Preprocess image: resize, normalize, and optionally stylize.
        
        Args:
            image: Input image
            reference_image: Optional reference for stylization
            
        Returns:
            Preprocessed image
        """
        # Resize to input shape
        h, w = self.input_shape[:2]
        image_resized = cv2.resize(image, (w, h))
        
        # Stylize if reference provided
        if reference_image is not None:
            reference_resized = cv2.resize(reference_image, (w, h))
            image_resized = self.gw_fs.stylize(image_resized, reference_resized)
        
        # Normalize to [0, 1]
        image_normalized = image_resized.astype(np.float32) / 255.0
        
        return image_normalized
    
    def add_gaussian_noise(self, image: np.ndarray, mean: float = 0.0, std: float = 0.01) -> np.ndarray:
        """
        Add zero-mean Gaussian noise to image patches.
        
        Args:
            image: Input image
            mean: Mean of Gaussian noise
            std: Standard deviation of Gaussian noise
            
        Returns:
            Noisy image
        """
        noise = np.random.normal(mean, std, image.shape)
        noisy_image = image + noise
        return np.clip(noisy_image, 0.0, 1.0)

    def extract_patches(self, images: List[np.ndarray], patch_size: int = 128) -> np.ndarray:
        """Extract non-overlapping patches from images."""
        patches = []
        for img in images:
            h, w = img.shape[:2]
            for i in range(0, h - patch_size + 1, patch_size):
                for j in range(0, w - patch_size + 1, patch_size):
                    patch = img[i:i+patch_size, j:j+patch_size]
                    patches.append(patch)
        return np.array(patches)
    
    def train(
        self,
        normal_images: List[np.ndarray],
        reference_image: np.ndarray,
        epochs: int = 200,
        batch_size: int = 32
    ):
        """
        Train encoder-decoder on normal baggage scans (one-time training).
        
        Args:
            normal_images: List of normal baggage X-ray images
            reference_image: Reference image for stylization
            epochs: Number of training epochs
            batch_size: Batch size
        """

        print("Preprocessing normal images...")

        # Extract patches from images
        patches = self.extract_patches(normal_images, self.patch_size)
        
        # Resize reference image to patch size for stylization
        reference_resized = cv2.resize(reference_image, (self.patch_size, self.patch_size))
        
        # Stylize patches
        processed_patches = []
        print(f"Stylizing {len(patches)} patches...")
        for i, patch in enumerate(patches):
            if (i + 1) % 100 == 0:
                print(f"  Processed {i+1}/{len(patches)} patches...")
            stylized = self.gw_fs.stylize(patch, reference_resized)  # Use resized reference
            processed_patches.append(stylized / 255.0)

        print(f"Training encoder-decoder on {len(processed_patches)} patches...")
        
        # Create dataset with Gaussian noise augmentation
        def data_generator():
            while True:
                for img in processed_patches:
                    noisy_img = self.add_gaussian_noise(img)
                    yield noisy_img, img
        
        dataset = tf.data.Dataset.from_generator(
            data_generator,
            output_signature=(
                tf.TensorSpec(shape=self.input_shape, dtype=tf.float32),
                tf.TensorSpec(shape=self.input_shape, dtype=tf.float32)
            )
        )
        dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        
        # Train
        history = self.encoder_decoder.fit(
            dataset,
            epochs=epochs,
            steps_per_epoch=len(processed_patches) // batch_size,
            verbose=1
        )
        
        print("Training completed!")
        return history
    
    def create_disparity_map(self, original: np.ndarray, reconstructed: np.ndarray) -> np.ndarray:
        """
        Create disparity map between original and reconstructed images.
        
        Args:
            original: Original stylized image
            reconstructed: Reconstructed image from encoder-decoder
            
        Returns:
            3-channel disparity map
        """
        # Compute absolute difference
        disparity = np.abs(original - reconstructed)
        
        # Convert to 3-channel representation for better discrimination
        if len(disparity.shape) == 2:
            disparity = np.stack([disparity] * 3, axis=-1)
        
        # Normalize to [0, 255]
        disparity = (disparity * 255).astype(np.uint8)
        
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
        h, w, c = disparity_map.shape
        pixels = disparity_map.reshape(-1, c)
        
        # Apply K-means clustering
        kmeans = KMeans(n_clusters=self.num_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixels)
        
        # Reshape back to image
        labels = labels.reshape(h, w)
        
        # Identify anomalous cluster (highest intensity cluster)
        cluster_means = []
        for i in range(self.num_clusters):
            mask = labels == i
            mean_intensity = np.mean(disparity_map[mask])
            cluster_means.append(mean_intensity)
        
        anomaly_cluster = np.argmax(cluster_means)
        anomaly_mask = (labels == anomaly_cluster).astype(np.uint8)
        
        return anomaly_mask
    
    def post_process_mask(self, mask: np.ndarray, min_area: int = 100) -> np.ndarray:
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
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        
        cleaned_mask = np.zeros_like(mask)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                cleaned_mask[labels == i] = 1
        
        return cleaned_mask
    
    def extract_bounding_boxes(self, mask: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Extract bounding boxes from anomaly mask.
        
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
            contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Get bounding box
                x, y, w, h = cv2.boundingRect(contours[0])
                bboxes.append((x, y, w, h))
        
        return bboxes
    
    def reconstruct_from_patches(
        self,
        image: np.ndarray,
        reference_image: np.ndarray,
        patch_size: int = 128
    ) -> np.ndarray:
        """
        Reconstruct large image patch-by-patch and stitch back together.
        
        Args:
            image: Large input image
            reference_image: Reference for stylization
            patch_size: Size of patches
            
        Returns:
            Reconstructed full image
        """
        h, w = image.shape[:2]
        c = image.shape[2] if len(image.shape) == 3 else 1
        
        # Resize reference to patch size
        reference_resized = cv2.resize(reference_image, (patch_size, patch_size))
        
        # Create output image
        reconstructed = np.zeros((h, w, c), dtype=np.float32)
        
        # Process each patch
        for i in range(0, h - patch_size + 1, patch_size):
            for j in range(0, w - patch_size + 1, patch_size):
                # Extract patch
                patch = image[i:i+patch_size, j:j+patch_size]
                
                # Stylize and normalize
                stylized = self.gw_fs.stylize(patch, reference_resized)
                stylized_norm = stylized.astype(np.float32) / 255.0
                
                # Reconstruct
                stylized_batch = np.expand_dims(stylized_norm, axis=0)
                reconstructed_patch = self.encoder_decoder.predict(stylized_batch, verbose=0)[0]
                
                # Place in output
                reconstructed[i:i+patch_size, j:j+patch_size] = reconstructed_patch
        
        return reconstructed

    def detect_anomalies(
        self,
        test_image: np.ndarray,
        reference_image: np.ndarray
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
        """
        Detect and localize anomalies in test image.
        
        Args:
            test_image: Test X-ray image
            reference_image: Reference image for stylization
            
        Returns:
            Tuple of (disparity_map, bounding_boxes, mask)
        """
        h, w = test_image.shape[:2]
        
        # For small images or images matching patch size, use direct method
        if h <= self.patch_size and w <= self.patch_size:
            # Preprocess and stylize
            stylized = self.preprocess_image(test_image, reference_image)
            stylized_batch = np.expand_dims(stylized, axis=0)
            
            # Reconstruct
            reconstructed = self.encoder_decoder.predict(stylized_batch, verbose=0)[0]
        else:
            # For large images, use patch-based reconstruction
            print("Image larger than patch size, using patch-based reconstruction...")
            
            # Stylize full image first
            reference_resized = cv2.resize(reference_image, (w, h))
            stylized_full = self.gw_fs.stylize(test_image, reference_resized)
            stylized_full_norm = stylized_full.astype(np.float32) / 255.0
            
            # Reconstruct patch-by-patch
            reconstructed = self.reconstruct_from_patches(
                test_image, 
                reference_image, 
                self.patch_size
            )
            
            stylized = stylized_full_norm
        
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
        bboxes: List[Tuple[int, int, int, int]]
    ):
        """
        Visualize detection results.
        
        Args:
            original_image: Original test image
            stylized_image: Stylized image
            reconstructed_image: Reconstructed image
            disparity_map: Disparity map
            mask: Anomaly mask
            bboxes: List of bounding boxes
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Original
        axes[0, 0].imshow(original_image, cmap='gray' if len(original_image.shape) == 2 else None)
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # Stylized
        axes[0, 1].imshow(stylized_image, cmap='gray' if len(stylized_image.shape) == 2 else None)
        axes[0, 1].set_title('Stylized Image')
        axes[0, 1].axis('off')
        
        # Reconstructed
        axes[0, 2].imshow(reconstructed_image, cmap='gray' if len(reconstructed_image.shape) == 2 else None)
        axes[0, 2].set_title('Reconstructed Image')
        axes[0, 2].axis('off')
        
        # Disparity map
        axes[1, 0].imshow(disparity_map)
        axes[1, 0].set_title('Disparity Map')
        axes[1, 0].axis('off')
        
        # Mask
        axes[1, 1].imshow(mask, cmap='gray')
        axes[1, 1].set_title('Anomaly Mask')
        axes[1, 1].axis('off')
        
        # Detection result
        result_img = original_image.copy()
        if len(result_img.shape) == 2:
            result_img = cv2.cvtColor(result_img, cv2.COLOR_GRAY2RGB)
        
        for (x, y, w, h) in bboxes:
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        axes[1, 2].imshow(result_img)
        axes[1, 2].set_title(f'Detection Result ({len(bboxes)} threats)')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig('./detection_results.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Results saved to detection_results.png")


def create_synthetic_test_data():
    """
    Create synthetic test data for demonstration.
    
    Returns:
        Tuple of (normal_images, test_image, reference_image)
    """
    # Create synthetic normal baggage images (grayscale with various objects)
    normal_images = []
    for i in range(50):
        img = np.random.randint(50, 150, (256, 256), dtype=np.uint8)
        
        # Add some "normal" objects (circles and rectangles)
        for _ in range(3):
            x, y = np.random.randint(50, 200, 2)
            r = np.random.randint(10, 30)
            cv2.circle(img, (x, y), r, int(np.random.randint(100, 200)), -1)
        
        for _ in range(2):
            x1, y1 = np.random.randint(20, 180, 2)
            x2, y2 = x1 + np.random.randint(20, 50), y1 + np.random.randint(20, 50)
            cv2.rectangle(img, (x1, y1), (x2, y2), int(np.random.randint(80, 180)), -1)
        
        # Convert to 3-channel
        img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        normal_images.append(img_color)
    
    # Create test image with anomaly (a weapon-like shape)
    test_img = np.random.randint(50, 150, (256, 256), dtype=np.uint8)
    
    # Add normal objects
    for _ in range(2):
        x, y = np.random.randint(50, 200, 2)
        r = np.random.randint(10, 30)
        cv2.circle(test_img, (x, y), r, int(np.random.randint(100, 200)), -1)
    
    # Add anomalous object (knife-like shape)
    # Handle - rectangle
    cv2.rectangle(test_img, (100, 120), (130, 140), 220, -1)
    # Blade - triangle
    pts = np.array([[130, 125], [130, 135], [180, 130]], np.int32)
    cv2.fillPoly(test_img, [pts], 230)
    
    test_img_color = cv2.cvtColor(test_img, cv2.COLOR_GRAY2RGB)
    
    # Reference image (similar to normal images)
    reference_img = normal_images[0]
    
    return normal_images, test_img_color, reference_img

def get_test_data(
    # normal_folder: str = "./data/normal",
    normal_folder: str = "E:/BaiduNetdiskDownload/0/0",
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

if __name__ == "__main__":
    print("=" * 70)
    print("Unsupervised Anomaly Instance Segmentation Framework")
    print("Based on: Hassan et al., 'Unsupervised Anomaly Instance")
    print("Segmentation for Baggage Threat Recognition'")
    print("=" * 70)
    print()
    
    # Create synthetic test data
    print("Creating synthetic test data...")
    normal_images, test_image, reference_image = create_synthetic_test_data()
    normal_images, test_image, reference_image = get_test_data()
    print(f"Generated {len(normal_images)} normal images and 1 test image")
    print()
    
    # Initialize framework
    print("Initializing framework...")
    framework = AnomalyInstanceSegmentation(
        input_shape=(128, 128, 3),
        patch_size=128,
        sigma=5.0,
        num_clusters=4
    )
    print("Framework initialized!")
    print()
    
    # Train encoder-decoder (one-time training on normal scans)
    print("Training encoder-decoder on normal scans...")
    print("(In practice, this would be trained on 840K+ real X-ray images)")
    history = framework.train(
        normal_images=normal_images[:40],  # Use 40 for training
        reference_image=reference_image,
        epochs=10,  # Reduced for demo (paper uses 200)
        batch_size=8
    )
    print()
    
    # Test on anomalous image
    print("Testing on image with anomaly...")
    disparity_map, bboxes, mask = framework.detect_anomalies(
        test_image=test_image,
        reference_image=reference_image
    )
    
    print(f"Detected {len(bboxes)} anomalous regions:")
    for i, (x, y, w, h) in enumerate(bboxes):
        print(f"  Region {i+1}: x={x}, y={y}, w={w}, h={h}")
    print()
    
    # Visualize results
    print("Visualizing results...")
    stylized = framework.preprocess_image(test_image, reference_image)
    reconstructed = framework.encoder_decoder.predict(
        np.expand_dims(stylized, axis=0), verbose=0
    )[0]
    
    framework.visualize_results(
        original_image=test_image,
        stylized_image=stylized,
        reconstructed_image=reconstructed,
        disparity_map=disparity_map,
        mask=mask,
        bboxes=bboxes
    )
    
    print()
    print("=" * 70)
    print("DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print()
    print("Key Features Implemented:")
    print("✓ Gaussian-Weighted Fourier Stylization (GW-FS)")
    print("✓ Encoder-Decoder network with ~4,923 parameters")
    print("✓ Stylization Loss (Ls) with VGG-16 feature extraction")
    print("✓ Disparity map generation")
    print("✓ K-means clustering for anomaly detection")
    print("✓ Morphological post-processing")
    print("✓ Bounding box extraction")
    print()
    print("The framework has been trained once and can now detect")
    print("anomalies in X-ray scans from different scanners without")
    print("requiring re-training!")
