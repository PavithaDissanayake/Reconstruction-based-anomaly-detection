"""
Main Anomaly Instance Segmentation Framework.

This is the core class that ties everything together.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import cv2
from sklearn.cluster import KMeans
from typing import Tuple, List, Optional

from ..models import EncoderDecoder, StylizationLoss
from ..utils import GaussianWeightedFourierStylization
from ..data import image_patch_generator
from ..config import config


class AnomalyInstanceSegmentation:
    """
    Unsupervised Anomaly Instance Segmentation for Baggage Threat Recognition.
    
    Main framework that implements the complete pipeline:
    1. Gaussian-Weighted Fourier Stylization (GW-FS)
    2. Encoder-Decoder training
    3. Disparity map generation
    4. K-means clustering
    5. Morphological post-processing
    6. Bounding box extraction
    
    Reference:
        Hassan et al., "Unsupervised Anomaly Instance Segmentation for Baggage Threat Recognition"
        Journal of Ambient Intelligence and Humanized Computing, 2021
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = None,
        patch_size: int = None,
        sigma: float = None,
        num_clusters: int = None
    ):
        """
        Initialize the anomaly detection framework.
        
        Args:
            input_shape: Input image shape (height, width, channels). Defaults from config.
            patch_size: Size of patches for reconstruction. Defaults from config.
            sigma: Variance for GW-FS. Defaults from config.
            num_clusters: Number of clusters for K-means. Defaults from config.
        """
        # Load from config if not provided
        self.input_shape = input_shape or config.INPUT_SHAPE
        self.patch_size = patch_size or config.PATCH_SIZE
        self.sigma = sigma or config.SIGMA
        self.num_clusters = num_clusters or config.NUM_CLUSTERS
        
        # Initialize components
        self.gw_fs = GaussianWeightedFourierStylization(sigma=self.sigma)
        self.encoder_decoder = EncoderDecoder(input_shape=self.input_shape)
        self.classifier = None  # Optional
        
        # Create feature extraction backbone (VGG-16)
        self.backbone = self._create_backbone()
        
        # Create custom loss
        self.loss_fn = StylizationLoss(
            self.backbone,
            alpha1=config.ALPHA1,
            alpha2=config.ALPHA2
        )
        
        # Compile encoder-decoder
        self.encoder_decoder.compile(
            optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
            loss=self.loss_fn
        )

        # Build the model by calling it with dummy input
        dummy_input = tf.zeros((1, *self.input_shape))
        _ = self.encoder_decoder(dummy_input)
        
        # Count parameters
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
        
        # Extract features from intermediate layer
        feature_extractor = keras.Model(
            inputs=vgg16.input,
            outputs=vgg16.get_layer(config.VGG_LAYER).output
        )
        
        return feature_extractor
    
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
        h, w = self.input_shape[:2]
        image_resized = cv2.resize(image, (w, h))
        
        # Stylize if reference provided
        if reference_image is not None:
            reference_resized = cv2.resize(reference_image, (w, h))
            image_resized = self.gw_fs.stylize(image_resized, reference_resized)
        
        # Normalize to [0, 1]
        image_normalized = image_resized.astype(np.float32) / 255.0
        
        return image_normalized
    
    def add_gaussian_noise(
        self, 
        image: np.ndarray, 
        mean: float = None, 
        std: float = None
    ) -> np.ndarray:
        """
        Add zero-mean Gaussian noise to image patches.
        
        Args:
            image: Input image
            mean: Mean of Gaussian noise. Defaults from config.
            std: Standard deviation of Gaussian noise. Defaults from config.
            
        Returns:
            Noisy image
        """
        mean = mean or config.NOISE_MEAN
        std = std or config.NOISE_STD
        
        noise = np.random.normal(mean, std, image.shape)
        noisy_image = image + noise
        return np.clip(noisy_image, 0.0, 1.0)
    
    def train(
        self,
        image_paths: List[str],
        reference_image_path: str,
        epochs: int = None,
        batch_size: int = None,
        cache_size: int = None,
        use_cache: bool = None
    ):
        """
        Train encoder-decoder with smart caching for speed.
        
        Args:
            image_paths: List of image file paths
            reference_image_path: Path to reference image
            epochs: Number of training epochs. Defaults from config.
            batch_size: Batch size. Defaults from config.
            cache_size: Number of patches to cache in RAM. Defaults from config.
            use_cache: If True, cache patches in RAM (FAST). Defaults from config.
            
        Returns:
            Training history object
        """
        # Load defaults from config
        epochs = epochs or config.EPOCHS
        batch_size = batch_size or config.BATCH_SIZE
        cache_size = cache_size or config.CACHE_SIZE
        use_cache = use_cache if use_cache is not None else config.USE_CACHE
        
        from ..utils.image_utils import load_and_preprocess_image
        
        if use_cache:
            print("=" * 70)
            print("FAST MODE: Caching patches in RAM")
            print("=" * 70)
            print(f"Training on {len(image_paths)} images...")
            print(f"  Cache size: {cache_size} patches (~{cache_size * 0.2:.1f} MB)")
            print(f"  Epochs: {epochs}")
            print(f"  Batch size: {batch_size}")
            print()
            
            # Load and cache patches in RAM (one-time cost)
            print("Step 1: Loading and caching patches in RAM...")
            print("(This happens ONCE, then training is fast!)")
            print()
            
            cached_patches = []
            patch_count = 0
            
            # Load reference image
            reference_img = load_and_preprocess_image(reference_image_path)
            reference_resized = cv2.resize(reference_img, (self.patch_size, self.patch_size))
            
            # Process images
            for idx, img_path in enumerate(image_paths):
                if patch_count >= cache_size:
                    break
                
                if (idx + 1) % 100 == 0:
                    print(f"  Processed {idx + 1}/{len(image_paths)} images, cached {patch_count} patches...")
                
                try:
                    # Load image
                    img = load_and_preprocess_image(img_path)
                    
                    # Extract patches
                    h, w = img.shape[:2]
                    for i in range(0, h - self.patch_size + 1, self.patch_size):
                        for j in range(0, w - self.patch_size + 1, self.patch_size):
                            if patch_count >= cache_size:
                                break
                            
                            patch = img[i:i+self.patch_size, j:j+self.patch_size]
                            
                            # Stylize
                            stylized = self.gw_fs.stylize(patch, reference_resized)
                            stylized_norm = stylized.astype(np.float32) / 255.0
                            
                            # Cache in RAM
                            cached_patches.append(stylized_norm)
                            patch_count += 1
                        
                        if patch_count >= cache_size:
                            break
                
                except Exception as e:
                    print(f"  ⚠️  Error loading {img_path}: {e}, skipping...")
                    continue
            
            cached_patches = np.array(cached_patches)
            print()
            print(f"✓ Cached {len(cached_patches)} patches in RAM")
            print(f"  Memory usage: ~{len(cached_patches) * 0.2:.1f} MB")
            print()
            
            # Train on cached patches
            print("Step 2: Training on cached patches...")
            print()
            
            def data_generator():
                """Generate training pairs from cached patches."""
                while True:
                    indices = np.random.permutation(len(cached_patches))
                    for idx in indices:
                        patch = cached_patches[idx]
                        noisy_patch = self.add_gaussian_noise(patch)
                        yield noisy_patch, patch
            
            dataset = tf.data.Dataset.from_generator(
                data_generator,
                output_signature=(
                    tf.TensorSpec(shape=self.input_shape, dtype=tf.float32),
                    tf.TensorSpec(shape=self.input_shape, dtype=tf.float32)
                )
            )
            dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
            
            steps_per_epoch = len(cached_patches) // batch_size
            
        else:
            # Slow mode: use generator
            print("=" * 70)
            print("SLOW MODE: Using generator (minimal RAM)")
            print("=" * 70)
            print(f"Training on {len(image_paths)} images...")
            print(f"  WARNING: This will be SLOW (50+ min/epoch)")
            print()
            
            def data_generator():
                while True:
                    patch_gen = image_patch_generator(
                        image_paths, 
                        reference_image_path, 
                        self.patch_size,
                        self.sigma
                    )
                    
                    for patch in patch_gen:
                        noisy_patch = self.add_gaussian_noise(patch)
                        yield noisy_patch, patch
            
            dataset = tf.data.Dataset.from_generator(
                data_generator,
                output_signature=(
                    tf.TensorSpec(shape=self.input_shape, dtype=tf.float32),
                    tf.TensorSpec(shape=self.input_shape, dtype=tf.float32)
                )
            )
            dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
            
            steps_per_epoch = 1000
        
        # Train
        print("Starting training...")
        history = self.encoder_decoder.fit(
            dataset,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            verbose=1
        )
        
        # Performance check
        final_loss = history.history['loss'][-1]
        print()
        print("=" * 70)
        print("TRAINING COMPLETED - PERFORMANCE CHECK")
        print("=" * 70)
        print(f"Final loss: {final_loss:.6f}")
        
        if final_loss > config.MODERATE_LOSS_THRESHOLD:
            print("⚠️  WARNING: Loss is HIGH! Model may not perform well.")
            print("   Recommendations:")
            print("   1. Increase cache_size (currently too few patches)")
            print("   2. Train for more epochs")
            print(f"   3. You trained on {len(cached_patches) if use_cache else 'unknown'} patches")
            print("   4. Paper used 840K+ images with millions of patches")
        elif final_loss > config.GOOD_LOSS_THRESHOLD:
            print("⚠️  Moderate performance. Could be better.")
            print("   Consider increasing training data or epochs")
        else:
            print("✓ Good! Loss is low. Model should perform well.")
        
        print("=" * 70)
        print()
        
        return history
    
    def create_disparity_map(
        self, 
        original: np.ndarray, 
        reconstructed: np.ndarray
    ) -> np.ndarray:
        """
        Create disparity map between original and reconstructed images.
        
        Args:
            original: Original stylized image
            reconstructed: Reconstructed image from encoder-decoder
            
        Returns:
            3-channel disparity map
        """
        disparity = np.abs(original - reconstructed)
        
        # Convert to 3-channel for better discrimination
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
        h, w, c = disparity_map.shape
        pixels = disparity_map.reshape(-1, c)
        
        # Apply K-means clustering
        kmeans = KMeans(n_clusters=self.num_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixels)
        
        # Reshape back to image
        labels = labels.reshape(h, w)
        
        # Identify anomalous cluster (highest intensity)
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
        min_area: int = None
    ) -> np.ndarray:
        """
        Post-process anomaly mask using morphological operations.
        
        Args:
            mask: Binary anomaly mask
            min_area: Minimum area for valid anomalies. Defaults from config.
            
        Returns:
            Cleaned mask
        """
        min_area = min_area or config.MIN_ANOMALY_AREA
        
        # Morphological closing to fill holes
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, 
            config.MORPHOLOGY_KERNEL_SIZE
        )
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
        num_labels, labels = cv2.connectedComponents(mask)
        
        bboxes = []
        for i in range(1, num_labels):
            component_mask = (labels == i).astype(np.uint8)
            
            contours, _ = cv2.findContours(
                component_mask, 
                cv2.RETR_EXTERNAL, 
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            if contours:
                x, y, w, h = cv2.boundingRect(contours[0])
                bboxes.append((x, y, w, h))
        
        return bboxes
    
    def reconstruct_from_patches(
        self,
        image: np.ndarray,
        reference_image: np.ndarray,
        patch_size: int = None
    ) -> np.ndarray:
        """
        Reconstruct large image patch-by-patch and stitch back together.
        
        Args:
            image: Large input image
            reference_image: Reference for stylization
            patch_size: Size of patches. Defaults to self.patch_size.
            
        Returns:
            Reconstructed full image
        """
        patch_size = patch_size or self.patch_size
        h, w = image.shape[:2]
        c = image.shape[2] if len(image.shape) == 3 else 1
        
        # Resize reference to patch size
        reference_resized = cv2.resize(reference_image, (patch_size, patch_size))
        
        # Create output image
        reconstructed = np.zeros((h, w, c), dtype=np.float32)
        
        # Process each patch
        for i in range(0, h - patch_size + 1, patch_size):
            for j in range(0, w - patch_size + 1, patch_size):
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
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]], np.ndarray]:
        """
        Detect and localize anomalies in test image.
        
        Args:
            test_image: Test X-ray image
            reference_image: Reference image for stylization
            
        Returns:
            Tuple of (disparity_map, bounding_boxes, mask)
        """
        h, w = test_image.shape[:2]
        
        # For small images, use direct method
        if h <= self.patch_size and w <= self.patch_size:
            stylized = self.preprocess_image(test_image, reference_image)
            stylized_batch = np.expand_dims(stylized, axis=0)
            reconstructed = self.encoder_decoder.predict(stylized_batch, verbose=0)[0]
        else:
            # For large images, use patch-based reconstruction
            print("Image larger than patch size, using patch-based reconstruction...")
            
            # Stylize full image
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
    
    def save_model(self, path: str):
        """Save trained encoder-decoder model."""
        self.encoder_decoder.save(path)
        print(f"✓ Model saved to {path}")
    
    def load_model(self, path: str):
        """Load trained encoder-decoder model."""
        self.encoder_decoder = keras.models.load_model(
            path,
            custom_objects={'StylizationLoss': self.loss_fn}
        )
        print(f"✓ Model loaded from {path}")
