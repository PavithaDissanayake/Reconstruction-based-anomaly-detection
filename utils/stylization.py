"""
Gaussian-Weighted Fourier Stylization (GW-FS) module.

Implements the scanner variation removal technique from the paper:
Hassan et al., "Unsupervised Anomaly Instance Segmentation for Baggage Threat Recognition"
"""

import numpy as np
from typing import Tuple


class GaussianWeightedFourierStylization:
    """
    Gaussian-Weighted Fourier Stylization (GW-FS) for removing scanner variations.
    
    Uses FFT to mix low-frequency components between reference and target images,
    normalizing scanner-specific characteristics while preserving content.
    
    Reference:
        Equations 1-3 from Hassan et al. (2021)
    """
    
    def __init__(self, sigma: float = 5.0):
        """
        Initialize GW-FS stylizer.
        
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
            Gaussian window array of shape (height, width)
        """
        M, N = shape
        u = np.arange(M) - M // 2
        v = np.arange(N) - N // 2
        U, V = np.meshgrid(v, u)
        
        # Gaussian window: G = (1/(2πσ²)) * exp(-(u²+v²)/(2σ²))
        gaussian = (1 / (2 * np.pi * self.sigma**2)) * \
                   np.exp(-(U**2 + V**2) / (2 * self.sigma**2))
        return gaussian
    
    def stylize(self, target_image: np.ndarray, reference_image: np.ndarray) -> np.ndarray:
        """
        Apply Gaussian-Weighted Fourier Stylization.
        
        Implements Equations 1-3 from the paper:
        - Eq 1: FFT with centering using (-1)^(s+t) multiplication
        - Eq 2: Gaussian-weighted stylization mask S = |Y| × G
        - Eq 3: Magnitude mixing and inverse FFT
        
        Args:
            target_image: Image to be stylized (M x N or M x N x C)
            reference_image: Reference image for style transfer (M x N or M x N x C)
            
        Returns:
            Stylized image with same shape as target_image
        """
        # Handle grayscale and color images
        if len(target_image.shape) == 2:
            target_image = np.expand_dims(target_image, axis=-1)
        if len(reference_image.shape) == 2:
            reference_image = np.expand_dims(reference_image, axis=-1)
        
        M, N, C = target_image.shape
        stylized = np.zeros_like(target_image)
        
        # Create Gaussian window once for all channels
        gaussian_window = self.create_gaussian_window((M, N))
        
        # Process each color channel independently
        for c in range(C):
            # Get current channel
            x = target_image[:, :, c]
            y = reference_image[:, :, c]
            
            # Equation 1: Apply FFT with centering
            # (-1)^(s+t) shifts the zero-frequency component to center
            x_shifted = x * np.array([[(-1)**(i+j) for j in range(N)] for i in range(M)])
            y_shifted = y * np.array([[(-1)**(i+j) for j in range(N)] for i in range(M)])
            
            # Compute FFT
            X = np.fft.fft2(x_shifted)
            Y = np.fft.fft2(y_shifted)
            
            # Extract magnitude and phase
            X_mag = np.abs(X)
            X_phase = np.angle(X)
            Y_mag = np.abs(Y)
            
            # Equation 2: Apply Gaussian window to reference magnitude
            # S = |Y| × G (stylization mask)
            S = Y_mag * gaussian_window
            
            # Mix magnitudes: |X'| = |X| + S
            # This adds reference's low-frequency content to target
            X_prime_mag = X_mag + S
            
            # Reconstruct complex spectrum with original phase
            # This preserves target's spatial structure
            X_prime = X_prime_mag * np.exp(1j * X_phase)
            
            # Equation 3: Inverse FFT
            x_prime = np.fft.ifft2(X_prime)
            
            # Remove centering and take real part
            x_prime_shifted = np.real(x_prime) * \
                             np.array([[(-1)**(i+j) for j in range(N)] for i in range(M)])
            
            stylized[:, :, c] = x_prime_shifted
        
        # Normalize to [0, 255] and convert to uint8
        stylized = np.clip(stylized, 0, 255).astype(np.uint8)
        
        # Remove extra dimension if grayscale
        if stylized.shape[-1] == 1:
            stylized = stylized.squeeze(-1)
        
        return stylized
