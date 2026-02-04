"""
Data loading utilities with generator support for memory efficiency.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from ..utils.stylization import GaussianWeightedFourierStylization
from ..utils.image_utils import find_images, load_and_preprocess_image


def image_patch_generator(
    image_paths: List[str], 
    reference_path: str, 
    patch_size: int = 128,
    sigma: float = 5.0
):
    """
    Generator that loads images ONE AT A TIME and yields stylized patches.
    
    This is MEMORY EFFICIENT - only one image in RAM at a time!
    
    Args:
        image_paths: List of image file paths
        reference_path: Path to reference image for stylization
        patch_size: Size of patches to extract
        sigma: Sigma parameter for GW-FS
        
    Yields:
        Stylized patches normalized to [0, 1]
    """
    # Load reference image ONCE (stays in memory throughout)
    reference_img = load_and_preprocess_image(reference_path)
    reference_resized = cv2.resize(reference_img, (patch_size, patch_size))
    
    # Create stylizer
    gw_fs = GaussianWeightedFourierStylization(sigma=sigma)
    
    # Loop through image PATHS (not loaded images!)
    for img_path in image_paths:
        try:
            # Load ONE image into memory
            img = load_and_preprocess_image(img_path)
            
            # Extract patches from this ONE image
            h, w = img.shape[:2]
            for i in range(0, h - patch_size + 1, patch_size):
                for j in range(0, w - patch_size + 1, patch_size):
                    patch = img[i:i+patch_size, j:j+patch_size]
                    
                    # Stylize patch
                    stylized = gw_fs.stylize(patch, reference_resized)
                    
                    # Normalize to [0, 1]
                    stylized_norm = stylized.astype(np.float32) / 255.0
                    
                    # YIELD this patch (pause here, give patch to caller)
                    yield stylized_norm
                    
            # After yielding all patches from this image,
            # the image is automatically deleted from memory
            # Loop continues to load NEXT image
                    
        except Exception as e:
            print(f"  ⚠️  Error processing {img_path}: {e}, skipping...")
            continue


def get_image_paths(
    normal_folder: str = "./data/normal",
    abnormal_folder: str = "./data/abnormal",
    reference_image_path: Optional[str] = None,
    max_images: Optional[int] = None
) -> Tuple[List[str], str, str]:
    """
    Get image FILE PATHS instead of loading images.
    
    MEMORY EFFICIENT - only stores file paths (strings), not image data!
    
    Args:
        normal_folder: Path to folder with normal baggage scans
        abnormal_folder: Path to folder with abnormal scans
        reference_image_path: Optional path to specific reference image
        max_images: Optional limit on number of images
    
    Returns:
        Tuple of (normal_image_paths, test_image_path, reference_image_path)
        
    Raises:
        FileNotFoundError: If folders don't exist or contain no images
    """
    print("=" * 70)
    print("LOADING IMAGE PATHS (Memory Efficient Mode)")
    print("=" * 70)
    print()
    print(f"  Normal folder: {normal_folder}")
    print(f"  Abnormal folder: {abnormal_folder}")
    if max_images:
        print(f"  Max images: {max_images}")
    print()
    
    # Find normal image paths
    normal_files = find_images(normal_folder)
    
    if len(normal_files) == 0:
        raise FileNotFoundError(f"❌ No images found in {normal_folder}")
    
    # Limit if requested
    if max_images:
        normal_files = normal_files[:max_images]
    
    print(f"✓ Found {len(normal_files)} normal image paths")
    
    # Find abnormal image paths
    abnormal_files = find_images(abnormal_folder)
    
    if len(abnormal_files) == 0:
        raise FileNotFoundError(f"❌ No images found in {abnormal_folder}")
    
    test_img_path = abnormal_files[0]
    print(f"✓ Found test image: {test_img_path.split('/')[-1]}")
    
    if len(abnormal_files) > 1:
        print(f"  Note: {len(abnormal_files)} abnormal images found, using first one")
    
    # Set reference image path
    if reference_image_path is not None:
        ref_path = reference_image_path
        print(f"✓ Using reference: {ref_path.split('/')[-1]}")
    else:
        ref_path = normal_files[0]
        print(f"✓ Using first normal image as reference")
    
    print()
    print("=" * 70)
    print(f"✓ PATHS LOADED (NOT images - memory efficient!)")
    print(f"  - {len(normal_files)} training image paths")
    print(f"  - 1 test image path")
    print(f"  - 1 reference image path")
    print(f"  Memory usage: ~{len(normal_files) * 0.001:.1f} MB (just file paths!)")
    print("=" * 70)
    print()
    
    return normal_files, test_img_path, ref_path
