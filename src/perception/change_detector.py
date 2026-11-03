"""Change detection utilities."""

import imagehash
from PIL import Image
from typing import Tuple


class ChangeDetector:
    """Utilities for detecting visual changes in screen captures."""
    
    @staticmethod
    def compute_phash(image: Image.Image) -> str:
        """Compute perceptual hash."""
        return str(imagehash.phash(image))
    
    @staticmethod
    def compute_dhash(image: Image.Image) -> str:
        """Compute difference hash."""
        return str(imagehash.dhash(image))
    
    @staticmethod
    def compute_ahash(image: Image.Image) -> str:
        """Compute average hash."""
        return str(imagehash.average_hash(image))
    
    @staticmethod
    def hash_distance(hash1: str, hash2: str) -> int:
        """Calculate Hamming distance between two hashes."""
        h1 = imagehash.hex_to_hash(hash1)
        h2 = imagehash.hex_to_hash(hash2)
        return h1 - h2
    
    @staticmethod
    def has_significant_change(
        hash1: str,
        hash2: str,
        threshold: int = 5
    ) -> bool:
        """Check if there's a significant change between two frames."""
        distance = ChangeDetector.hash_distance(hash1, hash2)
        return distance > threshold
    
    @staticmethod
    def extract_region(
        image: Image.Image,
        x: int,
        y: int,
        size: int = 100
    ) -> Image.Image:
        """
        Extract a region around coordinates.
        
        Args:
            image: Source image
            x, y: Center coordinates
            size: Size of region to extract
            
        Returns:
            Cropped image region
        """
        half_size = size // 2
        left = max(0, x - half_size)
        top = max(0, y - half_size)
        right = min(image.width, x + half_size)
        bottom = min(image.height, y + half_size)
        
        return image.crop((left, top, right, bottom))
    
    @staticmethod
    def compare_regions(
        region1: Image.Image,
        region2: Image.Image,
        threshold: int = 8
    ) -> Tuple[bool, int]:
        """
        Compare two image regions.
        
        Returns:
            (regions_match, distance)
        """
        hash1 = ChangeDetector.compute_phash(region1)
        hash2 = ChangeDetector.compute_phash(region2)
        distance = ChangeDetector.hash_distance(hash1, hash2)
        
        return distance <= threshold, distance
