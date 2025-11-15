import cv2
import numpy as np
import os
from pathlib import Path
import argparse
from typing import Tuple, Optional, List
import json

class TeaLeafCropper:
    def __init__(self, output_size: Tuple[int, int] = (512, 512)):
        """
        Initialize the Tea Leaf Cropper for both healthy and diseased tea leaves
        
        Args:
            output_size: Target output size for cropped images (width, height)
        """
        self.output_size = output_size
        self.stats = {
            'processed': 0,
            'successful': 0,
            'failed': 0,
            'landscape': 0,
            'portrait': 0,
            'square': 0,
            'healthy_detected': 0,
            'diseased_detected': 0
        }
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for better leaf detection"""
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        
        # Enhance contrast
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
    def detect_leaf_mask(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect tea leaf using multiple approaches including healthy and diseased leaves
        
        Args:
            image: Input BGR image
            
        Returns:
            Binary mask of the detected leaf or None if not found
        """
        enhanced = self.preprocess_image(image)
        
        # Convert to different color spaces
        hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        
        masks = []
        
        # 1. HEALTHY GREEN LEAVES
        green_ranges_hsv = [
            ([35, 40, 40], [85, 255, 255]),    # Bright green
            ([25, 25, 25], [95, 255, 255]),    # Wide green range
            ([40, 30, 30], [80, 255, 200])     # Medium green
        ]
        
        for lower, upper in green_ranges_hsv:
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            masks.append(mask)
        
        # 2. DISEASED LEAVES - BROWN/RED/YELLOW
        diseased_ranges_hsv = [
            ([8, 50, 50], [25, 255, 255]),     # Brown/orange leaves
            ([0, 50, 50], [8, 255, 255]),      # Red diseased leaves
            ([25, 30, 50], [35, 255, 255]),    # Yellow diseased leaves
            ([10, 40, 40], [20, 255, 200]),    # Light brown
            ([0, 30, 30], [15, 255, 180])      # Dark red/maroon
        ]
        
        for lower, upper in diseased_ranges_hsv:
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            masks.append(mask)
        
        # 3. SATURATION-BASED DETECTION (diseased leaves often have lower saturation)
        # Detect objects with medium to high saturation (excludes pure background)
        s_channel = hsv[:,:,1]
        v_channel = hsv[:,:,2]
        sat_mask = cv2.inRange(s_channel, 30, 255)  # Any object with some color
        val_mask = cv2.inRange(v_channel, 40, 240)  # Exclude very dark/bright areas
        color_mask = cv2.bitwise_and(sat_mask, val_mask)
        masks.append(color_mask)
        
        # 4. EDGE-BASED DETECTION for leaf structure/veins
        # Use multiple edge detection methods
        edges_canny = cv2.Canny(gray, 30, 100)
        
        # Sobel edges for different orientations
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_combined = np.sqrt(sobelx**2 + sobely**2)
        sobel_edges = np.uint8(sobel_combined > 50)
        
        # Dilate edges to create regions
        kernel_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges_dilated = cv2.dilate(edges_canny, kernel_edge, iterations=2)
        sobel_dilated = cv2.dilate(sobel_edges * 255, kernel_edge, iterations=2)
        
        masks.extend([edges_dilated, sobel_dilated])
        
        # 5. TEXTURE-BASED DETECTION using Local Binary Patterns concept
        # Detect areas with leaf-like texture patterns
        texture_mask = self.detect_leaf_texture(gray)
        if texture_mask is not None:
            masks.append(texture_mask)
        
        # 6. BACKGROUND SUBTRACTION
        # Assume background is more uniform, leaf has more variation
        background_mask = self.detect_non_uniform_regions(enhanced)
        if background_mask is not None:
            masks.append(background_mask)
        
        # Combine all masks
        combined_mask = np.zeros_like(masks[0])
        for mask in masks:
            combined_mask = cv2.bitwise_or(combined_mask, mask)
        
        # Morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
        # Remove very small regions
        combined_mask = cv2.medianBlur(combined_mask, 5)
        
        # Fill holes in the mask
        kernel_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel_fill)
        
        return combined_mask
    
    def detect_leaf_texture(self, gray: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect leaf-like textures using variance-based approach
        """
        try:
            # Calculate local variance (leaves have texture, backgrounds are uniform)
            kernel_size = 9
            kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
            
            # Local mean
            mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
            
            # Local variance
            sqr_mean = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel)
            variance = sqr_mean - mean**2
            
            # Normalize variance
            variance_norm = cv2.normalize(variance, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            
            # Threshold to get textured regions
            _, texture_mask = cv2.threshold(variance_norm, 30, 255, cv2.THRESH_BINARY)
            
            return texture_mask
        except:
            return None
    
    def detect_non_uniform_regions(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect regions with color variation (likely to be leaves vs uniform background)
        """
        try:
            # Convert to LAB for better color analysis
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            
            masks = []
            for i in range(3):  # L, A, B channels
                channel = lab[:,:,i]
                
                # Calculate local standard deviation
                kernel = np.ones((15, 15), np.float32) / 225
                mean = cv2.filter2D(channel.astype(np.float32), -1, kernel)
                sqr_mean = cv2.filter2D((channel.astype(np.float32))**2, -1, kernel)
                std = np.sqrt(sqr_mean - mean**2)
                
                # Normalize and threshold
                std_norm = cv2.normalize(std, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                _, mask = cv2.threshold(std_norm, 25, 255, cv2.THRESH_BINARY)
                masks.append(mask)
            
            # Combine channel masks
            combined = np.zeros_like(masks[0])
            for mask in masks:
                combined = cv2.bitwise_or(combined, mask)
            
            return combined
        except:
            return None
    
    def find_largest_contour(self, mask: np.ndarray) -> Optional[np.ndarray]:
        """Find the largest contour that looks like a leaf"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Filter contours by multiple criteria
        min_area = mask.shape[0] * mask.shape[1] * 0.005  # At least 0.5% of image
        max_area = mask.shape[0] * mask.shape[1] * 0.8    # At most 80% of image
        
        valid_contours = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Check area constraints
            if area < min_area or area > max_area:
                continue
            
            # Check aspect ratio (leaves are not extremely thin or wide)
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h > 0 else 0
            
            if aspect_ratio < 0.1 or aspect_ratio > 10:  # Exclude very thin objects
                continue
            
            # Check solidity (leaf-like shape vs random blob)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = area / hull_area
                if solidity < 0.3:  # Too irregular, likely noise
                    continue
            
            # Check perimeter to area ratio (leaves have reasonable complexity)
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                if circularity > 0.95:  # Too circular, likely not a leaf
                    continue
            
            valid_contours.append(contour)
        
        if not valid_contours:
            return None
        
        # Return the largest valid contour
        largest_contour = max(valid_contours, key=cv2.contourArea)
        return largest_contour
    
    def get_optimal_crop_box(self, contour: np.ndarray, image_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        # ... (Bounding box and padding logic remains the same)
        x, y, w, h = cv2.boundingRect(contour)
        padding = 0.1 
        pad_w = int(w * padding)
        pad_h = int(h * padding)
    
        x = max(0, x - pad_w)
        y = max(0, y - pad_h)
        w = min(image_shape[1] - x, w + 2 * pad_w)
        h = min(image_shape[0] - y, h + 2 * pad_h)
    
        # ----------------------------------------------------
        # NEW LOGIC: Force the crop box to be a square
        # ----------------------------------------------------
        crop_size = max(w, h)
    
        # Center the square crop box on the center of the leaf
        center_x = x + w // 2
        center_y = y + h // 2
    
        half_size = crop_size // 2
        x = max(0, center_x - half_size)
        y = max(0, center_y - half_size)
    
        # Ensure crop box doesn't exceed image boundaries
        if x + crop_size > image_shape[1]:
            x = image_shape[1] - crop_size
        if y + crop_size > image_shape[0]:
            y = image_shape[0] - crop_size
    
        # Final checks (make sure no negative coords and size fits in image)
        x = max(0, x)
        y = max(0, y)
        crop_size = min(crop_size, image_shape[1] - x, image_shape[0] - y)
    
        # Update statistics based on original aspect ratio (for reporting only)
        # The actual crop is forced to be square: crop_size x crop_size
        current_aspect_ratio = w / h
        if current_aspect_ratio > 1.2:
            self.stats['landscape'] += 1
        elif current_aspect_ratio < 0.8:
            self.stats['portrait'] += 1
        else:
            self.stats['square'] += 1

        # Return a square box
        return x, y, crop_size, crop_size
    
    def crop_and_resize(self, image: np.ndarray, crop_box: Tuple[int, int, int, int]) -> np.ndarray:
        """Crop the image and resize to target dimensions"""
        x, y, w, h = crop_box
        cropped = image[y:y+h, x:x+w]
        
        # Resize to target size while maintaining aspect ratio
        resized = cv2.resize(cropped, self.output_size, interpolation=cv2.INTER_LANCZOS4)
        
        return resized
    
    def process_image(self, input_path: str, output_path: str, debug: bool = False) -> bool:
        """
        Process a single image
        
        Args:
            input_path: Path to input image
            output_path: Path to save processed image
            debug: Save debug images showing detection process
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Read image
            image = cv2.imread(input_path)
            if image is None:
                print(f"Could not read image: {input_path}")
                return False
            
            # Detect leaf mask
            mask = self.detect_leaf_mask(image)
            if mask is None:
                print(f"Could not detect leaf in: {input_path}")
                return False
            
            # Find largest contour (leaf)
            contour = self.find_largest_contour(mask)
            if contour is None:
                print(f"No valid leaf contour found in: {input_path}")
                return False
            
            # Get optimal crop box
            crop_box = self.get_optimal_crop_box(contour, image.shape[:2])
            
            # Crop and resize
            result = self.crop_and_resize(image, crop_box)
            
            # Save result
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, result)
            
            # Save debug images if requested
            if debug:
                debug_dir = os.path.join(os.path.dirname(output_path), 'debug')
                os.makedirs(debug_dir, exist_ok=True)
                
                base_name = os.path.splitext(os.path.basename(input_path))[0]
                
                # Save mask
                cv2.imwrite(os.path.join(debug_dir, f"{base_name}_mask.jpg"), mask)
                
                # Save image with contour
                contour_img = image.copy()
                cv2.drawContours(contour_img, [contour], -1, (0, 255, 0), 2)
                x, y, w, h = crop_box
                cv2.rectangle(contour_img, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.imwrite(os.path.join(debug_dir, f"{base_name}_detection.jpg"), contour_img)
            
            return True
            
        except Exception as e:
            print(f"Error processing {input_path}: {str(e)}")
            return False
    
    def process_dataset(self, input_dir: str, output_dir: str, debug: bool = False) -> None:
        """
        Process an entire dataset of tea leaf images
        
        Args:
            input_dir: Directory containing input images
            output_dir: Directory to save processed images
            debug: Save debug images
        """
        # Supported image extensions
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        # Find all image files
        input_path = Path(input_dir)
        image_files = []
        
        for ext in extensions:
            image_files.extend(input_path.rglob(f'*{ext}'))
            image_files.extend(input_path.rglob(f'*{ext.upper()}'))
        
        print(f"Found {len(image_files)} images to process")
        
        # Process each image
        for img_file in image_files:
            self.stats['processed'] += 1
            
            # Create relative path for output
            rel_path = img_file.relative_to(input_path)
            output_path = os.path.join(output_dir, rel_path)
            
            # Change extension to .jpg for consistency
            output_path = os.path.splitext(output_path)[0] + '.jpg'
            
            print(f"Processing {self.stats['processed']}/{len(image_files)}: {img_file.name}")
            
            if self.process_image(str(img_file), output_path, debug):
                self.stats['successful'] += 1
            else:
                self.stats['failed'] += 1
        
        # Print statistics
        self.print_stats()
        
        # Save processing report
        self.save_report(output_dir)
    
    def print_stats(self) -> None:
        """Print processing statistics"""
        print("\n" + "="*50)
        print("PROCESSING STATISTICS")
        print("="*50)
        print(f"Total processed: {self.stats['processed']}")
        print(f"Successful: {self.stats['successful']}")
        print(f"Failed: {self.stats['failed']}")
        print(f"Success rate: {self.stats['successful']/max(1, self.stats['processed'])*100:.1f}%")
        print(f"\nLeaf type detection:")
        print(f"Healthy leaves: {self.stats['healthy_detected']}")
        print(f"Diseased leaves: {self.stats['diseased_detected']}")
        print(f"\nCrop type distribution:")
        print(f"Landscape (16:9): {self.stats['landscape']}")
        print(f"Portrait (9:16): {self.stats['portrait']}")
        print(f"Square: {self.stats['square']}")
    
    def save_report(self, output_dir: str) -> None:
        """Save processing report as JSON"""
        report_path = os.path.join(output_dir, 'processing_report.json')
        with open(report_path, 'w') as f:
            json.dump(self.stats, f, indent=2)
        print(f"\nProcessing report saved to: {report_path}")


def main():
    # Pre-configured paths for your specific directories
    input_dir = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset4"
    output_dir = r"D:\Research\4 Preprocessed\Output_Cropped3"
    
    # Default settings
    output_size = (512, 512)
    debug_mode = True
    
    print("="*60)
    print("TEA LEAF AUTO-CROPPER")
    print("="*60)
    print(f"Input Directory: {input_dir}")
    print(f"Output Directory: {output_dir}")
    print(f"Output Size: {output_size}")
    print(f"Debug Mode: {debug_mode}")
    print("="*60)
    
    # Check if input directory exists
    if not os.path.exists(input_dir):
        print(f"ERROR: Input directory does not exist: {input_dir}")
        print("Please make sure the path is correct and the directory exists.")
        return
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create cropper instance
    cropper = TeaLeafCropper(output_size=output_size)
    
    print(f"Starting processing...")
    
    # Process dataset
    cropper.process_dataset(input_dir, output_dir, debug_mode)
    
    print("\nProcessing completed!")
    print(f"Check results in: {output_dir}")
    if debug_mode:
        print(f"Debug images saved in: {os.path.join(output_dir, 'debug')}")


if __name__ == "__main__":
    main()


# Alternative: Command line usage with argument parser
def main_with_args():
    parser = argparse.ArgumentParser(description='Tea Leaf Auto-Cropping Tool')
    parser.add_argument('input_dir', nargs='?', 
                       default=r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset4",
                       help='Input directory containing tea leaf images')
    parser.add_argument('output_dir', nargs='?',
                       default=r"D:\Research\4 Preprocessed\Output_Cropped3", 
                       help='Output directory for processed images')
    parser.add_argument('--size', nargs=2, type=int, default=[512, 512], 
                       help='Output image size (width height)')
    parser.add_argument('--debug', action='store_true', 
                       help='Save debug images showing detection process')
    
    args = parser.parse_args()
    
    # Create cropper instance
    cropper = TeaLeafCropper(output_size=tuple(args.size))
    
    # Process dataset
    cropper.process_dataset(args.input_dir, args.output_dir, args.debug)

# To use command line version, uncomment the following line and comment out the main() call above:
# if __name__ == "__main__": main_with_args()





















































# import cv2
# import numpy as np
# import os
# from pathlib import Path
# import argparse
# from typing import Tuple, Optional, List
# import json

# class TeaLeafCropper:
#     def __init__(self, output_size: Tuple[int, int] = (512, 512)):
#         """
#         Initialize the Tea Leaf Cropper for both healthy and diseased tea leaves
        
#         Args:
#             output_size: Target output size for cropped images (width, height)
#         """
#         self.output_size = output_size
#         self.stats = {
#             'processed': 0,
#             'successful': 0,
#             'failed': 0,
#             'landscape': 0,
#             'portrait': 0,
#             'square': 0,
#             'healthy_detected': 0,
#             'diseased_detected': 0
#         }
    
#     def preprocess_image(self, image: np.ndarray) -> np.ndarray:
#         """Preprocess image for better leaf detection"""
#         # Apply Gaussian blur to reduce noise
#         blurred = cv2.GaussianBlur(image, (5, 5), 0)
        
#         # Enhance contrast
#         lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
#         l, a, b = cv2.split(lab)
#         clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
#         l = clahe.apply(l)
#         enhanced = cv2.merge([l, a, b])
#         enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
#         return enhanced
    
#     def detect_leaf_mask(self, image: np.ndarray) -> Optional[np.ndarray]:
#         """
#         Detect tea leaf using multiple approaches including healthy and diseased leaves
        
#         Args:
#             image: Input BGR image
            
#         Returns:
#             Binary mask of the detected leaf or None if not found
#         """
#         enhanced = self.preprocess_image(image)
        
#         # Convert to different color spaces
#         hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
#         lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
#         gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        
#         masks = []
        
#         # 1. HEALTHY GREEN LEAVES
#         green_ranges_hsv = [
#             ([35, 40, 40], [85, 255, 255]),    # Bright green
#             ([25, 25, 25], [95, 255, 255]),    # Wide green range
#             ([40, 30, 30], [80, 255, 200])     # Medium green
#         ]
        
#         for lower, upper in green_ranges_hsv:
#             mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
#             masks.append(mask)
        
#         # 2. DISEASED LEAVES - BROWN/RED/YELLOW
#         diseased_ranges_hsv = [
#             ([8, 50, 50], [25, 255, 255]),     # Brown/orange leaves
#             ([0, 50, 50], [8, 255, 255]),      # Red diseased leaves
#             ([25, 30, 50], [35, 255, 255]),    # Yellow diseased leaves
#             ([10, 40, 40], [20, 255, 200]),    # Light brown
#             ([0, 30, 30], [15, 255, 180])      # Dark red/maroon
#         ]
        
#         for lower, upper in diseased_ranges_hsv:
#             mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
#             masks.append(mask)
        
#         # 3. SATURATION-BASED DETECTION (diseased leaves often have lower saturation)
#         # Detect objects with medium to high saturation (excludes pure background)
#         s_channel = hsv[:,:,1]
#         v_channel = hsv[:,:,2]
#         sat_mask = cv2.inRange(s_channel, 30, 255)  # Any object with some color
#         val_mask = cv2.inRange(v_channel, 40, 240)  # Exclude very dark/bright areas
#         color_mask = cv2.bitwise_and(sat_mask, val_mask)
#         masks.append(color_mask)
        
#         # 4. EDGE-BASED DETECTION for leaf structure/veins
#         # Use multiple edge detection methods
#         edges_canny = cv2.Canny(gray, 30, 100)
        
#         # Sobel edges for different orientations
#         sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
#         sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
#         sobel_combined = np.sqrt(sobelx**2 + sobely**2)
#         sobel_edges = np.uint8(sobel_combined > 50)
        
#         # Dilate edges to create regions
#         kernel_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
#         edges_dilated = cv2.dilate(edges_canny, kernel_edge, iterations=2)
#         sobel_dilated = cv2.dilate(sobel_edges * 255, kernel_edge, iterations=2)
        
#         masks.extend([edges_dilated, sobel_dilated])
        
#         # 5. TEXTURE-BASED DETECTION using Local Binary Patterns concept
#         # Detect areas with leaf-like texture patterns
#         texture_mask = self.detect_leaf_texture(gray)
#         if texture_mask is not None:
#             masks.append(texture_mask)
        
#         # 6. BACKGROUND SUBTRACTION
#         # Assume background is more uniform, leaf has more variation
#         background_mask = self.detect_non_uniform_regions(enhanced)
#         if background_mask is not None:
#             masks.append(background_mask)
        
#         # Combine all masks
#         combined_mask = np.zeros_like(masks[0])
#         for mask in masks:
#             combined_mask = cv2.bitwise_or(combined_mask, mask)
        
#         # Morphological operations to clean up the mask
#         kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
#         combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
#         combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
#         # Remove very small regions
#         combined_mask = cv2.medianBlur(combined_mask, 5)
        
#         # Fill holes in the mask
#         kernel_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
#         combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel_fill)
        
#         return combined_mask
    
#     def detect_leaf_texture(self, gray: np.ndarray) -> Optional[np.ndarray]:
#         """
#         Detect leaf-like textures using variance-based approach
#         """
#         try:
#             # Calculate local variance (leaves have texture, backgrounds are uniform)
#             kernel_size = 9
#             kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
            
#             # Local mean
#             mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
            
#             # Local variance
#             sqr_mean = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel)
#             variance = sqr_mean - mean**2
            
#             # Normalize variance
#             variance_norm = cv2.normalize(variance, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            
#             # Threshold to get textured regions
#             _, texture_mask = cv2.threshold(variance_norm, 30, 255, cv2.THRESH_BINARY)
            
#             return texture_mask
#         except:
#             return None
    
#     def detect_non_uniform_regions(self, image: np.ndarray) -> Optional[np.ndarray]:
#         """
#         Detect regions with color variation (likely to be leaves vs uniform background)
#         """
#         try:
#             # Convert to LAB for better color analysis
#             lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            
#             masks = []
#             for i in range(3):  # L, A, B channels
#                 channel = lab[:,:,i]
                
#                 # Calculate local standard deviation
#                 kernel = np.ones((15, 15), np.float32) / 225
#                 mean = cv2.filter2D(channel.astype(np.float32), -1, kernel)
#                 sqr_mean = cv2.filter2D((channel.astype(np.float32))**2, -1, kernel)
#                 std = np.sqrt(sqr_mean - mean**2)
                
#                 # Normalize and threshold
#                 std_norm = cv2.normalize(std, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
#                 _, mask = cv2.threshold(std_norm, 25, 255, cv2.THRESH_BINARY)
#                 masks.append(mask)
            
#             # Combine channel masks
#             combined = np.zeros_like(masks[0])
#             for mask in masks:
#                 combined = cv2.bitwise_or(combined, mask)
            
#             return combined
#         except:
#             return None
    
#     def find_largest_contour(self, mask: np.ndarray) -> Optional[np.ndarray]:
#         """Find the largest contour that looks like a leaf"""
#         contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
#         if not contours:
#             return None
        
#         # Filter contours by multiple criteria
#         min_area = mask.shape[0] * mask.shape[1] * 0.005  # At least 0.5% of image
#         max_area = mask.shape[0] * mask.shape[1] * 0.8    # At most 80% of image
        
#         valid_contours = []
        
#         for contour in contours:
#             area = cv2.contourArea(contour)
            
#             # Check area constraints
#             if area < min_area or area > max_area:
#                 continue
            
#             # Check aspect ratio (leaves are not extremely thin or wide)
#             x, y, w, h = cv2.boundingRect(contour)
#             aspect_ratio = w / h if h > 0 else 0
            
#             if aspect_ratio < 0.1 or aspect_ratio > 10:  # Exclude very thin objects
#                 continue
            
#             # Check solidity (leaf-like shape vs random blob)
#             hull = cv2.convexHull(contour)
#             hull_area = cv2.contourArea(hull)
#             if hull_area > 0:
#                 solidity = area / hull_area
#                 if solidity < 0.3:  # Too irregular, likely noise
#                     continue
            
#             # Check perimeter to area ratio (leaves have reasonable complexity)
#             perimeter = cv2.arcLength(contour, True)
#             if perimeter > 0:
#                 circularity = 4 * np.pi * area / (perimeter * perimeter)
#                 if circularity > 0.95:  # Too circular, likely not a leaf
#                     continue
            
#             valid_contours.append(contour)
        
#         if not valid_contours:
#             return None
        
#         # Return the largest valid contour
#         largest_contour = max(valid_contours, key=cv2.contourArea)
#         return largest_contour
    
#     def get_optimal_crop_box(self, contour: np.ndarray, image_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
#         """
#         Calculate optimal crop box based on leaf contour and desired aspect ratio
        
#         Args:
#             contour: Detected leaf contour
#             image_shape: Original image shape (height, width)
            
#         Returns:
#             Crop box coordinates (x, y, width, height)
#         """
#         # Get bounding rectangle
#         x, y, w, h = cv2.boundingRect(contour)
        
#         # Add padding around the leaf
#         padding = 0.1  # 10% padding
#         pad_w = int(w * padding)
#         pad_h = int(h * padding)
        
#         # Expand bounding box with padding
#         x = max(0, x - pad_w)
#         y = max(0, y - pad_h)
#         w = min(image_shape[1] - x, w + 2 * pad_w)
#         h = min(image_shape[0] - y, h + 2 * pad_h)
        
#         # Determine if leaf is more landscape or portrait oriented
#         aspect_ratio = w / h
        
#         if aspect_ratio > 1.2:  # Landscape leaf
#             # Target 16:9 ratio
#             target_ratio = 16 / 9
#             if aspect_ratio > target_ratio:
#                 # Too wide, adjust height
#                 new_h = int(w / target_ratio)
#                 y_adjust = (new_h - h) // 2
#                 y = max(0, y - y_adjust)
#                 h = min(image_shape[0] - y, new_h)
#             else:
#                 # Too tall, adjust width
#                 new_w = int(h * target_ratio)
#                 x_adjust = (new_w - w) // 2
#                 x = max(0, x - x_adjust)
#                 w = min(image_shape[1] - x, new_w)
#             self.stats['landscape'] += 1
            
#         elif aspect_ratio < 0.8:  # Portrait leaf
#             # Target 9:16 ratio
#             target_ratio = 9 / 16
#             if aspect_ratio < target_ratio:
#                 # Too tall, adjust width
#                 new_w = int(h * target_ratio)
#                 x_adjust = (new_w - w) // 2
#                 x = max(0, x - x_adjust)
#                 w = min(image_shape[1] - x, new_w)
#             else:
#                 # Too wide, adjust height
#                 new_h = int(w / target_ratio)
#                 y_adjust = (new_h - h) // 2
#                 y = max(0, y - y_adjust)
#                 h = min(image_shape[0] - y, new_h)
#             self.stats['portrait'] += 1
            
#         else:  # Square-ish leaf
#             # Make it square
#             size = max(w, h)
#             x_adjust = (size - w) // 2
#             y_adjust = (size - h) // 2
#             x = max(0, x - x_adjust)
#             y = max(0, y - y_adjust)
#             w = min(image_shape[1] - x, size)
#             h = min(image_shape[0] - y, size)
#             self.stats['square'] += 1
        
#         return x, y, w, h
    
#     def crop_and_resize(self, image: np.ndarray, crop_box: Tuple[int, int, int, int]) -> np.ndarray:
#         """Crop the image and resize to target dimensions"""
#         x, y, w, h = crop_box
#         cropped = image[y:y+h, x:x+w]
        
#         # Resize to target size while maintaining aspect ratio
#         resized = cv2.resize(cropped, self.output_size, interpolation=cv2.INTER_LANCZOS4)
        
#         return resized
    
#     def process_image(self, input_path: str, output_path: str, debug: bool = False) -> bool:
#         """
#         Process a single image
        
#         Args:
#             input_path: Path to input image
#             output_path: Path to save processed image
#             debug: Save debug images showing detection process
            
#         Returns:
#             True if successful, False otherwise
#         """
#         try:
#             # Read image
#             image = cv2.imread(input_path)
#             if image is None:
#                 print(f"Could not read image: {input_path}")
#                 return False
            
#             # Detect leaf mask
#             mask = self.detect_leaf_mask(image)
#             if mask is None:
#                 print(f"Could not detect leaf in: {input_path}")
#                 return False
            
#             # Find largest contour (leaf)
#             contour = self.find_largest_contour(mask)
#             if contour is None:
#                 print(f"No valid leaf contour found in: {input_path}")
#                 return False
            
#             # Get optimal crop box
#             crop_box = self.get_optimal_crop_box(contour, image.shape[:2])
            
#             # Crop and resize
#             result = self.crop_and_resize(image, crop_box)
            
#             # Save result
#             os.makedirs(os.path.dirname(output_path), exist_ok=True)
#             cv2.imwrite(output_path, result)
            
#             # Save debug images if requested
#             if debug:
#                 debug_dir = os.path.join(os.path.dirname(output_path), 'debug')
#                 os.makedirs(debug_dir, exist_ok=True)
                
#                 base_name = os.path.splitext(os.path.basename(input_path))[0]
                
#                 # Save mask
#                 cv2.imwrite(os.path.join(debug_dir, f"{base_name}_mask.jpg"), mask)
                
#                 # Save image with contour
#                 contour_img = image.copy()
#                 cv2.drawContours(contour_img, [contour], -1, (0, 255, 0), 2)
#                 x, y, w, h = crop_box
#                 cv2.rectangle(contour_img, (x, y), (x+w, y+h), (255, 0, 0), 2)
#                 cv2.imwrite(os.path.join(debug_dir, f"{base_name}_detection.jpg"), contour_img)
            
#             return True
            
#         except Exception as e:
#             print(f"Error processing {input_path}: {str(e)}")
#             return False
    
#     def process_dataset(self, input_dir: str, output_dir: str, debug: bool = False) -> None:
#         """
#         Process an entire dataset of tea leaf images
        
#         Args:
#             input_dir: Directory containing input images
#             output_dir: Directory to save processed images
#             debug: Save debug images
#         """
#         # Supported image extensions
#         extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
#         # Find all image files
#         input_path = Path(input_dir)
#         image_files = []
        
#         for ext in extensions:
#             image_files.extend(input_path.rglob(f'*{ext}'))
#             image_files.extend(input_path.rglob(f'*{ext.upper()}'))
        
#         print(f"Found {len(image_files)} images to process")
        
#         # Process each image
#         for img_file in image_files:
#             self.stats['processed'] += 1
            
#             # Create relative path for output
#             rel_path = img_file.relative_to(input_path)
#             output_path = os.path.join(output_dir, rel_path)
            
#             # Change extension to .jpg for consistency
#             output_path = os.path.splitext(output_path)[0] + '.jpg'
            
#             print(f"Processing {self.stats['processed']}/{len(image_files)}: {img_file.name}")
            
#             if self.process_image(str(img_file), output_path, debug):
#                 self.stats['successful'] += 1
#             else:
#                 self.stats['failed'] += 1
        
#         # Print statistics
#         self.print_stats()
        
#         # Save processing report
#         self.save_report(output_dir)
    
#     def print_stats(self) -> None:
#         """Print processing statistics"""
#         print("\n" + "="*50)
#         print("PROCESSING STATISTICS")
#         print("="*50)
#         print(f"Total processed: {self.stats['processed']}")
#         print(f"Successful: {self.stats['successful']}")
#         print(f"Failed: {self.stats['failed']}")
#         print(f"Success rate: {self.stats['successful']/max(1, self.stats['processed'])*100:.1f}%")
#         print(f"\nLeaf type detection:")
#         print(f"Healthy leaves: {self.stats['healthy_detected']}")
#         print(f"Diseased leaves: {self.stats['diseased_detected']}")
#         print(f"\nCrop type distribution:")
#         print(f"Landscape (16:9): {self.stats['landscape']}")
#         print(f"Portrait (9:16): {self.stats['portrait']}")
#         print(f"Square: {self.stats['square']}")
    
#     def save_report(self, output_dir: str) -> None:
#         """Save processing report as JSON"""
#         report_path = os.path.join(output_dir, 'processing_report.json')
#         with open(report_path, 'w') as f:
#             json.dump(self.stats, f, indent=2)
#         print(f"\nProcessing report saved to: {report_path}")


# def main():
#     # Pre-configured paths for your specific directories
#     input_dir = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset4"
#     output_dir = r"D:\Research\4 Preprocessed\Output_Cropped3"
    
#     # Default settings
#     output_size = (512, 512)
#     debug_mode = True
    
#     print("="*60)
#     print("TEA LEAF AUTO-CROPPER")
#     print("="*60)
#     print(f"Input Directory: {input_dir}")
#     print(f"Output Directory: {output_dir}")
#     print(f"Output Size: {output_size}")
#     print(f"Debug Mode: {debug_mode}")
#     print("="*60)
    
#     # Check if input directory exists
#     if not os.path.exists(input_dir):
#         print(f"ERROR: Input directory does not exist: {input_dir}")
#         print("Please make sure the path is correct and the directory exists.")
#         return
    
#     # Create output directory if it doesn't exist
#     os.makedirs(output_dir, exist_ok=True)
    
#     # Create cropper instance
#     cropper = TeaLeafCropper(output_size=output_size)
    
#     print(f"Starting processing...")
    
#     # Process dataset
#     cropper.process_dataset(input_dir, output_dir, debug_mode)
    
#     print("\nProcessing completed!")
#     print(f"Check results in: {output_dir}")
#     if debug_mode:
#         print(f"Debug images saved in: {os.path.join(output_dir, 'debug')}")


# if __name__ == "__main__":
#     main()


# # Alternative: Command line usage with argument parser
# def main_with_args():
#     parser = argparse.ArgumentParser(description='Tea Leaf Auto-Cropping Tool')
#     parser.add_argument('input_dir', nargs='?', 
#                        default=r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset4",
#                        help='Input directory containing tea leaf images')
#     parser.add_argument('output_dir', nargs='?',
#                        default=r"D:\Research\4 Preprocessed\Output_Cropped3", 
#                        help='Output directory for processed images')
#     parser.add_argument('--size', nargs=2, type=int, default=[512, 512], 
#                        help='Output image size (width height)')
#     parser.add_argument('--debug', action='store_true', 
#                        help='Save debug images showing detection process')
    
#     args = parser.parse_args()
    
#     # Create cropper instance
#     cropper = TeaLeafCropper(output_size=tuple(args.size))
    
#     # Process dataset
#     cropper.process_dataset(args.input_dir, args.output_dir, args.debug)

# # To use command line version, uncomment the following line and comment out the main() call above:
# # if __name__ == "__main__": main_with_args()