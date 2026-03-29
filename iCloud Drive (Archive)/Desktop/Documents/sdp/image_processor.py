"""
MedStrip AI - Image Preprocessing Module
Handles image normalization, noise removal, contrast enhancement,
and perspective correction for damaged/partial blister strips.
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance
import os
import io


class ImageProcessor:
    """Preprocesses medical strip images for optimal OCR text extraction."""

    def __init__(self, output_dir="processed", use_ai_enhance=False):
        self.output_dir = output_dir
        self.use_ai_enhance = use_ai_enhance
        os.makedirs(output_dir, exist_ok=True)

    def load_image(self, image_path):
        """Load image from file path."""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot load image from: {image_path}")
        return img

    def load_image_from_bytes(self, image_bytes):
        """Load image from bytes (for uploaded files)."""
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Cannot decode image from bytes")
        return img

    def ai_enhance(self, img):
        """Apply EDSR AI super-resolution to sharpen the image."""
        from ai_enhancer import enhance_image
        print("🤖 Running AI super-resolution enhancement...")
        enhanced = enhance_image(img)
        print("✅ AI enhancement complete.")
        return enhanced

    def resize_image(self, img, max_width=1200, max_height=800):
        """Resize image while maintaining aspect ratio."""
        h, w = img.shape[:2]
        if w > max_width or h > max_height:
            scale = min(max_width / w, max_height / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return img

    def normalize(self, img):
        """Normalize image brightness and contrast."""
        # Convert to LAB color space for better normalization
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)

        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l_channel)

        # Merge channels back
        merged = cv2.merge((cl, a, b))
        normalized = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        return normalized

    def remove_noise(self, img):
        """Remove noise using bilateral filter (preserves edges)."""
        # Bilateral filter preserves edges while removing noise
        denoised = cv2.bilateralFilter(img, 9, 75, 75)

        # Additional morphological cleaning
        kernel = np.ones((2, 2), np.uint8)
        denoised = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel)
        return denoised

    def enhance_contrast(self, img):
        """Enhance contrast for better text visibility."""
        # Convert to PIL for enhancement
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        # Enhance contrast
        contrast_enhancer = ImageEnhance.Contrast(pil_img)
        pil_img = contrast_enhancer.enhance(1.8)

        # Enhance sharpness
        sharpness_enhancer = ImageEnhance.Sharpness(pil_img)
        pil_img = sharpness_enhancer.enhance(2.0)

        # Enhance brightness slightly
        brightness_enhancer = ImageEnhance.Brightness(pil_img)
        pil_img = brightness_enhancer.enhance(1.2)

        # Convert back to OpenCV
        enhanced = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return enhanced

    def correct_perspective(self, img):
        """Attempt perspective correction for tilted images."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)

        # Detect lines using Hough transform
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100,
                                minLineLength=100, maxLineGap=10)

        if lines is not None and len(lines) > 0:
            # Calculate median angle of detected lines
            angles = []
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                angles.append(angle)

            median_angle = np.median(angles)

            # Only correct if angle is small (likely a slight tilt, not a feature)
            if abs(median_angle) < 15 and abs(median_angle) > 0.5:
                h, w = img.shape[:2]
                center = (w // 2, h // 2)
                rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
                corrected = cv2.warpAffine(img, rotation_matrix, (w, h),
                                           flags=cv2.INTER_CUBIC,
                                           borderMode=cv2.BORDER_REPLICATE)
                return corrected

        return img

    def binarize(self, img):
        """Convert to binary image for better text detection."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Adaptive thresholding works better for uneven lighting
        binary = cv2.adaptiveThreshold(gray, 255,
                                       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 31, 10)
        return binary

    def sharpen(self, img):
        """Apply sharpening filter to make text clearer."""
        kernel = np.array([[-1, -1, -1],
                           [-1,  9, -1],
                           [-1, -1, -1]])
        sharpened = cv2.filter2D(img, -1, kernel)
        return sharpened

    def detect_text_regions(self, img):
        """Detect potential text regions in the image using morphology."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Apply gradient
        gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT,
                                    np.ones((3, 3), np.uint8))

        # Binarize
        _, binary = cv2.threshold(gradient, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Dilate to connect text regions
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        dilated = cv2.dilate(binary, kernel, iterations=2)

        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        # Filter contours by area and aspect ratio
        text_regions = []
        h_img, w_img = img.shape[:2]
        min_area = (h_img * w_img) * 0.001  # Minimum 0.1% of image area

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            aspect_ratio = w / h if h > 0 else 0

            if area > min_area and aspect_ratio > 0.5:
                # Add padding around text region
                padding = 10
                x = max(0, x - padding)
                y = max(0, y - padding)
                w = min(w_img - x, w + 2 * padding)
                h = min(h_img - y, h + 2 * padding)
                text_regions.append((x, y, w, h))

        return text_regions

    def full_pipeline(self, img):
        """
        Run the complete preprocessing pipeline.
        Returns a dict with all intermediate and final images.
        """
        steps = {}

        # Step 0 (optional): AI Super-Resolution enhancement
        if self.use_ai_enhance:
            img = self.ai_enhance(img)

        # Step 1: Resize
        resized = self.resize_image(img.copy())
        steps['original'] = resized.copy()

        # Step 2: Perspective correction
        corrected = self.correct_perspective(resized)
        steps['perspective_corrected'] = corrected.copy()

        # Step 3: Noise removal
        denoised = self.remove_noise(corrected)
        steps['denoised'] = denoised.copy()

        # Step 4: Normalize
        normalized = self.normalize(denoised)
        steps['normalized'] = normalized.copy()

        # Step 5: Contrast enhancement
        enhanced = self.enhance_contrast(normalized)
        steps['contrast_enhanced'] = enhanced.copy()

        # Step 6: Sharpen
        sharpened = self.sharpen(enhanced)
        steps['sharpened'] = sharpened.copy()

        # Step 7: Text region detection
        text_regions = self.detect_text_regions(sharpened)
        steps['text_regions'] = text_regions

        # Draw text regions on image for visualization
        annotated = sharpened.copy()
        for (x, y, w, h) in text_regions:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
        steps['annotated'] = annotated

        # Final processed image for OCR
        steps['final'] = sharpened

        return steps

    def save_step(self, img, step_name, filename_prefix="strip"):
        """Save a processing step image."""
        path = os.path.join(self.output_dir, f"{filename_prefix}_{step_name}.jpg")
        cv2.imwrite(path, img)
        return path

    def image_to_base64(self, img):
        """Convert OpenCV image to base64 string for web display."""
        import base64
        _, buffer = cv2.imencode('.jpg', img)
        return base64.b64encode(buffer).decode('utf-8')
