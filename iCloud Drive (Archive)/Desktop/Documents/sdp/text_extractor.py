"""
MedStrip AI - OCR Text Extraction Module
Supports two engines:
  • EasyOCR  — fast, lightweight, runs on CPU
  • Surya    — higher accuracy, model-based, lazy-loaded (surya-ocr >= 0.17)
"""

import cv2
import numpy as np
from image_processor import ImageProcessor


# ─────────────────────────────────────────────────────────────────────────────
#  EasyOCR extractor (original)
# ─────────────────────────────────────────────────────────────────────────────

class TextExtractor:
    """Extracts text from preprocessed medical strip images using EasyOCR."""

    def __init__(self, languages=['en']):
        import easyocr
        print("🔄 Loading EasyOCR model (this may take a moment on first run)...")
        self.reader = easyocr.Reader(languages, gpu=False)
        self.processor = ImageProcessor()
        print("✅ EasyOCR model loaded successfully!")

    def extract_raw(self, img):
        return self.reader.readtext(img)

    def extract_from_regions(self, img, regions):
        all_results = []
        for (x, y, w, h) in regions:
            region_img = img[y:y+h, x:x+w]
            if region_img.size > 0:
                results = self.reader.readtext(region_img)
                for (bbox, text, conf) in results:
                    adjusted_bbox = [[point[0] + x, point[1] + y] for point in bbox]
                    all_results.append((adjusted_bbox, text, conf))
        return all_results

    def process_image(self, img):
        steps = self.processor.full_pipeline(img)
        final_img = steps['final']
        text_regions = steps.get('text_regions', [])

        full_results = self.extract_raw(final_img)
        region_results = []
        if text_regions:
            region_results = self.extract_from_regions(final_img, text_regions)

        combined = self._merge_results(full_results, region_results)
        combined.sort(key=lambda x: x['confidence'], reverse=True)
        annotated = self._annotate_image(steps['original'].copy(), combined)

        return {
            'results': combined,
            'processing_steps': {
                'original':        self.processor.image_to_base64(steps['original']),
                'denoised':        self.processor.image_to_base64(steps['denoised']),
                'normalized':      self.processor.image_to_base64(steps['normalized']),
                'enhanced':        self.processor.image_to_base64(steps['contrast_enhanced']),
                'sharpened':       self.processor.image_to_base64(steps['sharpened']),
                'text_regions':    self.processor.image_to_base64(steps['annotated']),
                'final_annotated': self.processor.image_to_base64(annotated),
            },
            'extracted_text':     self._format_text(combined),
            'raw_fragments':      [r['text'] for r in combined],
            'num_text_regions':   len(text_regions),
            'num_text_fragments': len(combined),
            'engine': 'easyocr',
        }

    def _merge_results(self, full_results, region_results):
        seen_texts = set()
        merged = []
        for (bbox, text, conf) in full_results:
            text_clean = text.strip().lower()
            if text_clean and text_clean not in seen_texts and len(text_clean) >= 2:
                seen_texts.add(text_clean)
                merged.append({
                    'text': text.strip(),
                    'confidence': round(float(conf), 4),
                    'bbox': self._bbox_to_list(bbox),
                    'source': 'full_image',
                })
        for (bbox, text, conf) in region_results:
            text_clean = text.strip().lower()
            if text_clean and text_clean not in seen_texts and len(text_clean) >= 2:
                seen_texts.add(text_clean)
                merged.append({
                    'text': text.strip(),
                    'confidence': round(float(conf), 4),
                    'bbox': self._bbox_to_list(bbox),
                    'source': 'text_region',
                })
        return merged

    def _bbox_to_list(self, bbox):
        return [[int(p[0]), int(p[1])] for p in bbox]

    def _annotate_image(self, img, results):
        for result in results:
            bbox = result['bbox']
            text = result['text']
            conf = result['confidence']
            pts = np.array(bbox, dtype=np.int32)
            cv2.polylines(img, [pts], True, (0, 255, 0), 2)
            x, y = bbox[0]
            label = f"{text} ({conf:.0%})"
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x, y - text_h - 8), (x + text_w + 4, y - 2), (0, 255, 0), -1)
            cv2.putText(img, label, (x + 2, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        return img

    def _format_text(self, results):
        if not results:
            return "No text detected."
        lines = []
        for r in results:
            lbl = "🟢" if r['confidence'] > 0.7 else "🟡" if r['confidence'] > 0.4 else "🔴"
            lines.append(f"{lbl} {r['text']} (confidence: {r['confidence']:.0%})")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
#  Surya OCR extractor — surya-ocr >= 0.17 (Predictor API)
# ─────────────────────────────────────────────────────────────────────────────

class SuryaExtractor:
    """
    Extracts text from medical strip images using the Surya OCR engine (v0.17+).
    Uses DetectionPredictor + RecognitionPredictor with lazy model loading.
    """

    def __init__(self):
        self.processor = ImageProcessor()
        self._det_predictor = None
        self._rec_predictor = None
        print("✅ SuryaExtractor ready (models will load on first request).")

    def _load_models(self):
        if self._det_predictor is not None:
            return
        print("🔄 Loading Surya OCR models (first run — may take a minute)...")
        try:
            from surya.detection import DetectionPredictor
            from surya.recognition import RecognitionPredictor
            from surya.foundation import FoundationPredictor
        except ImportError:
            raise RuntimeError("surya-ocr is not installed. Run: pip install surya-ocr")
        self._det_predictor = DetectionPredictor()
        foundation = FoundationPredictor()
        self._rec_predictor = RecognitionPredictor(foundation)
        print("✅ Surya OCR models loaded!")

    def process_image(self, img):
        """Full pipeline: preprocess → Surya OCR → structured results."""
        from PIL import Image as PILImage

        self._load_models()

        steps = self.processor.full_pipeline(img)
        final_img = steps['final']

        # BGR → RGB PIL image for Surya
        rgb = cv2.cvtColor(final_img, cv2.COLOR_BGR2RGB)
        pil_img = PILImage.fromarray(rgb)

        # ── Downscale large images for speed ──────────────────────────────
        MAX_DIM = 2048
        orig_w, orig_h = pil_img.size
        scale = 1.0
        if max(orig_w, orig_h) > MAX_DIM:
            scale = MAX_DIM / max(orig_w, orig_h)
            new_w, new_h = int(orig_w * scale), int(orig_h * scale)
            pil_img = pil_img.resize((new_w, new_h), PILImage.LANCZOS)

        # Run recognition (math_mode=False speeds up medicine text)
        ocr_results = self._rec_predictor(
            images=[pil_img],
            det_predictor=self._det_predictor,
            math_mode=False,
        )

        combined = []
        seen_texts = set()

        if ocr_results:
            page = ocr_results[0]  # OCRResult
            for line in page.text_lines:
                text = (line.text or "").strip()
                text_clean = text.lower()
                if not text_clean or len(text_clean) < 2 or text_clean in seen_texts:
                    continue
                seen_texts.add(text_clean)

                conf = round(float(line.confidence) if line.confidence is not None else 0.9, 4)
                # line.polygon is a list of [x, y] coordinate pairs
                # Scale back to original dimensions if we downscaled
                if line.polygon:
                    bbox = [[int(p[0] / scale), int(p[1] / scale)] for p in line.polygon]
                else:
                    bbox = [[0, 0], [0, 0], [0, 0], [0, 0]]

                combined.append({
                    'text': text,
                    'confidence': conf,
                    'bbox': bbox,
                    'source': 'surya',
                })

        combined.sort(key=lambda x: x['confidence'], reverse=True)
        annotated = self._annotate_image(steps['original'].copy(), combined)

        return {
            'results': combined,
            'processing_steps': {
                'original':        self.processor.image_to_base64(steps['original']),
                'denoised':        self.processor.image_to_base64(steps['denoised']),
                'normalized':      self.processor.image_to_base64(steps['normalized']),
                'enhanced':        self.processor.image_to_base64(steps['contrast_enhanced']),
                'sharpened':       self.processor.image_to_base64(steps['sharpened']),
                'text_regions':    self.processor.image_to_base64(steps['annotated']),
                'final_annotated': self.processor.image_to_base64(annotated),
            },
            'extracted_text':     self._format_text(combined),
            'raw_fragments':      [r['text'] for r in combined],
            'num_text_regions':   len(combined),
            'num_text_fragments': len(combined),
            'engine': 'surya',
        }

    def _annotate_image(self, img, results):
        for result in results:
            bbox = result['bbox']
            text = result['text']
            conf = result['confidence']
            pts = np.array(bbox, dtype=np.int32)
            cv2.polylines(img, [pts], True, (0, 120, 255), 2)
            x, y = bbox[0]
            label = f"{text} ({conf:.0%})"
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x, y - text_h - 8), (x + text_w + 4, y - 2), (0, 120, 255), -1)
            cv2.putText(img, label, (x + 2, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return img

    def _format_text(self, results):
        if not results:
            return "No text detected."
        lines = []
        for r in results:
            lbl = "🟢" if r['confidence'] > 0.7 else "🟡" if r['confidence'] > 0.4 else "🔴"
            lines.append(f"{lbl} {r['text']} (confidence: {r['confidence']:.0%})")
        return "\n".join(lines)
