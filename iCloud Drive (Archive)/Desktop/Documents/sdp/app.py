"""
MedStrip AI - Flask Web Application
Upload a medical strip image, extract text via EasyOCR or Surya OCR, then match
against the 230k+ Indian medicine database using a local TF-IDF + fuzzy engine.
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
import traceback

app = Flask(__name__)
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload
app.config['UPLOAD_FOLDER'] = 'uploads'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Lazy-loaded OCR extractors — keyed by (engine, use_ai_enhance)
_extractors = {}


def get_extractor(engine: str = 'easyocr', use_ai_enhance: bool = False):
    """Return a cached extractor for the given engine + enhance setting."""
    global _extractors
    key = f"{engine}_{'ai' if use_ai_enhance else 'std'}"
    if key not in _extractors:
        if engine == 'surya':
            from text_extractor import SuryaExtractor
            extractor = SuryaExtractor()
        else:
            from text_extractor import TextExtractor
            extractor = TextExtractor()
        # AI enhance only applies to EasyOCR
        extractor.processor.use_ai_enhance = use_ai_enhance if engine == 'easyocr' else False
        _extractors[key] = extractor
    return _extractors[key]


# Lazy-loaded tablet matcher
_matcher = None


def get_matcher():
    """Return the globally cached TabletMatcher (lazy-loaded)."""
    global _matcher
    if _matcher is None:
        from tablet_matcher import TabletMatcher
        _matcher = TabletMatcher()
        _matcher.load()
    return _matcher


ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _build_match_query(fragments: list) -> str:
    """
    Build a focused query string from OCR fragments for tablet matching.

    Strategy:
      1. Only keep fragments with confidence ≥ 0.35 (drop very noisy detections)
      2. Score each fragment by confidence × bounding-box area
         (large text = important drug name / dosage, small text = fine print junk)
      3. Sort best-scoring fragments first, take top 8
      4. Lightly deduplicate near-identical tokens
    """
    import re

    MIN_CONF = 0.35
    MAX_FRAGS = 8

    def bbox_area(bbox):
        if not bbox or len(bbox) < 2:
            return 1
        try:
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            return max(1, (max(xs) - min(xs)) * (max(ys) - min(ys)))
        except Exception:
            return 1

    scored = []
    for frag in fragments:
        conf = frag.get('confidence', 0)
        if conf < MIN_CONF:
            continue
        area = bbox_area(frag.get('bbox'))
        text = frag.get('text', '').strip()
        if not text or len(text) < 2:
            continue
        scored.append((conf * area, text))

    scored.sort(key=lambda x: x[0], reverse=True)

    seen_tokens = set()
    selected = []
    for _, text in scored[:MAX_FRAGS * 3]:
        norm = re.sub(r'[^a-z0-9]', '', text.lower())
        if norm and norm not in seen_tokens:
            seen_tokens.add(norm)
            selected.append(text)
        if len(selected) >= MAX_FRAGS:
            break

    return ' '.join(selected) if selected else ' '.join(f.get('text', '') for f in fragments)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/extract', methods=['POST'])
def extract_text():
    """
    1. Run OCR on the uploaded image (EasyOCR or Surya, chosen by client).
    2. Pass the extracted text into TabletMatcher.
    3. Return both OCR fragments and top tablet matches.
    """
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        if not allowed_file(file.filename):
            return jsonify({
                'error': f'File type not allowed. Use: {", ".join(ALLOWED_EXTENSIONS)}'
            }), 400

        engine = request.form.get('engine', 'easyocr').lower()
        if engine not in ('easyocr', 'surya'):
            engine = 'easyocr'

        use_ai_enhance = request.form.get('enhance', 'false').lower() == 'true'

        # ── Step 1: OCR ──────────────────────────────────────────────────────
        image_bytes = file.read()
        extractor = get_extractor(engine, use_ai_enhance)
        img = extractor.processor.load_image_from_bytes(image_bytes)
        ocr_results = extractor.process_image(img)

        # ── Step 2: Tablet Matching ───────────────────────────────────────────
        matcher = get_matcher()
        match_query = _build_match_query(ocr_results.get('results', []))
        tablet_matches = matcher.match(match_query, top_k=1)

        # ── Step 3: AI Medicine Analysis (Groq → Ollama → fallback) ──────────
        from medicine_ai import analyse_medicine
        best_match = tablet_matches[0] if tablet_matches else None
        ai_report = analyse_medicine(ocr_results.get('results', []), best_match)

        # ── Step 4: Respond ───────────────────────────────────────────────────
        return jsonify({
            'success':          True,
            'engine':           ocr_results.get('engine', engine),
            'ai_enhanced':      use_ai_enhance,
            'extracted_text':   ocr_results.get('extracted_text', ''),
            'fragments':        ocr_results['results'],
            'raw_fragments':    ocr_results['raw_fragments'],
            'num_regions':      ocr_results['num_text_regions'],
            'num_fragments':    ocr_results['num_text_fragments'],
            'processing_steps': ocr_results['processing_steps'],
            'tablet_matches':   tablet_matches,
            'ai_report':        ai_report,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'service': 'MedStrip AI'})


if __name__ == '__main__':
    print("\n🏥 MedStrip AI - Text Extraction Server")
    print("=" * 50)
    print("📌 Open http://localhost:5000 in your browser")
    print("🔍 Engines: EasyOCR | Surya OCR  |  AI Enhance: optional")
    print("🧠 AI: Groq Cloud → Ollama Local (offline fallback)")
    print("💊 Tablet DB: 230k Indian medicines (lazy-loaded)")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=5000)
