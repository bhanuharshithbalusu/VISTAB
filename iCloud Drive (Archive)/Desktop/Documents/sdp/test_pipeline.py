"""
Quick test script for the MedStrip AI text extraction pipeline.
Tests OCR on the sample medical strip image.
"""

import sys
import os

# Test with sample image
sample_dir = "sample_images"
test_images = [f for f in os.listdir(sample_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

if not test_images:
    print("❌ No test images found in sample_images/")
    sys.exit(1)

print("🧪 MedStrip AI - Pipeline Test")
print("=" * 50)

from text_extractor import TextExtractor

extractor = TextExtractor()

for img_name in test_images:
    img_path = os.path.join(sample_dir, img_name)
    print(f"\n📷 Processing: {img_name}")
    print("-" * 40)

    img = extractor.processor.load_image(img_path)
    results = extractor.process_image(img)

    print(f"📊 Text Regions Found: {results['num_text_regions']}")
    print(f"📝 Text Fragments Extracted: {results['num_text_fragments']}")
    print()

    if results['results']:
        print("🔎 Extracted Text:")
        for r in results['results']:
            conf = r['confidence']
            emoji = "🟢" if conf > 0.7 else "🟡" if conf > 0.4 else "🔴"
            print(f"   {emoji} \"{r['text']}\" (confidence: {conf:.0%})")
    else:
        print("   ⚠️ No text detected")

    print()
    print("📋 Raw fragments:", results['raw_fragments'])

print("\n" + "=" * 50)
print("✅ Pipeline test complete!")
