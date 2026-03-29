"""
MedStrip AI — LLM Integration (Groq + Ollama Fallback)
Sends OCR fragments + tablet match to an LLM for definitive medicine
identification plus prescription / purpose / usage information.

Priority:  Groq Cloud (fast, better model) → Ollama Local (offline fallback)
"""

import json
import os
import requests

# ── Groq Cloud ───────────────────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get(
    "GROQ_API_KEY",
    "",
)

_groq_client = None

# ── Ollama Local ─────────────────────────────────────────────────────────────
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")


def _get_groq_client():
    global _groq_client
    if _groq_client is None:
        try:
            from groq import Groq
            _groq_client = Groq(api_key=GROQ_API_KEY)
        except ImportError:
            _groq_client = None
    return _groq_client


def _check_ollama_available():
    """Quick health check — is Ollama running locally?"""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def _build_prompt(ocr_fragments: list, tablet_match: dict | None) -> str:
    """Build the shared prompt used by both Groq and Ollama."""
    ocr_text = "\n".join(
        f'  - "{f["text"]}" (confidence {f["confidence"]:.0%})'
        for f in ocr_fragments
    ) or "  (no text detected)"

    match_block = "No database match found."
    if tablet_match:
        match_block = (
            f"Name: {tablet_match.get('name', 'N/A')}\n"
            f"Manufacturer: {tablet_match.get('manufacturer', 'N/A')}\n"
            f"Composition: {tablet_match.get('composition', 'N/A')}\n"
            f"Type: {tablet_match.get('type', 'N/A')}\n"
            f"Pack size: {tablet_match.get('pack_size', 'N/A')}\n"
            f"Price: ₹{tablet_match.get('price', 'N/A')}\n"
            f"Match confidence: {tablet_match.get('confidence', 0)}%"
        )

    return f"""You are a licensed pharmaceutical expert with encyclopedic knowledge of Indian and global medicines.

A user photographed a medicine blister strip. An OCR engine read the following text from the image:
{ocr_text}

Our local database suggested this as a possible match (MAY BE WRONG):
{match_block}

YOUR TASK — CRITICAL RULES:
1. Use the OCR text as PRIMARY evidence. Look at brand names, drug names, dosage numbers, and manufacturer names visible in the OCR.
2. DO NOT blindly trust the database match. It is often incorrect.
3. Use YOUR OWN pharmaceutical knowledge to identify the CORRECT medicine.
   - Cross-reference the OCR text with real Indian pharmaceutical brand names.
   - If the OCR shows a brand name, look up what that brand actually contains.
4. Provide the VERIFIED correct information based on your knowledge.
5. Return ONLY valid JSON (no markdown, no explanation outside JSON):

{{
  "medicine_name": "The CORRECT, verified brand name with strength",
  "manufacturer": "The actual manufacturer of this specific brand",
  "type": "tablet / capsule / syrup / etc.",
  "confidence_note": "Brief note on how confident you are and why",
  "composition": "Exact active ingredients with strengths",
  "purpose": "What this medicine is prescribed for (2-3 sentences, patient-friendly)",
  "dosage": "Typical adult dosage instructions",
  "side_effects": "Common side effects (comma-separated list)",
  "storage": "Storage instructions",
  "warnings": "Key warnings or precautions",
  "summary": "A brief 2-3 sentence patient-friendly summary of what this medicine does and when to take it"
}}

If the OCR text is too damaged to read, use the database match as a fallback but note low confidence.
Respond ONLY with the JSON object."""


def _parse_llm_response(raw: str) -> dict:
    """Strip markdown fences and parse JSON from LLM output."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]
    if raw.endswith("```"):
        raw = raw.rsplit("```", 1)[0]
    raw = raw.strip()
    return json.loads(raw)


def _call_groq(prompt: str) -> dict | None:
    """Try Groq Cloud. Returns parsed dict or None on failure."""
    client = _get_groq_client()
    if client is None:
        return None
    try:
        chat = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=1024,
        )
        raw = chat.choices[0].message.content.strip()
        result = _parse_llm_response(raw)
        result["_llm_source"] = "groq"
        return result
    except Exception as e:
        print(f"⚠️  Groq failed: {e}")
        return None


def _call_ollama(prompt: str) -> dict | None:
    """Try local Ollama. Returns parsed dict or None on failure."""
    if not _check_ollama_available():
        return None
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": 1024},
            },
            timeout=60,
        )
        resp.raise_for_status()
        raw = resp.json()["message"]["content"]
        result = _parse_llm_response(raw)
        result["_llm_source"] = "ollama"
        return result
    except Exception as e:
        print(f"⚠️  Ollama failed: {e}")
        return None


def _fallback_result(tablet_match: dict | None, reason: str) -> dict:
    """Return a safe fallback when both LLMs fail."""
    return {
        "medicine_name": tablet_match.get("name", "Unknown") if tablet_match else "Unknown",
        "manufacturer": tablet_match.get("manufacturer", "N/A") if tablet_match else "N/A",
        "type": tablet_match.get("type", "N/A") if tablet_match else "N/A",
        "confidence_note": reason,
        "composition": tablet_match.get("composition", "N/A") if tablet_match else "N/A",
        "purpose": "Could not generate — please consult a pharmacist.",
        "dosage": "N/A",
        "side_effects": "N/A",
        "storage": "N/A",
        "warnings": "Always consult your doctor before taking any medicine.",
        "summary": "AI analysis was unavailable. Please consult a healthcare professional.",
        "_llm_source": "fallback",
    }


def analyse_medicine(ocr_fragments: list, tablet_match: dict | None) -> dict:
    """
    Identify the medicine and generate prescription info.
    Tries:  Groq Cloud → Ollama Local → DB fallback
    """
    prompt = _build_prompt(ocr_fragments, tablet_match)

    # 1. Try Groq (cloud — fast, 70B model)
    result = _call_groq(prompt)
    if result:
        print("✅ AI analysis via Groq Cloud")
        return result

    # 2. Fallback to Ollama (local — offline)
    print("🔄 Groq unavailable, trying local Ollama...")
    result = _call_ollama(prompt)
    if result:
        print("✅ AI analysis via Ollama (offline)")
        return result

    # 3. Last resort — return DB match as-is
    print("⚠️  Both LLMs unavailable, using DB fallback")
    return _fallback_result(tablet_match, "AI analysis unavailable (no internet + no local model). Showing database match only.")
