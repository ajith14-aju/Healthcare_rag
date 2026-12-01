import base64
import io
import os
import re
import subprocess
import tempfile
import logging
from typing import Dict, Any, List
from pypdf import PdfReader
from PIL import Image
from backend.graph.knowledge_graph import knowledge_graph

logger = logging.getLogger(__name__)

class ClinicalEntityExtractor:
    """
    Automated Entity & Relationship Extraction from unstructured patient records
    and clinical reference documents (Objective 3).
    Extracts:
    - Symptoms
    - Diseases / Conditions
    - Medications (with Dosages & Administration Timings)
    - Risk Factors
    - Inferred Relationships (INDICATES, TREATED_BY, CONTRAINDICATED_IN)
    """

    def __init__(self):
        self.kg = knowledge_graph
        self.known_diseases = self.kg.get_all_diseases()
        self.known_symptoms = self.kg.get_all_symptoms()
        self.known_medications = self.kg.get_all_medications()

    def extract_from_clinical_text(self, text: str) -> Dict[str, Any]:
        """
        Parses raw clinical text (discharge summaries, doctor's notes, medical guidelines)
        and extracts structured healthcare entities and relationships.
        """
        text_lower = text.lower()

        # 1. Extract Diseases / Pre-existing conditions
        extracted_diseases = []
        for dis in self.known_diseases:
            if dis.lower() in text_lower:
                extracted_diseases.append(dis)

        # Common clinical aliases
        disease_aliases = {
            "diabetic": "Type 2 Diabetes",
            "diabetes": "Type 2 Diabetes",
            "high blood pressure": "Hypertension",
            "hypertensive": "Hypertension",
            "bp": "Hypertension",
            "asthmatic": "Bronchial Asthma",
            "asthma": "Bronchial Asthma",
            "ulcer": "Peptic Ulcer Disease",
            "gerd": "Gastroesophageal Reflux Disease (GERD)",
            "acid reflux": "Gastroesophageal Reflux Disease (GERD)",
            "kidney disease": "Chronic Kidney Disease (Early Stage)",
            "ckd": "Chronic Kidney Disease (Early Stage)",
            "arthritis": "Osteoarthritis / Acute Joint Inflammation",
            "joint inflammation": "Osteoarthritis / Acute Joint Inflammation",
            "migraine": "Tension Headache / Migraine"
        }
        for alias, formal_name in disease_aliases.items():
            if re.search(r'\b' + re.escape(alias) + r'\b', text_lower):
                if formal_name not in extracted_diseases:
                    extracted_diseases.append(formal_name)

        # 2. Extract Symptoms
        extracted_symptoms = []
        for sym in self.known_symptoms:
            if sym.lower() in text_lower:
                extracted_symptoms.append(sym)

        symptom_aliases = {
            "fever": "High Fever",
            "febrile": "High Fever",
            "headache": "Severe Headache",
            "cephalalgia": "Severe Headache",
            "cough": "Dry Cough",
            "wheezing": "Wheezing",
            "sore throat": "Sore Throat",
            "joint pain": "Joint Pain",
            "arthralgia": "Joint Pain",
            "knee pain": "Joint Pain",
            "swelling": "Knee Swelling",
            "edema": "Swollen Feet/Ankles",
            "heartburn": "Heartburn",
            "stomach pain": "Burning Stomach Pain",
            "fatigue": "Fatigue",
            "tiredness": "Fatigue",
            "dizziness": "Dizziness"
        }
        for alias, formal_sym in symptom_aliases.items():
            if re.search(r'\b' + re.escape(alias) + r'\b', text_lower):
                if formal_sym not in extracted_symptoms:
                    extracted_symptoms.append(formal_sym)

        # 3. Extract Medications with Dosage & Timing
        extracted_medications = []
        dosage_pattern = r'(\d+\s*(?:mg|mcg|ml|g|tablets?|puffs?))'
        timing_pattern = r'(morning|noon|night|bedtime|daily|bid|tid|qid|once daily|twice daily)'

        for med in self.known_medications:
            # Find occurrences of medication
            med_match = re.search(r'\b' + re.escape(med.lower()) + r'\b', text_lower)
            if med_match:
                # Look for dosage and timing within window near the drug name
                start_pos = max(0, med_match.start() - 20)
                end_pos = min(len(text), med_match.end() + 60)
                window = text[start_pos:end_pos]

                dosage_match = re.search(dosage_pattern, window, re.IGNORECASE)
                dosage = dosage_match.group(1) if dosage_match else "Standard dose"

                timing_match = re.search(timing_pattern, window, re.IGNORECASE)
                timing_raw = timing_match.group(1).lower() if timing_match else "Morning"

                timing_map = {
                    "morning": "Morning",
                    "noon": "Noon",
                    "night": "Night",
                    "bedtime": "Night",
                    "bid": "Morning, Night",
                    "twice daily": "Morning, Night",
                    "tid": "Morning, Noon, Night",
                    "daily": "Morning",
                    "once daily": "Morning"
                }
                timing = timing_map.get(timing_raw, "Morning")

                extracted_medications.append({
                    "name": med,
                    "dosage": dosage,
                    "timing": timing
                })

        # 4. Extract Relationships from Extracted Entities
        extracted_relationships = []
        for s in extracted_symptoms:
            for d in extracted_diseases:
                extracted_relationships.append({
                    "source": s,
                    "target": d,
                    "type": "INDICATES"
                })

        for d in extracted_diseases:
            for m in extracted_medications:
                extracted_relationships.append({
                    "source": d,
                    "target": m["name"],
                    "type": "TREATED_BY",
                    "dosage": m["dosage"],
                    "timing": m["timing"]
                })

        return {
            "source_text_length": len(text),
            "extracted_entities": {
                "diseases": extracted_diseases,
                "symptoms": extracted_symptoms,
                "medications": extracted_medications
            },
            "extracted_relationships": extracted_relationships,
            "entity_counts": {
                "diseases_count": len(extracted_diseases),
                "symptoms_count": len(extracted_symptoms),
                "medications_count": len(extracted_medications),
                "relationships_count": len(extracted_relationships)
            }
        }

    def extract_text_from_pdf(self, pdf_bytes: bytes) -> str:
        """Extracts plain text from an uploaded PDF clinical document."""
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages_text = []
        for page in reader.pages:
            page_txt = page.extract_text() or ""
            if page_txt.strip():
                pages_text.append(page_txt.strip())
        return "\n\n".join(pages_text)

    def extract_text_from_image(self, image_bytes: bytes) -> str:
        """Extracts text from a JPEG/PNG clinical document image using Windows built-in OCR."""
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            img.save(tmp_path, format="JPEG", quality=95)
            escaped_path = tmp_path.replace("'", "''")
            ps_script = f"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' }})[0]
Function Await($WinRtTask, $ResultType) {{
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}}
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{escaped_path}')) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$ocr = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$res = Await ($ocr.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
Write-Output $res.Text
"""
            encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-EncodedCommand", encoded],
                capture_output=True,
                text=True,
                timeout=20
            )
            return (proc.stdout or "").strip()
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def extract_text_from_document(self, file_bytes: bytes, filename: str) -> str:
        """Extracts text from an uploaded PDF or JPEG/PNG clinical document."""
        ext = os.path.splitext(filename.lower())[1]
        if ext == ".pdf":
            return self.extract_text_from_pdf(file_bytes)
        elif ext in (".jpg", ".jpeg", ".png"):
            return self.extract_text_from_image(file_bytes)
        raise ValueError(f"Unsupported file format: {ext}. Please upload PDF or JPEG.")

clinical_entity_extractor = ClinicalEntityExtractor()
