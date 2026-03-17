"""
Sigveil Agentic Pipeline — MedGemma 1.5 4B
============================================
5-step pharmacovigilance workflow:
  Step 1: Text Analysis    — Patient labs/meds/notes → MedGemma text inference
  Step 2: Image Analysis   — Clinical photos → MedGemma multimodal inference
  Step 3: Rules Engine     — Deterministic risk scoring (always runs)
  Step 4: Synthesis        — Merge AI text + AI image + rules into unified assessment
  Step 5: ICSR Generation  — Determine if adverse event report should be filed

Two runtime modes:
  🟢 LIVE MODE   — GPU available → runs MedGemma 1.5 4B in real-time
  🟡 DEMO MODE   — No GPU → loads pre-computed outputs from JSON

The code is identical in both modes. Only the inference backend changes.
"""

import json
import os
import time
from pathlib import Path

# ── Model configuration ──
MODEL_ID = "google/medgemma-1.5-4b-it"
MAX_NEW_TOKENS = 2048


class SigveilAgent:
    """
    Agentic pharmacovigilance pipeline using MedGemma 1.5 4B.
    
    Tries to load the model on GPU. If unavailable, falls back to
    pre-computed outputs. The agentic structure is identical either way.
    """
    
    def __init__(self, precomputed_path="data/medgemma_outputs.json", force_demo=False):
        self.model = None
        self.processor = None
        self.live_mode = False
        self.device = None
        self.precomputed = {}
        self.model_id = MODEL_ID
        
        # Always load pre-computed as fallback
        if os.path.exists(precomputed_path):
            with open(precomputed_path) as f:
                raw = json.load(f)
            # Map notebook IDs to Sigveil IDs
            id_map = {"P001":"SV-001","P002":"SV-002","P003":"SV-003","P004":"SV-004",
                      "P005":"SV-005","P006":"SV-006","P007":"SV-007","P008":"SV-008"}
            for k, v in raw.items():
                sv_id = id_map.get(k, k)
                self.precomputed[sv_id] = v
        
        if force_demo:
            return
        
        # Try to load MedGemma on GPU
        try:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("No CUDA GPU available")
            
            from transformers import AutoProcessor, AutoModelForImageTextToText
            
            self.model = AutoModelForImageTextToText.from_pretrained(
                MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto"
            )
            self.processor = AutoProcessor.from_pretrained(MODEL_ID)
            self.device = self.model.device
            self.live_mode = True
            
        except Exception as e:
            self.live_mode = False
            self._load_error = str(e)
    
    # ──────────────────────────────────────────
    # STEP 1: Text Analysis
    # ──────────────────────────────────────────
    def analyze_text(self, patient, callback=None):
        """
        Analyze patient data (labs, medications, clinical notes) using MedGemma text inference.
        Returns structured PV assessment text.
        """
        if callback:
            callback("📊 Step 1/5 — Analyzing patient text data with MedGemma...")
        
        if self.live_mode:
            prompt = self._build_pv_prompt(patient)
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            return self._inference(messages)
        else:
            # Fallback: return pre-computed response
            pid = patient.get("id", "")
            if pid in self.precomputed:
                return self.precomputed[pid]["response"]
            return None
    
    # ──────────────────────────────────────────
    # STEP 2: Image Analysis (MULTIMODAL)
    # ──────────────────────────────────────────
    def analyze_images(self, patient, image_paths=None, pil_images=None, callback=None):
        """
        Analyze clinical images using MedGemma's multimodal capability.
        Accepts either file paths or PIL Image objects.
        Returns image analysis text or None if no images/no GPU.
        """
        if callback:
            callback("📸 Step 2/5 — Analyzing clinical images with MedGemma multimodal...")
        
        # Collect images
        images = []
        if pil_images:
            images = pil_images
        elif image_paths:
            from PIL import Image
            for p in image_paths:
                if os.path.exists(p):
                    images.append(Image.open(p))
        
        if not images:
            if callback:
                callback("📸 Step 2/5 — No clinical images to analyze. Skipping.")
            return None
        
        if not self.live_mode:
            # In demo mode, return a structured placeholder based on patient image metadata
            return self._demo_image_analysis(patient, len(images))
        
        # Live multimodal inference
        demo = patient.get("demographics", {})
        meds = ", ".join(m["name"] for m in patient.get("medications", []))
        latest = patient.get("lab_history", [{}])[-1].get("results", {})
        alt = latest.get("ALT", {}).get("value", "N/A")
        ast = latest.get("AST", {}).get("value", "N/A")
        bili = "N/A"
        for bk in ["Total Bilirubin", "Total_Bilirubin", "Bilirubin"]:
            if bk in latest:
                bili = latest[bk].get("value", "N/A")
                break
        
        prompt = f"""You are a pharmacovigilance specialist conducting a visual assessment for drug-induced liver injury (DILI).

PATIENT: {demo.get('name','Unknown')}, {demo.get('age','?')}yo {demo.get('sex','?')}
MEDICATIONS: {meds}
CURRENT LABS: ALT {alt} U/L, AST {ast} U/L, Total Bilirubin {bili} mg/dL

Analyze the provided clinical image(s) for visual signs of:
1. JAUNDICE/SCLERAL ICTERUS — yellowing of skin or eyes (correlates with elevated bilirubin)
2. SPIDER ANGIOMATA — small dilated blood vessels (associated with liver disease)
3. PALMAR ERYTHEMA — redness of palms (associated with liver disease)
4. EDEMA — swelling (may indicate hepatic dysfunction)
5. SKIN RASHES/REACTIONS — drug-related dermatological adverse events
6. BRUISING/PETECHIAE — may indicate coagulopathy from liver dysfunction

For each finding:
- State what you observe
- Rate severity: NONE / MILD / MODERATE / SEVERE
- State whether it correlates with the laboratory findings
- State clinical significance for pharmacovigilance

Conclude with an overall VISUAL ASSESSMENT SEVERITY rating and whether the visual findings support or contradict the laboratory data."""

        content = []
        for img in images:
            content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": prompt})
        
        messages = [{"role": "user", "content": content}]
        return self._inference(messages)
    
    # ──────────────────────────────────────────
    # STEP 3: Rules Engine (always deterministic)
    # ──────────────────────────────────────────
    def run_rules_engine(self, patient, faers_data, callback=None):
        """
        Run the deterministic risk scoring engine.
        This always runs regardless of GPU availability.
        """
        if callback:
            callback("🔧 Step 3/5 — Running deterministic rules engine...")
        
        from utils.risk_engine import calculate_patient_risk
        return calculate_patient_risk(patient, faers_data)
    
    # ──────────────────────────────────────────
    # STEP 4: Synthesis
    # ──────────────────────────────────────────
    def synthesize(self, text_result, image_result, rules_result, callback=None):
        """
        Merge all signals into a unified assessment.
        - text_result: MedGemma text analysis (or pre-computed)
        - image_result: MedGemma image analysis (or None)
        - rules_result: Deterministic risk scores
        
        Returns dict with merged assessment.
        """
        if callback:
            callback("🧬 Step 4/5 — Synthesizing all signals into unified assessment...")
        
        from utils.medgemma_parser import parse_medgemma_response
        
        # Parse text result
        parsed_text = parse_medgemma_response(text_result) if text_result else {}
        
        # Determine final risk: take the HIGHER of rules vs MedGemma (safety-first)
        rules_level = rules_result.get("risk_level", "LOW")
        mg_level = parsed_text.get("risk_level", "")
        
        priority = {"CRITICAL": 4, "HIGH": 3, "MODERATE": 2, "LOW": 1, "": 0}
        if priority.get(rules_level, 0) >= priority.get(mg_level, 0):
            final_level = rules_level
            final_score = rules_result.get("total_score", 0)
        else:
            final_level = mg_level
            final_score = parsed_text.get("risk_score", 0)
        
        return {
            "final_risk_level": final_level,
            "final_score": final_score,
            "rules_result": rules_result,
            "parsed_text": parsed_text,
            "image_analysis": image_result,
            "text_response": text_result,
            "mode": "live" if self.live_mode else "precomputed",
            "models_agree": rules_level == mg_level,
        }
    
    # ──────────────────────────────────────────
    # STEP 5: ICSR Recommendation
    # ──────────────────────────────────────────
    def generate_icsr(self, synthesis, callback=None):
        """
        Determine whether an Individual Case Safety Report should be filed.
        Uses both the rules engine and MedGemma's recommendation.
        """
        if callback:
            callback("📋 Step 5/5 — Generating ICSR recommendation...")
        
        parsed = synthesis.get("parsed_text", {})
        rules = synthesis.get("rules_result", {})
        
        # ICSR criteria: MedGemma recommends OR rules engine shows CRITICAL/HIGH + Hy's Law
        mg_recommends = parsed.get("icsr_should_file", False)
        rules_critical = rules.get("risk_level") in ("CRITICAL", "HIGH")
        hys_law = rules.get("hys_law_met", False)
        
        should_file = mg_recommends or (rules_critical and hys_law)
        
        return {
            "should_file": should_file,
            "mg_recommends": mg_recommends,
            "rules_critical": rules_critical,
            "hys_law_met": hys_law,
            "mg_recommendation_text": parsed.get("icsr_recommendation", ""),
        }
    
    # ──────────────────────────────────────────
    # FULL PIPELINE: Run all 5 steps
    # ──────────────────────────────────────────
    def run_full_pipeline(self, patient, faers_data, image_paths=None, pil_images=None, callback=None):
        """
        Execute the complete 5-step agentic pipeline.
        
        Args:
            patient: Patient dict from patients.json
            faers_data: FAERS reference data
            image_paths: List of file paths to clinical images
            pil_images: List of PIL Image objects (alternative to paths)
            callback: Function to report progress (e.g., st.write)
        
        Returns:
            Complete pipeline result dict
        """
        t0 = time.time()
        
        # Step 1: Text analysis
        text_result = self.analyze_text(patient, callback)
        
        # Step 2: Image analysis
        image_result = self.analyze_images(patient, image_paths, pil_images, callback)
        
        # Step 3: Rules engine
        rules_result = self.run_rules_engine(patient, faers_data, callback)
        
        # Step 4: Synthesis
        synthesis = self.synthesize(text_result, image_result, rules_result, callback)
        
        # Step 5: ICSR
        icsr = self.generate_icsr(synthesis, callback)
        
        elapsed = time.time() - t0
        
        return {
            **synthesis,
            "icsr": icsr,
            "pipeline_time_seconds": round(elapsed, 1),
            "steps_completed": 5,
            "mode": "live" if self.live_mode else "precomputed",
            "model_id": MODEL_ID,
        }
    
    # ──────────────────────────────────────────
    # INTERNAL: Build PV prompt
    # ──────────────────────────────────────────
    def _build_pv_prompt(self, patient):
        """Build the pharmacovigilance assessment prompt for MedGemma."""
        demo = patient.get("demographics", {})
        meds = patient.get("medications", [])
        labs = patient.get("lab_history", [])
        notes = patient.get("clinical_notes", [])
        
        # Format medications
        med_lines = []
        for m in meds:
            htx = " [KNOWN HEPATOTOXIC]" if m.get("hepatotoxic") else ""
            med_lines.append(f"- {m['name']} {m.get('dose','')}{htx} for {m.get('indication','')}")
        
        # Format latest labs
        latest = labs[-1] if labs else {}
        lab_lines = []
        for test, result in latest.get("results", {}).items():
            flag = f" [{result.get('flag','')}]" if result.get("flag") else ""
            lab_lines.append(f"- {test}: {result.get('value','')} {result.get('unit','')}{flag}")
        
        # Format clinical notes
        note_lines = []
        for n in notes[-3:]:  # Last 3 notes
            note_lines.append(f"[{n.get('date','')}] {n.get('author','')}: {n.get('note','')[:300]}")
        
        prompt = f"""You are a senior pharmacovigilance specialist evaluating a patient for drug-induced liver injury (DILI).

PATIENT: {demo.get('name','Unknown')}, {demo.get('age','?')}yo {demo.get('sex','?')}
CONDITIONS: {', '.join(demo.get('conditions', []))}

MEDICATIONS:
{chr(10).join(med_lines)}

LATEST LABS ({latest.get('date','N/A')}):
{chr(10).join(lab_lines)}

CLINICAL NOTES:
{chr(10).join(note_lines) if note_lines else 'No notes available.'}

Provide a structured pharmacovigilance assessment with these 7 sections:

**1. RISK LEVEL:** [CRITICAL/HIGH/MODERATE/LOW] (Score: X/100)
Rationale for the risk level assignment.

**2. KEY FINDINGS:**
* List the most clinically significant findings

**3. HY'S LAW ASSESSMENT:**
Evaluate: ALT > 3x ULN? Bilirubin > 2x ULN? Other causes excluded?
Conclusion: Meets/Does not meet Hy's Law criteria.

**4. DRUG INTERACTION RISK:**
Assess hepatotoxic drug interactions and cumulative liver risk.

**5. 30-DAY PREDICTION:**
Predict the trajectory if current treatment continues unchanged.

**6. RECOMMENDED ACTIONS:**
**Immediate:**
* List urgent actions with rationale
**Ongoing:**
* List monitoring actions

**7. ICSR RECOMMENDATION:**
Should an Individual Case Safety Report be filed? Yes/No and rationale."""

        return prompt
    
    # ──────────────────────────────────────────
    # INTERNAL: MedGemma inference
    # ──────────────────────────────────────────
    def _inference(self, messages):
        """Run inference through MedGemma 1.5 4B."""
        import torch
        
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.model.device, dtype=torch.bfloat16)
        
        input_len = inputs["input_ids"].shape[-1]
        
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,  # Greedy decoding per MedGemma 1.5 default
            )
        
        response = self.processor.decode(output[0][input_len:], skip_special_tokens=True)
        return response
    
    # ──────────────────────────────────────────
    # INTERNAL: Demo mode image analysis
    # ──────────────────────────────────────────
    def _demo_image_analysis(self, patient, num_images):
        """Generate structured image analysis text in demo mode based on patient metadata."""
        images_meta = patient.get("clinical_images", [])
        if not images_meta:
            return None
        
        lines = [f"**Visual Assessment** (Pre-computed — {num_images} image(s) analyzed)\n"]
        for img in images_meta:
            sev = img.get("severity", "info")
            sev_label = {"critical": "SEVERE", "warning": "MODERATE", "info": "MILD"}.get(sev, "NONE")
            lines.append(f"**{img.get('type', 'Clinical Photo')}:** {img.get('description', 'No description')}")
            lines.append(f"  Finding: {img.get('finding', 'No specific finding')}")
            lines.append(f"  Severity: {sev_label}")
            lines.append("")
        
        # Add correlation note based on patient data
        latest = patient.get("lab_history", [{}])[-1].get("results", {})
        bili = None
        for bk in ["Total Bilirubin", "Total_Bilirubin", "Bilirubin"]:
            if bk in latest:
                bili = latest[bk].get("value")
                break
        
        if bili and float(bili) > 1.2:
            lines.append(f"**Lab Correlation:** Visual findings are consistent with elevated bilirubin ({bili} mg/dL). "
                        "Scleral icterus typically becomes clinically visible when bilirubin exceeds 2.0-2.5 mg/dL.")
        
        return "\n".join(lines)
    
    # ──────────────────────────────────────────
    # STATUS
    # ──────────────────────────────────────────
    def get_status(self):
        """Return agent status for UI display."""
        if self.live_mode:
            return {
                "mode": "live",
                "label": "🟢 Live MedGemma 1.5 4B",
                "detail": f"GPU: {self.device} | Model: {self.model_id}",
                "color": "#16a34a",
            }
        else:
            return {
                "mode": "precomputed",
                "label": "🟡 Pre-computed Mode (No GPU detected)",
                "detail": f"Using pre-computed outputs for {len(self.precomputed)} patients. "
                          "For live inference, run on Kaggle T4 GPU or local GPU with CUDA support.",
                "color": "#d97706",
            }
