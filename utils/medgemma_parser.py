"""
MedGemma Response Parser v1.0
=============================
Parses MedGemma 1.5 4B free-text pharmacovigilance responses into
structured data that Sigveil's UI can render.

MedGemma returns markdown-formatted text with 7 numbered sections.
This parser extracts each section and maps it to Sigveil's UI components.

ID Mapping: MedGemma notebook uses P001-P008, Sigveil app uses SV-001 to SV-008.
"""

import re
import json


# Map Kaggle notebook IDs (P001) to Sigveil app IDs (SV-001)
ID_MAP = {
    "P001": "SV-001",  # Robert Chen
    "P002": "SV-002",  # Maria Santos
    "P003": "SV-003",  # James Wilson
    "P004": "SV-004",  # Linda Park
    "P005": "SV-005",  # Ahmad Hassan
    "P006": "SV-006",  # Sarah Kim
    "P007": "SV-007",  # Thomas Brown
    "P008": "SV-008",  # Elena Rodriguez
}

# Reverse map for lookups
REVERSE_ID_MAP = {v: k for k, v in ID_MAP.items()}


def parse_medgemma_response(response_text):
    """
    Parse MedGemma's free-text response into structured sections.
    
    MedGemma outputs 7 numbered sections:
      1. RISK LEVEL
      2. KEY FINDINGS
      3. HY'S LAW ASSESSMENT
      4. DRUG INTERACTION RISK
      5. 30-DAY PREDICTION
      6. RECOMMENDED ACTIONS
      7. ICSR RECOMMENDATION
    
    Returns dict with parsed sections.
    """
    sections = {
        "risk_level": "",
        "risk_score": 0,
        "risk_rationale": "",
        "key_findings": [],
        "hys_law": "",
        "hys_law_met": False,
        "drug_interactions": "",
        "prediction_30day": "",
        "recommended_actions": [],
        "icsr_recommendation": "",
        "icsr_should_file": False,
        "full_response": response_text,
    }
    
    # --- Extract Risk Level and Score ---
    # Handle various MedGemma formatting: **LOW** (Score: 10), MODERATE (Score: 50), etc.
    cleaned_for_risk = response_text.replace('**', '')  # Strip all bold markers first
    risk_match = re.search(
        r'(?:RISK LEVEL|1\.)[:\s]*(CRITICAL|HIGH|MODERATE|LOW)\s*\(?\s*(?:Score:?\s*)?(\d+)\s*\)?',
        cleaned_for_risk, re.IGNORECASE
    )
    if risk_match:
        sections["risk_level"] = risk_match.group(1).upper()
        sections["risk_score"] = int(risk_match.group(2))
    
    # Extract risk rationale (text after risk level until next section)
    rationale_match = re.search(
        r'(?:Rationale|Justification)[:\s*]*\*?\*?\s*(.*?)(?=\*\*2\.|##\s*2\.|$)',
        response_text, re.DOTALL | re.IGNORECASE
    )
    if rationale_match:
        sections["risk_rationale"] = _clean_text(rationale_match.group(1))
    
    # --- Extract Key Findings ---
    findings_section = _extract_section(response_text, "2", "3")
    if findings_section:
        # Parse bullet points
        bullets = re.findall(r'\*\s+(.*?)(?=\n\*|\n\n|\Z)', findings_section, re.DOTALL)
        if not bullets:
            bullets = re.findall(r'-\s+(.*?)(?=\n-|\n\n|\Z)', findings_section, re.DOTALL)
        sections["key_findings"] = [_clean_text(b) for b in bullets if len(b.strip()) > 5]
    
    # --- Extract Hy's Law Assessment ---
    hys_section = _extract_section(response_text, "3", "4")
    if hys_section:
        sections["hys_law"] = _clean_text(hys_section)
        hys_clean = hys_section.replace('**', '').replace('*', '')
        
        # Check NOT met first (takes priority)
        not_met = bool(re.search(
            r'does\s+not\s+(?:currently\s+)?meet|NOT\s+MET|not\s+meet|does\s+not\s+meet|criterion.*?not\s+met',
            hys_clean, re.IGNORECASE
        ))
        
        # Check if met
        is_met = bool(re.search(
            r'(?:patient|criteria).*?meets?\b|meets?\s+(?:the\s+)?(?:criteria|hy)|ALT\s*>\s*3x.*?Yes.*?Bilirubin\s*>\s*2x.*?Yes',
            hys_clean, re.IGNORECASE | re.DOTALL
        ))
        
        # If both found, look at conclusion specifically
        conclusion = re.search(r'Conclusion[:\s]*(.*?)(?:\n\n|\Z)', hys_clean, re.DOTALL | re.IGNORECASE)
        if conclusion:
            conc_text = conclusion.group(1)
            if re.search(r'does\s+not', conc_text, re.IGNORECASE):
                sections["hys_law_met"] = False
            elif re.search(r'meets?', conc_text, re.IGNORECASE):
                sections["hys_law_met"] = True
            else:
                sections["hys_law_met"] = is_met and not not_met
        else:
            sections["hys_law_met"] = is_met and not not_met
    
    # --- Extract Drug Interaction Risk ---
    drug_section = _extract_section(response_text, "4", "5")
    if drug_section:
        sections["drug_interactions"] = _clean_text(drug_section)
    
    # --- Extract 30-Day Prediction ---
    pred_section = _extract_section(response_text, "5", "6")
    if pred_section:
        sections["prediction_30day"] = _clean_text(pred_section)
    
    # --- Extract Recommended Actions ---
    actions_section = _extract_section(response_text, "6", "7")
    if actions_section:
        # Parse structured actions with priority levels
        actions = []
        
        # Look for Immediate actions
        immediate_block = re.search(
            r'(?:Immediate|IMMEDIATE)[:\s]*\n?(.*?)(?=\*\*(?:Ongoing|Urgent|Short|Monitor|Follow)|---|\n\n\*\*[67]|$)',
            actions_section, re.DOTALL | re.IGNORECASE
        )
        if immediate_block:
            items = re.findall(r'\*\s+\*\*([^*]+)\*\*[:\s]*(.*?)(?=\n\s*\*|\Z)', immediate_block.group(1), re.DOTALL)
            if not items:
                items = re.findall(r'\*\s+(.*?)(?=\n\s*\*|\Z)', immediate_block.group(1), re.DOTALL)
                items = [(item.strip(), "") for item in items if len(item.strip()) > 5]
            for title, desc in items:
                actions.append({
                    "priority": "IMMEDIATE",
                    "action": _clean_text(title),
                    "rationale": _clean_text(desc) if desc else ""
                })
        
        # Look for Ongoing/Routine actions
        ongoing_block = re.search(
            r'(?:Ongoing|Routine|Monitor|Follow)[:\s]*\n?(.*?)(?=---|\n\n\*\*[67]|$)',
            actions_section, re.DOTALL | re.IGNORECASE
        )
        if ongoing_block:
            items = re.findall(r'\*\s+\*\*([^*]+)\*\*[:\s]*(.*?)(?=\n\s*\*|\Z)', ongoing_block.group(1), re.DOTALL)
            if not items:
                items = re.findall(r'\*\s+(.*?)(?=\n\s*\*|\Z)', ongoing_block.group(1), re.DOTALL)
                items = [(item.strip(), "") for item in items if len(item.strip()) > 5]
            for title, desc in items:
                actions.append({
                    "priority": "ROUTINE",
                    "action": _clean_text(title),
                    "rationale": _clean_text(desc) if desc else ""
                })
        
        # Fallback: just parse all bullets as actions
        if not actions:
            all_bullets = re.findall(r'\*\s+(.*?)(?=\n\*|\n\n|\Z)', actions_section, re.DOTALL)
            for b in all_bullets:
                clean = _clean_text(b)
                if len(clean) > 10:
                    # Guess priority from keywords
                    priority = "IMMEDIATE" if any(w in clean.lower() for w in ["stop", "discontinue", "hold", "urgent"]) \
                        else "URGENT" if any(w in clean.lower() for w in ["review", "consider", "investigate", "obtain"]) \
                        else "ROUTINE"
                    actions.append({
                        "priority": priority,
                        "action": clean[:120],
                        "rationale": clean[120:] if len(clean) > 120 else ""
                    })
        
        sections["recommended_actions"] = actions
        
        # Deduplicate: if same action appears at multiple priorities, keep highest priority
        seen = {}
        priority_order = {"IMMEDIATE": 0, "URGENT": 1, "ROUTINE": 2}
        for a in actions:
            key = a["action"].strip().rstrip(":").lower()
            if key not in seen or priority_order.get(a["priority"], 2) < priority_order.get(seen[key]["priority"], 2):
                seen[key] = a
        sections["recommended_actions"] = list(seen.values())
    
    # --- Extract ICSR Recommendation ---
    icsr_section = _extract_section(response_text, "7", "8")
    if icsr_section:
        sections["icsr_recommendation"] = _clean_text(icsr_section)
        # Determine if ICSR should be filed
        yes_patterns = [r'\byes\b', r'should\s+be\s+filed', r'is\s+warranted', r'recommend.*?filing']
        no_patterns = [r'\bno\b\.?\s', r'should\s+not\s+be\s+filed', r'not\s+(?:immediately\s+)?warranted', r'not\s+immediately']
        
        for p in yes_patterns:
            if re.search(p, icsr_section, re.IGNORECASE):
                sections["icsr_should_file"] = True
                break
        for p in no_patterns:
            if re.search(p, icsr_section, re.IGNORECASE):
                sections["icsr_should_file"] = False
                break
    
    return sections


def _extract_section(text, section_num, next_section_num):
    """Extract text between two numbered section headers."""
    patterns = [
        # **1. HEADER** or **1. HEADER:**
        rf'\*\*{section_num}\.\s*[^*]*?\*\*[:\s]*(.*?)(?=\*\*{next_section_num}\.|---\n\*\*{next_section_num}|\Z)',
        # ## 1. HEADER
        rf'##\s*{section_num}\.\s*[^\n]*\n(.*?)(?=##\s*{next_section_num}\.|\Z)',
        # 1. HEADER (plain)
        rf'{section_num}\.\s*(?:RISK|KEY|HY|DRUG|30|RECOMMEND|ICSR)[^\n]*\n(.*?)(?={next_section_num}\.\s*(?:RISK|KEY|HY|DRUG|30|RECOMMEND|ICSR)|\Z)',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ""


def _clean_text(text):
    """Clean markdown artifacts and extra whitespace."""
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # Remove bold
    text = re.sub(r'\*([^*]+)\*', r'\1', text)  # Remove italic
    text = re.sub(r'\n\s*\n', '\n', text)  # Collapse blank lines
    text = text.strip()
    return text


def load_and_parse_medgemma(filepath):
    """
    Load medgemma_outputs.json and parse all responses.
    Returns dict keyed by Sigveil IDs (SV-001 etc).
    """
    with open(filepath) as f:
        raw = json.load(f)
    
    parsed = {}
    for notebook_id, data in raw.items():
        sigveil_id = ID_MAP.get(notebook_id)
        if sigveil_id:
            parsed[sigveil_id] = {
                "patient_name": data["patient_name"],
                "model": data["model"],
                "parsed": parse_medgemma_response(data["response"]),
            }
    
    return parsed
