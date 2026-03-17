"""
Sigveil v47 — Agentic MedGemma Pharmacovigilance Intelligence
MedGemma Impact Challenge 2026

Architecture: DRUG-FIRST POST-MARKET SURVEILLANCE
  Flow: Select Drug → Population Dashboard → MedGemma Drug Assessment → Patient Analysis
  
Features:
  - DRUG-FIRST WORKFLOW: Start with a drug, see its safety profile, drill into patients
  - AGENTIC PIPELINE: 5-step workflow (text → image → rules → synthesis → ICSR)
  - DUAL MEDGEMMA: Patient-level analysis + Drug-level population synthesis
  - LIVE MEDGEMMA: Real-time inference on GPU, graceful fallback to pre-computed
  - MULTIMODAL: Clinical image analysis using MedGemma 1.5 4B vision capabilities
  - Dual-score comparison: Rules Engine vs MedGemma AI side-by-side
  - Transparent risk scoring engine (deterministic, rules-based)
  - PDF export for ICSR reports
  - AI safety disclaimers per Google Health AI Developer Foundations standards
"""

import streamlit as st
import json
import plotly.graph_objects as go
import time
import sys
import os
import base64
import io
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
from utils.risk_engine import calculate_patient_risk, calculate_drug_population_risk
from utils.medgemma_parser import load_and_parse_medgemma
from utils.medgemma_agent import SigveilAgent

# ──────────────────────────────────────────────
# PDF EXPORT HELPERS — Multi-library with fallback
# Tries: fpdf2 → reportlab → plain text (always works)
# ──────────────────────────────────────────────
def _safe_text(text):
    """Strip non-latin-1 characters for fpdf compatibility."""
    if not text:
        return "N/A"
    replacements = {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00b7": "-",
        "\u2022": "-", "\u00b1": "+/-", "\u00b0": " deg", "\u2265": ">=",
        "\u2264": "<=", "\u00d7": "x", "🚨": "[!]", "⚠️": "[!]",
        "✅": "[OK]", "🛡️": "", "📄": "", "💊": "", "📋": "",
    }
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)
    return text.encode("latin-1", errors="replace").decode("latin-1")

def _generate_pdf_fpdf(title, sections):
    """Generate PDF using fpdf2. sections = [(heading, body_text), ...]"""
    try:
        from fpdf import FPDF
    except ImportError:
        return None
    try:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=20)
        pdf.add_page()
        # Title
        pdf.set_font("Helvetica", "B", 18)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(w=0, h=10, text=_safe_text(title))
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(100, 100, 100)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(w=0, h=5, text=f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Sigveil - MedGemma Impact Challenge 2026  |  Synthetic data - Not for clinical use")
        pdf.ln(6)
        pdf.set_text_color(0, 0, 0)
        for heading, body in sections:
            pdf.set_font("Helvetica", "B", 12)
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(w=0, h=7, text=_safe_text(heading))
            pdf.ln(1)
            pdf.set_font("Helvetica", "", 10)
            for line in body if isinstance(body, list) else [body]:
                try:
                    cleaned = _safe_text(str(line))
                    if len(cleaned) > 500:
                        cleaned = cleaned[:497] + "..."
                    pdf.set_x(pdf.l_margin)
                    pdf.multi_cell(w=0, h=6, text=cleaned)
                except Exception:
                    pdf.set_x(pdf.l_margin)
                    pdf.multi_cell(w=0, h=6, text="[Text could not be rendered]")
            pdf.ln(3)
        return bytes(pdf.output())
    except Exception as e:
        print(f"fpdf2 PDF generation failed: {e}")
        return None

def _generate_pdf_reportlab(title, sections):
    """Generate PDF using reportlab. sections = [(heading, body_text), ...]"""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
    except ImportError:
        return None
    try:
        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.75*inch, bottomMargin=0.75*inch)
        styles = getSampleStyleSheet()
        styles.add(ParagraphStyle(name='SvTitle', fontSize=20, spaceAfter=12, fontName='Helvetica-Bold'))
        styles.add(ParagraphStyle(name='SvH2', fontSize=14, spaceAfter=6, spaceBefore=14, fontName='Helvetica-Bold'))
        styles.add(ParagraphStyle(name='SvBody', fontSize=10, spaceAfter=4, leading=14))
        styles.add(ParagraphStyle(name='SvMeta', fontSize=8, textColor=colors.HexColor('#64748b')))
        story = []
        story.append(Paragraph(title, styles['SvTitle']))
        story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Sigveil - MedGemma Impact Challenge 2026 | Synthetic data", styles['SvMeta']))
        story.append(Spacer(1, 14))
        for heading, body in sections:
            story.append(Paragraph(heading, styles['SvH2']))
            for line in body if isinstance(body, list) else [body]:
                story.append(Paragraph(str(line), styles['SvBody']))
            story.append(Spacer(1, 6))
        doc.build(story)
        buf.seek(0)
        return buf.getvalue()
    except Exception as e:
        print(f"reportlab PDF generation failed: {e}")
        return None

def _generate_plain_text(title, sections):
    """Fallback: generate a .txt file if no PDF library is available."""
    lines = [title, "=" * len(title), f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", "Sigveil - MedGemma Impact Challenge 2026 - Synthetic data - Not for clinical use", ""]
    for heading, body in sections:
        lines.append(f"\n--- {heading} ---")
        for line in body if isinstance(body, list) else [body]:
            lines.append(str(line))
    return "\n".join(lines).encode("utf-8")

def _build_pdf(title, sections):
    """Try fpdf2, then reportlab, then plain text. Always returns (bytes, extension)."""
    result = _generate_pdf_fpdf(title, sections)
    if result:
        return result, "pdf"
    result = _generate_pdf_reportlab(title, sections)
    if result:
        return result, "pdf"
    return _generate_plain_text(title, sections), "txt"

def generate_drug_report_pdf(drug_name, ds, signal_level, signal_text, high_risk_count, icsr_needed, hys_law_count, sorted_actions, drug_mg_patients):
    """Generate a drug-level safety report. Always returns (bytes, ext)."""
    clean_signal = signal_text.replace('🚨 ', '').replace('⚠️ ', '').replace('✅ ', '')
    sections = [
        ("Drug Signal Level: " + signal_level, clean_signal),
        ("Key Metrics", [
            f"High/Critical Risk Patients: {high_risk_count}",
            f"ICSR Reports Needed: {icsr_needed}",
            f"Hy's Law Positive: {hys_law_count}",
        ]),
        ("Population Summary", [
            f"Total patients on {drug_name}: {ds['total']}",
            f"Patients with adverse events: {ds['injured']}",
            f"Adverse event rate: {ds['injured']/ds['total']*100:.0f}%" if ds['total'] > 0 else "N/A",
        ]),
    ]
    if sorted_actions:
        action_lines = [f"[{a['priority']}] {a['action'].rstrip(':')} - Flagged in {a['count']}/{len(drug_mg_patients)} patients" for a in sorted_actions[:6]]
        sections.append(("Recommended Actions", action_lines))
    return _build_pdf(f"Sigveil - Drug Safety Report: {drug_name}", sections)

def generate_patient_report_pdf(patient, risk, mg_parsed, pipeline):
    """Generate a patient-level report. Always returns (bytes, ext)."""
    p_name = patient['demographics']['name']
    p_age = patient['demographics']['age']
    p_sex = patient['demographics']['sex']
    sections = [
        ("Patient Information", [
            f"Name: {p_name}  |  Age: {p_age}  |  Sex: {p_sex}",
            f"Risk Score: {risk['total_score']}% ({risk['risk_level']})",
        ]),
        ("Medications", [f"{m['name']} ({m['dose']}) - {m.get('indication', 'N/A')}{' [HEPATOTOXIC]' if m.get('hepatotoxic') else ''}" for m in patient['medications']]),
    ]
    # Score breakdown
    comp_labels = {"lab_severity": "Lab Value Deviation", "lab_trajectory": "Lab Trend Analysis", "drug_hepatotoxicity": "Drug Hepatotoxicity Risk", "clinical_symptoms": "Reported Symptoms", "risk_factors": "Patient Risk Factors"}
    score_lines = [f"{comp_labels.get(ck, ck)}: {cv.get('score', 0)}/{cv.get('max', 0)} - {cv.get('rationale', '')}" for ck, cv in risk['components'].items()]
    sections.append(("Risk Score Breakdown", score_lines))
    if mg_parsed and mg_parsed.get('summary'):
        sections.append(("MedGemma Clinical Summary", mg_parsed['summary']))
    if mg_parsed and mg_parsed.get('recommended_actions'):
        sections.append(("Recommended Actions", [f"[{a['priority']}] {a['action'].rstrip(':')}" for a in mg_parsed['recommended_actions']]))
    if mg_parsed:
        should_file = mg_parsed.get('icsr_should_file', False) or mg_parsed.get('hys_law_met', False) or risk['total_score'] >= 70
        sections.append(("ICSR Filing", [
            f"ICSR Filing Recommended: {'YES' if should_file else 'NO'}",
            mg_parsed.get('icsr_recommendation', 'No assessment available.')
        ]))
    return _build_pdf(f"Sigveil - Patient Safety Report: {p_name}", sections)

# ──────────────────────────────────────────────
# DRUG KNOWLEDGE BASE (for plain-English descriptions)
# ──────────────────────────────────────────────
DRUG_INFO = {
    "Methotrexate": "Suppresses the immune system to treat autoimmune conditions like rheumatoid arthritis",
    "Amiodarone": "Controls irregular heartbeat (arrhythmia) by stabilizing heart rhythm",
    "Lisinopril": "Lowers blood pressure by relaxing blood vessels",
    "Losartan": "Lowers blood pressure by blocking a hormone that narrows blood vessels",
    "Metformin": "Lowers blood sugar by improving the body's response to insulin",
    "Folic Acid": "Vitamin supplement that helps prevent side effects of Methotrexate",
    "Furosemide": "Removes excess fluid from the body to treat heart failure and swelling",
    "Allopurinol": "Lowers uric acid levels to prevent gout attacks",
    "Amlodipine": "Lowers blood pressure by relaxing blood vessels",
    "Tiotropium": "Opens airways to make breathing easier for COPD patients",
    "Atorvastatin": "Lowers cholesterol to reduce risk of heart disease and stroke",
}

# ──────────────────────────────────────────────
# MEDGEMMA DRUG PROFILER — AI-generated drug monitoring profiles
# User provides just the drug name → MedGemma generates the rest
# ──────────────────────────────────────────────
MEDGEMMA_DRUG_PROMPT = """You are a clinical pharmacology expert. Given a drug name, generate a structured safety monitoring profile in JSON format.

Drug name: {drug_name}

Respond with ONLY valid JSON (no markdown, no backticks):
{{
  "description": "One sentence plain-English description of what this drug does",
  "hepatotoxic": true or false,
  "hepatotoxicity_detail": "Brief explanation of liver risk",
  "primary_indication": "Main condition this drug treats",
  "drug_class": "Pharmacological class",
  "monitoring_markers": [
    {{"marker": "ALT", "upper_limit": 56, "unit": "U/L", "reason": "Why this marker matters"}},
    {{"marker": "AST", "upper_limit": 40, "unit": "U/L", "reason": "Why this marker matters"}}
  ],
  "known_interactions": ["drugs that increase risk when combined"],
  "monitoring_frequency": "How often labs should be checked"
}}"""

PRECOMPUTED_DRUG_PROFILES = {
    "sorafenib": {
        "description": "A kinase inhibitor used to treat liver cancer (hepatocellular carcinoma) and kidney cancer",
        "hepatotoxic": True, "hepatotoxicity_detail": "Known to cause hepatotoxicity including elevated transaminases and fatal hepatic failure in rare cases",
        "primary_indication": "Hepatocellular carcinoma", "drug_class": "Multi-kinase inhibitor",
        "monitoring_markers": [{"marker": "ALT", "upper_limit": 56, "unit": "U/L", "reason": "Direct hepatotoxic potential"}, {"marker": "AST", "upper_limit": 40, "unit": "U/L", "reason": "Hepatocellular injury marker"}, {"marker": "Total Bilirubin", "upper_limit": 1.2, "unit": "mg/dL", "reason": "Biliary function — elevation may indicate cholestatic injury"}],
        "known_interactions": ["Warfarin", "Doxorubicin", "Irinotecan", "CYP3A4 inhibitors"],
        "monitoring_frequency": "Every 2 weeks for first 2 months, then monthly",
    },
    "acetaminophen": {
        "description": "A common pain reliever and fever reducer available over the counter",
        "hepatotoxic": True, "hepatotoxicity_detail": "Leading cause of acute liver failure in the US. Dose-dependent hepatotoxicity above 4g/day",
        "primary_indication": "Pain relief and fever reduction", "drug_class": "Analgesic / Antipyretic",
        "monitoring_markers": [{"marker": "ALT", "upper_limit": 56, "unit": "U/L", "reason": "Primary indicator of acetaminophen-induced hepatocellular injury"}, {"marker": "AST", "upper_limit": 40, "unit": "U/L", "reason": "Rises rapidly in acute liver injury from overdose"}],
        "known_interactions": ["Alcohol", "Warfarin", "Isoniazid", "Phenytoin"],
        "monitoring_frequency": "Baseline and as needed for chronic users; immediate if overdose suspected",
    },
    "isoniazid": {
        "description": "An antibiotic used to treat and prevent tuberculosis (TB)",
        "hepatotoxic": True, "hepatotoxicity_detail": "Well-known cause of drug-induced liver injury, risk increases with age and alcohol use",
        "primary_indication": "Tuberculosis treatment and prophylaxis", "drug_class": "Antimycobacterial",
        "monitoring_markers": [{"marker": "ALT", "upper_limit": 56, "unit": "U/L", "reason": "Isoniazid hepatotoxicity typically presents as ALT elevation"}, {"marker": "AST", "upper_limit": 40, "unit": "U/L", "reason": "Hepatocellular damage marker"}],
        "known_interactions": ["Rifampin", "Pyrazinamide", "Acetaminophen", "Alcohol"],
        "monitoring_frequency": "Monthly for first 3 months, then every 3 months",
    },
    "valproic acid": {
        "description": "An anticonvulsant used to treat epilepsy, bipolar disorder, and prevent migraines",
        "hepatotoxic": True, "hepatotoxicity_detail": "Can cause fatal hepatotoxicity, especially in children under 2 and patients on multiple anticonvulsants",
        "primary_indication": "Epilepsy and seizure prevention", "drug_class": "Anticonvulsant / Mood stabilizer",
        "monitoring_markers": [{"marker": "ALT", "upper_limit": 56, "unit": "U/L", "reason": "Hepatotoxicity is a boxed warning"}, {"marker": "AST", "upper_limit": 40, "unit": "U/L", "reason": "Liver injury marker"}, {"marker": "Ammonia", "upper_limit": 35, "unit": "umol/L", "reason": "Valproic acid can cause hyperammonemia"}],
        "known_interactions": ["Lamotrigine", "Carbapenems", "Aspirin", "Topiramate"],
        "monitoring_frequency": "Baseline, then every 2-4 weeks for first 6 months",
    },
    "diclofenac": {
        "description": "A nonsteroidal anti-inflammatory drug (NSAID) used to treat pain and inflammation",
        "hepatotoxic": True, "hepatotoxicity_detail": "Higher hepatotoxicity risk than other NSAIDs. Can cause significant transaminase elevations",
        "primary_indication": "Pain and inflammation", "drug_class": "NSAID",
        "monitoring_markers": [{"marker": "ALT", "upper_limit": 56, "unit": "U/L", "reason": "Diclofenac has the highest NSAID hepatotoxicity rate"}, {"marker": "AST", "upper_limit": 40, "unit": "U/L", "reason": "Hepatocellular injury marker"}],
        "known_interactions": ["Lithium", "Methotrexate", "Warfarin", "ACE inhibitors"],
        "monitoring_frequency": "Baseline, 4-8 weeks after starting, then periodically",
    },
    "rifampin": {
        "description": "An antibiotic used to treat tuberculosis and other serious bacterial infections",
        "hepatotoxic": True, "hepatotoxicity_detail": "Hepatotoxicity increases significantly when combined with isoniazid or pyrazinamide",
        "primary_indication": "Tuberculosis", "drug_class": "Rifamycin antibiotic",
        "monitoring_markers": [{"marker": "ALT", "upper_limit": 56, "unit": "U/L", "reason": "Monitor for drug-induced hepatitis"}, {"marker": "AST", "upper_limit": 40, "unit": "U/L", "reason": "Hepatocellular injury"}, {"marker": "Total Bilirubin", "upper_limit": 1.2, "unit": "mg/dL", "reason": "Rifampin can cause conjugated hyperbilirubinemia"}],
        "known_interactions": ["Isoniazid", "Pyrazinamide", "Warfarin", "Oral contraceptives", "HIV protease inhibitors"],
        "monitoring_frequency": "Baseline, then monthly during treatment",
    },
}

def generate_drug_profile(drug_name, agent):
    """Generate drug safety profile: Live MedGemma → pre-computed → default."""
    import re as _re
    drug_key = drug_name.strip().lower()

    # 1) Live MedGemma
    if agent and agent.live_mode and agent.model:
        try:
            prompt = MEDGEMMA_DRUG_PROMPT.format(drug_name=drug_name)
            messages = [{"role": "user", "content": prompt}]
            response = agent._inference(messages)
            json_match = _re.search(r'\{[\s\S]*\}', response)
            if json_match:
                profile = json.loads(json_match.group())
                profile["_source"] = "MedGemma Live"
                return profile
        except Exception:
            pass

    # 2) Pre-computed
    if drug_key in PRECOMPUTED_DRUG_PROFILES:
        profile = PRECOMPUTED_DRUG_PROFILES[drug_key].copy()
        profile["_source"] = "Pre-computed"
        return profile

    # 3) Default
    return {
        "description": f"{drug_name} — added for monitoring. Run on GPU for full MedGemma drug profile.",
        "hepatotoxic": False, "hepatotoxicity_detail": "Unknown — requires MedGemma analysis on GPU",
        "primary_indication": "Not specified", "drug_class": "Unknown",
        "monitoring_markers": [{"marker": "ALT", "upper_limit": 56, "unit": "U/L", "reason": "Standard liver monitoring"}, {"marker": "AST", "upper_limit": 40, "unit": "U/L", "reason": "Standard liver monitoring"}],
        "known_interactions": [], "monitoring_frequency": "Per clinician guidance", "_source": "Default",
    }

# ──────────────────────────────────────────────
st.set_page_config(page_title="Sigveil · Pharmacovigilance Intelligence", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

# ──────────────────────────────────────────────
# SIGVEIL DESIGN SYSTEM — Clinical Precision
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700&family=JetBrains+Mono:wght@400;500;600;700&family=DM+Serif+Display&display=swap');

:root {
    --sv-navy: #0f172a; --sv-navy-light: #1e293b; --sv-slate: #334155;
    --sv-blue: #3b82f6; --sv-blue-light: #60a5fa; --sv-blue-bg: #eff6ff; --sv-blue-border: #bfdbfe;
    --sv-red: #dc2626; --sv-red-bg: #fef2f2; --sv-red-border: #fecaca;
    --sv-amber: #d97706; --sv-amber-bg: #fffbeb; --sv-amber-border: #fde68a;
    --sv-green: #16a34a; --sv-green-bg: #f0fdf4; --sv-green-border: #bbf7d0;
    --sv-surface: #ffffff; --sv-bg: #f8fafc; --sv-border: #e2e8f0; --sv-text: #0f172a; --sv-muted: #64748b;
    --sv-radius: 16px; --sv-radius-sm: 10px; --sv-radius-pill: 100px;
}

/* ── Force Full Width — Override Streamlit Container ── */
.stMainBlockContainer, .block-container, [data-testid="stAppViewBlockContainer"] {
    max-width: 100% !important; width: 100% !important; padding-left: 2rem !important; padding-right: 2rem !important;
}
.stApp > div, .stApp [data-testid="stAppViewContainer"] > div {
    max-width: 100% !important;
}
/* Prevent any transform scaling — SCOPED to non-Plotly elements */
.stApp .stMarkdown, .stApp .stButton {
    zoom: 1 !important;
}
/* Force sidebar width */
[data-testid="stSidebar"] { min-width: 400px !important; max-width: 400px !important; width: 400px !important; }
[data-testid="stSidebar"] > div { width: 400px !important; }
section[data-testid="stSidebar"] { min-width: 400px !important; max-width: 400px !important; width: 400px !important; }
section[data-testid="stSidebar"] > div { width: 400px !important; padding-left: 1.5rem !important; padding-right: 1.5rem !important; }

/* ── Global ── */
.stApp { background: var(--sv-bg); font-family: 'DM Sans', -apple-system, sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
div[data-testid="stDecoration"], .stDeployButton { display: none; }

/* Force all text to proper size — exclude expander internals */
.stApp p, .stApp li, .stApp span:not(.hero-title):not(.sv-hero-blue):not(.hero-sub):not(.hero-badge):not(.result-score):not(.result-label):not(.pred-value):not(.pred-label):not(.dual-value):not(.dual-title):not(.dual-label):not(.pc-name):not(.pc-meta):not(.step-title):not(.step-desc):not(.feed-title):not(.feed-icon):not(.ev-title):not(.ev-label):not(.ev-body):not(.act-title):not(.act-desc):not(.sig-title):not(.score-name):not(.score-value):not(.summary-text):not(.rationale-text):not(.icsr-label):not(.ai-disclaimer-text):not(.sv-stat-number), .stApp div[data-testid='stMarkdownContainer'] p, .stApp div[data-testid='stMarkdownContainer'] li, .stApp div[data-testid='stMarkdownContainer'] strong, .stApp div[data-testid='stMarkdownContainer'] em, .stApp div[data-testid='stMarkdownContainer'] a { font-size: 20px !important; line-height: 34px !important; font-family: 'DM Sans', sans-serif !important; }
.stMarkdown p, .stMarkdown li, .stMarkdown strong, .stMarkdown em { font-size: 20px !important; line-height: 34px !important; }
/* Sidebar stat numbers — override global font size */
.sv-stat-number { font-size: 44px !important; line-height: 1 !important; font-weight: 700 !important; color: #edc001 !important; font-family: 'DM Serif Display', serif !important; letter-spacing: 1.5px !important; }
/* Fix expander: prevent toggle icon/arrow overlap */
div[data-testid="stExpander"] details summary { font-size: 20px !important; line-height: 28px !important; padding: 12px 0 !important; display: flex !important; align-items: center !important; gap: 8px !important; }
div[data-testid="stExpander"] details summary span[data-testid="stMarkdownContainer"] p { font-size: 20px !important; }
div[data-testid="stExpander"] details summary svg { width: 20px !important; height: 20px !important; }
div[data-testid="stExpander"] details summary span[data-testid="stIconMaterial"], div[data-testid="stExpander"] details summary span[translate="no"] { font-size: 20px !important; width: 24px !important; min-width: 24px !important; height: 24px !important; display: inline-flex !important; align-items: center !important; justify-content: center !important; flex-shrink: 0 !important; overflow: hidden !important; }
.stApp h1, .stApp div[data-testid='stMarkdownContainer'] h1 { font-family: 'DM Serif Display', serif !important; font-size: 48px !important; font-weight: 400 !important; color: var(--sv-navy) !important; letter-spacing: -0.5px !important; }
.stApp h2, .stApp div[data-testid='stMarkdownContainer'] h2 { font-family: 'DM Sans', sans-serif !important; font-size: 36px !important; font-weight: 600 !important; color: var(--sv-navy) !important; }
.stApp h3, .stApp div[data-testid='stMarkdownContainer'] h3 { font-family: 'DM Sans', sans-serif !important; font-size: 28px !important; font-weight: 600 !important; color: var(--sv-navy) !important; }
[data-testid="stSidebar"] { background: var(--sv-navy) !important; }
[data-testid="stSidebar"] .stMarkdown p:not(.sv-sidebar-logo p), [data-testid="stSidebar"] .stMarkdown span:not(.sv-sidebar-logo span), [data-testid="stSidebar"] .stMarkdown li, [data-testid="stSidebar"] div[data-testid='stMarkdownContainer'] p:not(.sv-sidebar-logo p), [data-testid="stSidebar"] div[data-testid='stMarkdownContainer'] span:not(.sv-sidebar-logo span) { color: #cbd5e1 !important; font-size: 18px !important; line-height: 30px !important; }
/* Sidebar logo — nuclear override: must beat every other sidebar rule */
[data-testid="stSidebar"] .sv-sidebar-logo,
[data-testid="stSidebar"] .sv-sidebar-logo *,
[data-testid="stSidebar"] .sv-sidebar-logo div,
[data-testid="stSidebar"] .sv-sidebar-logo p,
[data-testid="stSidebar"] .sv-sidebar-logo span,
[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] .sv-sidebar-logo,
[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] .sv-sidebar-logo *,
section[data-testid="stSidebar"] .sv-sidebar-logo,
section[data-testid="stSidebar"] .sv-sidebar-logo * {
    font-family: 'DM Serif Display', serif !important;
    font-size: 76px !important;
    font-weight: 400 !important;
    color: #ffffff !important;
    line-height: 86px !important;
    letter-spacing: -1px !important;
}
[data-testid="stSidebar"] .stCaption p { color: #64748b !important; font-size: 14px !important; }
.stSelectbox label, .stSelectbox label p, .stTextInput label, .stTextInput label p, .stNumberInput label, .stTextArea label, .stTextArea label p, .stCheckbox label span, .stCheckbox label span p, .stRadio label span, .stRadio label div span { font-size: 19px !important; font-weight: 500 !important; color: var(--sv-slate) !important; }
div[data-testid="stExpander"] summary span:not([data-testid="stIconMaterial"]):not([translate="no"]), div[data-testid="stExpander"] summary p { font-size: 20px !important; font-weight: 600 !important; }
.stTabs [data-baseweb="tab-list"] { gap: 0; border-bottom: 2px solid var(--sv-border); }
.stTabs [data-baseweb="tab"], .stTabs [data-baseweb="tab"] span, .stTabs [data-baseweb="tab"] div { font-family: 'DM Sans', sans-serif !important; font-size: 19px !important; padding: 16px 32px !important; font-weight: 500 !important; color: var(--sv-muted) !important; }
.stTabs [aria-selected="true"] { color: var(--sv-blue) !important; border-bottom: 3px solid var(--sv-blue) !important; font-weight: 600 !important; }
div[data-baseweb="select"] span, div[data-baseweb="select"] div { font-size: 19px !important; }

/* ── Buttons ── */
.stButton > button, .stButton > button span, .stButton > button p { font-family: 'DM Sans', sans-serif !important; font-size: 19px !important; padding: 10px 28px !important; font-weight: 600 !important; border-radius: var(--sv-radius-sm) !important; box-shadow: 0 1px 3px rgba(15,23,42,0.08) !important; border: 1px solid var(--sv-border) !important; transition: all 0.2s ease !important; letter-spacing: 0.01em !important; }
.stButton > button:hover { box-shadow: 0 4px 12px rgba(15,23,42,0.12) !important; transform: translateY(-1px) !important; }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] { background: var(--sv-navy) !important; color: white !important; border: none !important; }
.stFormSubmitButton > button { background: var(--sv-navy) !important; color: white !important; border-radius: var(--sv-radius-sm) !important; font-weight: 600 !important; box-shadow: 0 1px 3px rgba(15,23,42,0.08) !important; }

/* ── Download Buttons — Navy ── */
.stDownloadButton > button, .stDownloadButton > button span, .stDownloadButton > button p { background: var(--sv-navy) !important; color: white !important; border: none !important; font-family: 'DM Sans', sans-serif !important; font-size: 19px !important; font-weight: 600 !important; padding: 14px 32px !important; border-radius: var(--sv-radius-sm) !important; box-shadow: 0 2px 8px rgba(15,23,42,0.15) !important; transition: all 0.2s ease !important; }
.stDownloadButton > button:hover { box-shadow: 0 4px 16px rgba(15,23,42,0.25) !important; transform: translateY(-1px) !important; background: #1e293b !important; }

/* ── Hero ── */
.hero { background: var(--sv-navy); border-radius: var(--sv-radius); padding: 64px 72px; margin-bottom: 32px; position: relative; overflow: hidden; }
.hero::before { content: ''; position: absolute; top: -40%; right: -10%; width: 600px; height: 600px; background: radial-gradient(circle, rgba(59,130,246,0.15) 0%, transparent 70%); border-radius: 50%; }
.hero::after { content: ''; position: absolute; bottom: -30%; left: 20%; width: 400px; height: 400px; background: radial-gradient(circle, rgba(59,130,246,0.08) 0%, transparent 70%); border-radius: 50%; }
.hero-badge { display: inline-flex; align-items: center; gap: 8px; background: rgba(59,130,246,0.15); border: 1px solid rgba(59,130,246,0.3); color: var(--sv-blue-light); font-family: 'JetBrains Mono', monospace; font-size: 14px !important; font-weight: 500; padding: 8px 20px; border-radius: var(--sv-radius-pill); margin-bottom: 24px; letter-spacing: 0.02em; }
.hero-title { font-family: 'DM Serif Display', serif !important; font-size: 64px !important; font-weight: 400 !important; color: #ffffff !important; line-height: 72px !important; margin-bottom: 16px; letter-spacing: -1px; }
.hero-title span, .sv-hero-blue { color: var(--sv-blue-light) !important; font-size: 64px !important; }
.hero-sub { font-family: 'DM Sans', sans-serif !important; font-size: 20px !important; color: #94a3b8 !important; line-height: 32px !important; }

/* ── AI Disclaimer ── */
.ai-disclaimer { background: var(--sv-blue-bg); border: 1px solid var(--sv-blue-border); border-radius: var(--sv-radius-sm); padding: 14px 20px; margin-bottom: 28px; display: flex; align-items: center; gap: 14px; }
.ai-disclaimer-text { font-size: 18px !important; color: var(--sv-slate); line-height: 24px; }

/* ── Steps ── */
.step-header { display: flex; align-items: center; gap: 18px; margin: 40px 0 24px 0; }
.step-number { background: var(--sv-navy); color: #fff; font-family: 'DM Sans', sans-serif; font-weight: 700; font-size: 18px; width: 44px; height: 44px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
.step-title { font-family: 'DM Sans', sans-serif; font-size: 28px !important; font-weight: 600; color: var(--sv-navy); }
.step-desc { font-size: 20px !important; color: var(--sv-muted); margin-top: 2px; }

/* ── Cards ── */
.sv-card { background: var(--sv-surface); border: 1px solid var(--sv-border); border-radius: var(--sv-radius); padding: 32px; box-shadow: 0 1px 3px rgba(15,23,42,0.04); }
.patient-card { background: var(--sv-surface); border: 1px solid var(--sv-border); border-radius: var(--sv-radius); padding: 32px; box-shadow: 0 1px 3px rgba(15,23,42,0.04); margin: 16px 0; }
.pc-name { font-family: 'DM Serif Display', serif; font-size: 36px !important; font-weight: 400; color: var(--sv-navy); margin-bottom: 6px; }
.pc-meta { font-size: 18px !important; color: var(--sv-muted); }

/* ── Feed Cards (CSS Grid) ── */
.feed-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 20px; margin: 16px 0; align-items: stretch; }
.feed-card { background: var(--sv-surface); border: 1px solid var(--sv-border); border-radius: var(--sv-radius); padding: 28px; box-shadow: 0 1px 3px rgba(15,23,42,0.04); }
.feed-icon { font-size: 28px; margin-bottom: 14px; }
.feed-title { font-family: 'DM Sans', sans-serif; font-size: 20px !important; font-weight: 600; color: var(--sv-navy); margin-bottom: 14px; }
.feed-content { font-size: 18px !important; color: var(--sv-slate); line-height: 30px; }
.feed-highlight { background: var(--sv-red-bg); border: 1px solid var(--sv-red-border); border-radius: 8px; padding: 10px 16px; font-family: 'JetBrains Mono', monospace; font-size: 18px !important; font-weight: 500; color: var(--sv-red); display: inline-block; margin: 4px 2px; }
.feed-normal { background: var(--sv-bg); border: 1px solid var(--sv-border); border-radius: 8px; padding: 10px 16px; font-family: 'JetBrains Mono', monospace; font-size: 18px !important; color: var(--sv-slate); display: inline-block; margin: 4px 2px; }

/* ── Result ── */
.result-hero { border-radius: var(--sv-radius); padding: 48px; text-align: center; margin: 24px 0; }
.result-score { font-family: 'DM Serif Display', serif; font-size: 96px !important; font-weight: 400; line-height: 1; margin-bottom: 12px; }
.result-label { font-family: 'DM Sans', sans-serif; font-size: 24px !important; font-weight: 600; margin-bottom: 12px; letter-spacing: 0.05em; }
.result-desc { font-size: 18px !important; color: var(--sv-muted); max-width: 600px; margin: 0 auto; line-height: 28px; }

/* ── Dual Score ── */
.dual-score { background: var(--sv-surface); border: 1px solid var(--sv-border); border-radius: var(--sv-radius); padding: 28px; margin: 16px 0; box-shadow: 0 1px 3px rgba(15,23,42,0.04); }
.dual-title { font-family: 'JetBrains Mono', monospace; font-size: 13px !important; font-weight: 600; color: var(--sv-muted); margin-bottom: 12px; text-transform: uppercase; letter-spacing: 1px; }
.dual-value { font-family: 'DM Serif Display', serif; font-size: 52px !important; font-weight: 400; line-height: 1; }
.dual-label { font-size: 20px !important; font-weight: 600; margin-top: 8px; }
.dual-badge { display: inline-flex; padding: 6px 16px; border-radius: var(--sv-radius-pill); font-size: 15px !important; font-weight: 600; margin-top: 12px; letter-spacing: 0.02em; }

/* ── Prediction ── */
.pred-box { background: var(--sv-surface); border: 1px solid var(--sv-border); border-radius: var(--sv-radius); padding: 28px; text-align: center; box-shadow: 0 1px 3px rgba(15,23,42,0.04); }
.pred-value { font-family: 'DM Serif Display', serif; font-size: 48px !important; font-weight: 400; line-height: 1; }
.pred-label { font-family: 'JetBrains Mono', monospace; font-size: 12px !important; font-weight: 600; color: var(--sv-muted); text-transform: uppercase; letter-spacing: 1px; margin-top: 14px; }

/* ── Evidence ── */
.ev-card { background: var(--sv-surface); border: 1px solid var(--sv-border); border-radius: var(--sv-radius); padding: 28px; margin: 14px 0; box-shadow: 0 1px 3px rgba(15,23,42,0.04); }
.ev-card-critical { border-left: 4px solid var(--sv-red); background: var(--sv-red-bg); }
.ev-card-warning { border-left: 4px solid var(--sv-amber); background: var(--sv-amber-bg); }
.ev-card-info { border-left: 4px solid var(--sv-blue); background: var(--sv-blue-bg); }
.ev-card-success { border-left: 4px solid var(--sv-green); background: var(--sv-green-bg); }
.ev-label { font-family: 'JetBrains Mono', monospace; font-size: 12px !important; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 10px; }
.ev-label-c { color: var(--sv-red); } .ev-label-w { color: var(--sv-amber); } .ev-label-i { color: var(--sv-blue); } .ev-label-g { color: var(--sv-green); }
.ev-title { font-family: 'DM Sans', sans-serif; font-size: 20px !important; font-weight: 600; color: var(--sv-navy); margin-bottom: 8px; }
.ev-body { font-size: 20px !important; color: var(--sv-slate); line-height: 34px !important; }

/* ── Score Bars ── */
.score-row { display: flex; align-items: center; gap: 16px; margin: 14px 0; }
.score-name { font-size: 20px !important; font-weight: 500; color: var(--sv-navy); min-width: 300px; }
.score-track { flex: 1; height: 36px; background: var(--sv-bg); border: 1px solid var(--sv-border); border-radius: var(--sv-radius-sm); overflow: hidden; }
.score-fill { height: 100%; border-radius: var(--sv-radius-sm); display: flex; align-items: center; padding-left: 14px; font-family: 'JetBrains Mono', monospace; font-size: 16px !important; font-weight: 600; color: white; min-width: fit-content; }
.score-value { font-family: 'JetBrains Mono', monospace; font-weight: 700; font-size: 20px !important; min-width: 80px; text-align: right; white-space: nowrap; }

/* ── Actions ── */
.action-card { background: var(--sv-surface); border: 1px solid var(--sv-border); border-radius: var(--sv-radius-sm); padding: 20px 24px; margin: 10px 0; display: flex; align-items: flex-start; gap: 16px; }
.action-card-im { border-left: 4px solid var(--sv-red); background: var(--sv-red-bg); }
.action-card-ur { border-left: 4px solid var(--sv-amber); background: var(--sv-amber-bg); }
.action-card-rt { border-left: 4px solid var(--sv-blue); background: var(--sv-blue-bg); }
.act-title { font-size: 22px !important; font-weight: 600; color: var(--sv-navy); }
.act-desc { font-size: 19px !important; color: var(--sv-muted); margin-top: 4px; line-height: 30px; }

/* ── Signal Bars ── */
.sig-card { background: var(--sv-surface); border: 1px solid var(--sv-border); border-radius: var(--sv-radius); padding: 32px; margin: 14px 0; }
.sig-title { font-family: 'DM Sans', sans-serif; font-size: 22px !important; font-weight: 600; margin-bottom: 16px; }
.sig-row { display: flex; align-items: center; gap: 16px; margin: 10px 0; }
.sig-label { font-size: 19px !important; color: var(--sv-muted); min-width: 220px; }
.sig-track { flex: 1; height: 40px; background: var(--sv-bg); border: 1px solid var(--sv-border); border-radius: var(--sv-radius-sm); overflow: hidden; }
.sig-fill { height: 100%; border-radius: var(--sv-radius-sm); display: flex; align-items: center; padding-left: 14px; font-family: 'JetBrains Mono', monospace; font-size: 18px !important; font-weight: 600; color: white; }
.sig-fill-red { background: var(--sv-red); } .sig-fill-blue { background: var(--sv-blue); }

/* ── Pulse Animation for CRITICAL scores ── */
@keyframes pulse-glow { 0%, 100% { box-shadow: 0 0 20px rgba(220,38,38,0.15); } 50% { box-shadow: 0 0 40px rgba(220,38,38,0.35); } }
.result-hero-critical { animation: pulse-glow 2.5s ease-in-out infinite; }

/* ── Tab Scrolling Fix — prevent truncation ── */
.stTabs [data-baseweb="tab-list"] { overflow-x: auto !important; flex-wrap: nowrap !important; -webkit-overflow-scrolling: touch; scrollbar-width: thin; }
.stTabs [data-baseweb="tab"] { white-space: nowrap !important; flex-shrink: 0 !important; }

/* ── Responsive Feed Grid ── */
@media (max-width: 1200px) {
    .feed-grid-4 { grid-template-columns: 1fr 1fr !important; }
}

/* ── Image Thumbnail Styles ── */
.img-thumb-grid { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
.img-thumb { width: 80px; height: 60px; border-radius: 6px; object-fit: cover; border: 1px solid var(--sv-border); }

/* ── Onboarding hint ── */
.onboard-hint { background: var(--sv-blue-bg); border: 1px solid var(--sv-blue-border); border-radius: var(--sv-radius-sm); padding: 16px 20px; margin-bottom: 20px; }

/* ── ICSR ── */
.icsr-row { display: flex; gap: 20px; padding: 14px 0; border-bottom: 1px solid var(--sv-border); font-size: 20px !important; }
.icsr-label { font-weight: 600; color: var(--sv-muted); min-width: 240px; font-size: 20px !important; }

/* ── Rationale ── */
.rationale-card { background: var(--sv-blue-bg); border: 1px solid var(--sv-blue-border); border-radius: var(--sv-radius); padding: 28px; margin: 14px 0; }
.rationale-badge { background: var(--sv-navy); color: white; font-size: 13px !important; font-weight: 600; padding: 6px 16px; border-radius: var(--sv-radius-pill); letter-spacing: 0.02em; }
.rationale-text { font-size: 17px !important; color: var(--sv-slate); line-height: 28px; margin-top: 14px; }

/* ── Summary ── */
.summary-box { background: var(--sv-bg); border: 1px solid var(--sv-border); border-radius: var(--sv-radius-sm); padding: 20px 24px; margin: 14px 0; }
.summary-text { font-size: 20px !important; color: var(--sv-slate); line-height: 26px; }

/* ── Status Pill ── */
.status-pill { display: inline-flex; align-items: center; padding: 8px 20px; border-radius: var(--sv-radius-pill); font-family: 'DM Sans', sans-serif; font-size: 14px !important; font-weight: 600; letter-spacing: 0.03em; }
/* ══════════════════════════════════════════════
   TYPOGRAPHIC HIERARCHY — Proper scale per role
   ══════════════════════════════════════════════ */

/* --- TIER 1: Display/Hero (biggest, for impact) --- */
.hero-title { font-size: 76px !important; line-height: 86px !important; }
.hero-title span, .sv-hero-blue { font-size: 76px !important; }
.result-score { font-size: 112px !important; }
.dual-value { font-size: 64px !important; }
.pred-value { font-size: 60px !important; }

/* --- TIER 2: Page titles / Patient name (large, for identification) --- */
.pc-name { font-size: 44px !important; line-height: 54px !important; }
.stApp h1, div[data-testid="stMarkdownContainer"] h1, .stMarkdown h1 {
    font-size: 48px !important; line-height: 58px !important; font-family: 'DM Serif Display', serif !important; }
.step-title { font-size: 34px !important; }
.result-label { font-size: 30px !important; letter-spacing: 0.05em !important; }

/* --- TIER 3: Section headings (medium-large, for structure) --- */
.stApp h2, div[data-testid="stMarkdownContainer"] h2, .stMarkdown h2 {
    font-size: 36px !important; line-height: 46px !important; font-weight: 600 !important; }
.stApp h3, div[data-testid="stMarkdownContainer"] h3, .stMarkdown h3 {
    font-size: 28px !important; line-height: 38px !important; font-weight: 600 !important; }
.feed-title { font-size: 24px !important; line-height: 32px !important; }
.ev-title { font-size: 24px !important; }
.sig-title { font-size: 26px !important; }
.act-title { font-size: 22px !important; }

/* --- TIER 4: Body text / Content (readable, for information) --- */
.stApp p, .stMarkdown p, .stMarkdown span,
div[data-testid="stMarkdownContainer"] p,
div[data-testid="stMarkdownContainer"] span,
div[data-testid="stMarkdownContainer"] li,

div[data-testid="stMarkdownContainer"] strong,
div[data-testid="stMarkdownContainer"] em,
div[data-testid="stMarkdownContainer"] a,
.element-container p, .element-container span {
    font-size: 20px !important; line-height: 34px !important;
    font-family: 'DM Sans', -apple-system, sans-serif !important; }
.stApp li { font-size: 20px !important; line-height: 34px !important; }
.ev-body { font-size: 20px !important; line-height: 34px !important; }
.result-desc { font-size: 22px !important; line-height: 34px !important; }
.act-desc { font-size: 19px !important; line-height: 30px !important; }
.rationale-text { font-size: 20px !important; line-height: 34px !important; }
.pc-meta { font-size: 22px !important; }
.step-desc { font-size: 20px !important; }
.hero-sub { font-size: 20px !important; line-height: 32px !important; }
.dual-label { font-size: 20px !important; }
.summary-text { font-size: 20px !important; line-height: 34px !important; }
.ai-disclaimer-text { font-size: 18px !important; line-height: 30px !important; }

/* --- TIER 5: Interactive elements (slightly smaller, for UI controls) --- */
.stSelectbox label, .stTextInput label, .stNumberInput label,
.stTextArea label, .stCheckbox label, .stRadio label,
.stSelectbox label p, .stCheckbox label span,
.stCheckbox label span p, .stRadio label span,
.stRadio label span p, .stRadio label div span {
    font-size: 19px !important; line-height: 30px !important; }
div[data-baseweb="select"] span { font-size: 19px !important; }
div[data-baseweb="select"] > div { min-height: 54px !important; }
input, textarea, select { font-size: 19px !important; }
.stTabs [data-baseweb="tab"],
.stTabs [data-baseweb="tab"] div,
.stTabs [data-baseweb="tab"] span,
button[data-baseweb="tab"] { font-size: 19px !important; padding: 16px 32px !important; }
.stButton > button, .stButton > button span,
.stFormSubmitButton > button, .stFormSubmitButton > button span {
    font-size: 19px !important; padding: 14px 32px !important; min-height: 56px !important; }
div[data-testid="stExpander"] summary span:not([data-testid="stIconMaterial"]):not([translate="no"]) { font-size: 20px !important; }
div[data-testid="stSlider"] label,
div[data-testid="stSlider"] span,
div[data-testid="stSlider"] div[data-testid="stMarkdownContainer"] p { font-size: 19px !important; }
div[data-testid="stFileUploader"] p, div[data-testid="stFileUploader"] span {
    font-size: 18px !important; }
div[data-testid="stAlert"] p, div[data-testid="stAlert"] span { font-size: 19px !important; }

/* --- TIER 6: Data values / Monospace (for numbers, scores, codes) --- */
.feed-highlight { font-size: 18px !important; padding: 10px 16px !important; font-family: 'JetBrains Mono', monospace !important; }
.feed-normal { font-size: 18px !important; padding: 10px 16px !important; font-family: 'JetBrains Mono', monospace !important; }
.feed-content { font-size: 18px !important; line-height: 30px !important; }
.score-name { font-size: 20px !important; min-width: 300px !important; }
.score-value { font-size: 20px !important; font-family: 'JetBrains Mono', monospace !important; }
.score-fill { font-size: 16px !important; font-family: 'JetBrains Mono', monospace !important; }
.sig-label { font-size: 19px !important; min-width: 220px !important; }
.sig-fill { font-size: 18px !important; font-family: 'JetBrains Mono', monospace !important; }
.icsr-row { font-size: 20px !important; }
.icsr-label { font-size: 20px !important; min-width: 240px !important; }
.step-number { font-size: 22px !important; width: 52px !important; height: 52px !important; }

/* --- TIER 7: Labels / Caps (smallest, for metadata) --- */
.ev-label { font-size: 14px !important; font-family: 'JetBrains Mono', monospace !important; letter-spacing: 1.2px !important; }
.dual-title { font-size: 14px !important; font-family: 'JetBrains Mono', monospace !important; letter-spacing: 1.2px !important; }
.pred-label { font-size: 14px !important; font-family: 'JetBrains Mono', monospace !important; letter-spacing: 1.2px !important; }
.hero-badge { font-size: 16px !important; font-family: 'JetBrains Mono', monospace !important; }
.dual-badge { font-size: 15px !important; }
.rationale-badge { font-size: 15px !important; }
.status-pill { font-size: 16px !important; }

/* --- SIDEBAR (dark theme, slightly smaller) — excludes .sv-sidebar-logo --- */
[data-testid="stSidebar"] p:not(.sv-sidebar-logo p), [data-testid="stSidebar"] span:not(.sv-sidebar-logo span),
[data-testid="stSidebar"] div:not(.sv-sidebar-logo):not(.sv-sidebar-logo *), [data-testid="stSidebar"] li,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] a,
[data-testid="stSidebar"] .stMarkdown p:not(.sv-sidebar-logo p),
[data-testid="stSidebar"] .stMarkdown span,
[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] p:not(.sv-sidebar-logo p),
[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] span {
    font-size: 18px !important; line-height: 30px !important; }
[data-testid="stSidebar"] .stCaption p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    font-size: 15px !important; line-height: 24px !important; }

</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# DATA
# ──────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_data():
    with open("data/patients.json") as f: return json.load(f)
@st.cache_data(ttl=300)
def load_mg():
    return load_and_parse_medgemma("data/medgemma_outputs.json")

data = load_data()
medgemma = load_mg()
patients = data["patients"]
faers = data["faers_reference_data"]

# ── Initialize Agentic Pipeline ──
@st.cache_resource
def init_agent():
    return SigveilAgent(precomputed_path="data/medgemma_outputs.json")

agent = init_agent()

def risk_color(level):
    return {"CRITICAL":"#dc2626","HIGH":"#d97706","MODERATE":"#d97706","LOW":"#16a34a"}.get(level,"#64748b")

def risk_bg(level):
    return {"CRITICAL":"#fef2f2","HIGH":"#fffbeb","MODERATE":"#fffbeb","LOW":"#f0fdf4"}.get(level,"#f8fafc")

def risk_border(level):
    return {"CRITICAL":"#fecaca","HIGH":"#fde68a","MODERATE":"#fde68a","LOW":"#bbf7d0"}.get(level,"#dadce0")

def prob_color(p):
    if p >= 0.7: return "#dc2626"
    if p >= 0.4: return "#d97706"
    return "#16a34a"

# Action context map: what each action means for the PATIENT's wellbeing
ACTION_CONTEXT = {
    "Stop Methotrexate": "Discontinue this medication to prevent further liver damage to the patient",
    "Clinical Assessment": "Schedule an urgent clinical evaluation to assess the patient's current condition",
    "Patient Education": "Inform the patient about warning signs of liver injury (fatigue, nausea, yellowing skin)",
    "Review Amiodarone": "Evaluate whether this heart medication is contributing to the patient's liver problems",
    "Further Investigation": "Order additional tests (imaging, specialist referral) to understand the full extent of injury",
    "Consider Amiodarone Discontinuation": "Weigh the risks of stopping this heart medication against ongoing liver damage",
    "Monitor Liver Function": "Increase the frequency of blood tests to track liver enzyme levels",
    "Hepatology Referral": "Refer the patient to a liver specialist for expert evaluation",
    "Dose Adjustment": "Reduce the medication dose to lower the risk of further liver injury",
}

# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("""<div class="sv-sidebar-logo" style="font-family: 'DM Serif Display', serif !important; font-size: 76px !important; font-weight: 400 !important; color: #ffffff !important; line-height: 86px !important; letter-spacing: -1px !important;">🛡️ Sigveil</div>""", unsafe_allow_html=True)
    st.markdown('<div style="font-size:15px; color:#94a3b8; margin-top:4px; letter-spacing:0.05em; text-transform:uppercase;">Post-Market Drug Surveillance</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:13px; color:#60a5fa; margin-top:8px; line-height:20px;">The first open-source PV tool combining deterministic rule engines with MedGemma multimodal AI for continuous drug safety monitoring.</div>', unsafe_allow_html=True)
    st.divider()
    
    # THE PROBLEM — lead with mission
    st.markdown("""
    <div style="margin-bottom:20px;">
        <div style="font-size:12px; font-weight:600; color:#f87171; text-transform:uppercase; letter-spacing:2px; margin-bottom:16px;">⚠️ Why This Matters</div>
        <div style="display:flex; gap:10px; margin-bottom:14px; align-items:baseline;">
            <span style="font-family:'JetBrains Mono',monospace; color:#edc001; font-weight:700; font-size:0.95rem; min-width:64px; flex-shrink:0;">94%</span>
            <span style="color:#94a3b8; font-size:0.92rem; line-height:1.5;">of adverse drug reactions go unreported — safety signals hide in fragmented EHR data<br><em style="color:#60a5fa; font-size:0.78rem;"><a href="https://pubmed.ncbi.nlm.nih.gov/16689555/" target="_blank" style="color:#60a5fa; text-decoration:none;">Hazell & Shakir 2006, Drug Safety</a></em></span>
        </div>
        <div style="display:flex; gap:10px; margin-bottom:14px; align-items:baseline;">
            <span style="font-family:'JetBrains Mono',monospace; color:#edc001; font-weight:700; font-size:0.95rem; min-width:64px; flex-shrink:0;">250K+</span>
            <span style="color:#94a3b8; font-size:0.92rem; line-height:1.5;">deaths per year — ADEs are now the 3rd leading cause of death in the US<br><em style="color:#60a5fa; font-size:0.78rem;"><a href="https://www.prnewswire.com/news-releases/americas-silent-epidemic-worsens-adverse-drug-events-now-the-third-leading-cause-of-death-302408765.html" target="_blank" style="color:#60a5fa; text-decoration:none;">ASP Third Cause Campaign, March 2025</a></em></span>
        </div>
        <div style="display:flex; gap:10px; margin-bottom:14px; align-items:baseline;">
            <span style="font-family:'JetBrains Mono',monospace; color:#edc001; font-weight:700; font-size:0.95rem; min-width:64px; flex-shrink:0;">$40M+</span>
            <span style="color:#94a3b8; font-size:0.92rem; line-height:1.5;">per hospital per year treating drug complications · 15-20% of operating budget<br><em style="color:#60a5fa; font-size:0.78rem;"><a href="https://bmchealthservres.biomedcentral.com/articles/10.1186/1472-6963-14-73" target="_blank" style="color:#60a5fa; text-decoration:none;">BMC Health Services Research 2014</a> · <a href="https://www.definitivehc.com/blog/revenue-trends-at-u.s.-hospitals" target="_blank" style="color:#60a5fa; text-decoration:none;">Definitive Healthcare 2023</a></em></span>
        </div>
        <div style="border-top:1px solid rgba(96,165,250,0.15); margin-top:18px; padding-top:14px;">
            <div style="font-size:12px; font-weight:600; color:#60a5fa; text-transform:uppercase; letter-spacing:2px; margin-bottom:10px;">💊 What Sigveil Does</div>
            <div style="font-size:13px; color:#94a3b8; line-height:20px;">Continuously monitors patient labs, medications, clinical notes & images across your drug portfolio — detecting adverse reaction signals that manual reporting misses, comparing rates against national FAERS baselines, and auto-generating ICSR reports before harm escalates.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    st.divider()
    
    # Agent mode indicator — technical detail, below the mission
    agent_status = agent.get_status()
    st.markdown(f'<div style="font-size:14px; font-weight:600; color:{agent_status["color"]}; margin-bottom:4px;">{agent_status["label"]}</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:12px; color:#94a3b8; line-height:18px; margin-bottom:12px;">{agent_status["detail"]}</div>', unsafe_allow_html=True)
    st.divider()
    
    # Onboarding hint
    st.markdown('<div style="font-size:12px; font-weight:600; color:#60a5fa; text-transform:uppercase; letter-spacing:1px;">👋 Quick Start</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:14px; color:#94a3b8; line-height:22px; margin-top:6px;">1. Select <strong style="color:#e2e8f0;">Amiodarone</strong> from the drug list<br>2. Review the population dashboard & MedGemma assessment<br>3. Drill into <strong style="color:#e2e8f0;">Robert Chen</strong> for patient-level analysis<br>4. Click <strong style="color:#e2e8f0;">Run Full MedGemma Analysis</strong></div>', unsafe_allow_html=True)
    st.divider()
    
    st.markdown('<div style="font-size:12px; font-weight:600; color:#60a5fa; text-transform:uppercase; letter-spacing:1px;">Scoring Formula</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:15px; color:#94a3b8; line-height:26px; margin-top:8px;">
        Lab value deviation: <strong style="color:#e2e8f0;">0–30 pts</strong><br>
        Lab trend analysis: <strong style="color:#e2e8f0;">0–20 pts</strong><br>
        Drug hepatotoxicity risk: <strong style="color:#e2e8f0;">0–25 pts</strong><br>
        Reported symptoms: <strong style="color:#e2e8f0;">0–15 pts</strong><br>
        Patient risk factors: <strong style="color:#e2e8f0;">0–10 pts</strong><br><br>
        <span style="color:#e2e8f0;">≥70 = CRITICAL · ≥50 = HIGH<br>
        ≥30 = MODERATE · &lt;30 = LOW</span>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    st.markdown('<div style="font-size:11px; color:#64748b; line-height:18px;">🔒 Architecture designed for HIPAA compliance with PHI de-identification pipeline.</div>', unsafe_allow_html=True)

# ──────────────────────────────────────────────
# HERO
# ──────────────────────────────────────────────
total_monitored = len(patients) + len(st.session_state.get("custom_patients", []))
st.markdown(f"""
<div class="hero">
    <div class="hero-badge" style="font-size:16px;line-height:24px;font-family:JetBrains Mono,monospace;">⚡ Powered by MedGemma 1.5 4B · Monitoring {total_monitored} patients</div>
    <div class="hero-title" style="font-family:DM Serif Display,serif;font-size:76px;line-height:86px;font-weight:400;color:#fff;letter-spacing:-1px;">Post-market drug surveillance<br><div style="font-size:76px;color:#60a5fa;font-family:DM Serif Display,serif;line-height:86px;font-weight:400;">powered by MedGemma.</div></div>
    <div class="hero-sub" style="font-size:20px;line-height:32px;color:#94a3b8;font-family:DM Sans,sans-serif;">AI-powered pharmacovigilance — continuously monitoring patient populations for adverse drug reactions by analyzing labs, medications, clinical notes & images. Currently demonstrating with drug-induced liver injury, the #1 cause of post-market drug withdrawals.</div>
</div>
""", unsafe_allow_html=True)

# ── AI DISCLAIMER ──
st.markdown("""
<div class="ai-disclaimer">
    <div class="ai-disclaimer-icon">ℹ️</div>
    <div class="ai-disclaimer-text" style="font-size:18px;color:#334155;line-height:30px;font-family:DM Sans,sans-serif;"><strong>AI-Assisted Post-Market Drug Surveillance — Agentic Pipeline.</strong> Sigveil uses a 5-step agentic workflow powered by MedGemma 1.5 4B for text and multimodal image analysis to detect adverse drug reactions across monitored patient populations. All outputs require independent clinician review before clinical action. Not intended as a substitute for professional medical judgment. When no GPU is available, analysis uses pre-computed MedGemma outputs generated via Kaggle T4 notebook. Synthetic patient data — not for clinical use.</div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# INITIALIZE DATA
# ══════════════════════════════════════════════
if "custom_patients" not in st.session_state:
    st.session_state.custom_patients = []

all_patients = patients + st.session_state.custom_patients
for p in all_patients:
    if "clinical_images" not in p:
        p["clinical_images"] = []

if "uploaded_images" not in st.session_state:
    st.session_state.uploaded_images = {}

# ══════════════════════════════════════════════
# STEP 1: SELECT A DRUG TO INVESTIGATE
# ══════════════════════════════════════════════
st.markdown('<div class="step-header"><div class="step-number" style="font-size:22px;width:52px;height:52px;">1</div><div><div class="step-title" style="font-size:34px;font-weight:600;color:#0f172a;font-family:DM Sans,sans-serif;">Select a Drug to Investigate</div><div class="step-desc" style="font-size:20px;color:#64748b;font-family:DM Sans,sans-serif;">Choose a drug from your monitored portfolio to review its safety profile across the patient population</div></div></div>', unsafe_allow_html=True)

# Collect drug stats across all patients
drug_stats = {}
for p in all_patients:
    p_risk = calculate_patient_risk(p, faers)
    p_alt = p["lab_history"][-1]["results"].get("ALT", {}).get("value", 0)
    p_ast = p["lab_history"][-1]["results"].get("AST", {}).get("value", 0)
    for m in p["medications"]:
        nm = m["name"]
        if nm not in drug_stats:
            drug_stats[nm] = {"total": 0, "injured": 0, "patients": [], "hepatotoxic": m.get("hepatotoxic", False), "indication": m.get("indication", ""), "patient_objects": []}
        drug_stats[nm]["total"] += 1
        if p_alt > 56:
            drug_stats[nm]["injured"] += 1
        drug_stats[nm]["patients"].append({"name": p["demographics"]["name"], "id": p["id"], "alt": p_alt, "ast": p_ast, "risk": p_risk["risk_level"], "score": p_risk["total_score"]})
        drug_stats[nm]["patient_objects"].append(p)

drug_names = list(drug_stats.keys())

# ── Merge custom-added drugs into dropdown ──
if "custom_drugs" not in st.session_state:
    st.session_state.custom_drugs = {}
for cd_name, cd_prof in st.session_state.custom_drugs.items():
    if cd_name not in drug_names:
        drug_names.append(cd_name)
    if cd_name not in drug_stats:
        drug_stats[cd_name] = {"total": 0, "injured": 0, "patients": [], "hepatotoxic": cd_prof.get("hepatotoxic", False), "indication": cd_prof.get("primary_indication", ""), "patient_objects": []}
    if cd_name not in DRUG_INFO:
        DRUG_INFO[cd_name] = cd_prof.get("description", "")

selected_drug = st.selectbox("Select a drug:", ["— Select a drug to investigate —"] + drug_names, key="drug_main_select", label_visibility="collapsed")

# ── Add Drug to Monitor ──
with st.expander("➕ Add a new drug to your monitoring portfolio", expanded=False):
    st.markdown("""
    <div style="background:#eff6ff;border:1px solid #bfdbfe;border-radius:10px;padding:14px 18px;margin-bottom:14px;">
        <div style="font-size:16px;line-height:26px;color:#334155;font-family:DM Sans,sans-serif;">
            <strong>How it works:</strong> Enter the drug name → MedGemma generates the full safety monitoring profile 
            (hepatotoxicity risk, lab markers to track, drug interactions, monitoring schedule). 
            On GPU, this runs live. Without GPU, Sigveil uses pre-computed profiles for common drugs.
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.form("add_drug_form", clear_on_submit=True):
        adc1, adc2 = st.columns([3, 1])
        with adc1:
            new_drug_name = st.text_input("Drug name", placeholder="e.g., Sorafenib, Isoniazid, Valproic Acid, Diclofenac...", label_visibility="collapsed")
        with adc2:
            add_drug_go = st.form_submit_button("🧠 Generate Profile", type="primary", use_container_width=True)

    if add_drug_go and new_drug_name and new_drug_name.strip():
        clean_name = new_drug_name.strip().title()
        if clean_name in drug_names or clean_name in st.session_state.custom_drugs:
            st.warning(f"⚠️ **{clean_name}** is already being monitored.")
        else:
            with st.spinner(f"🧠 MedGemma generating safety profile for {clean_name}..."):
                profile = generate_drug_profile(clean_name, agent)
                time.sleep(0.3)

            st.session_state.custom_drugs[clean_name] = profile
            DRUG_INFO[clean_name] = profile["description"]

            src = profile.get("_source", "Default")
            src_info = {"MedGemma Live": ("🟢", "#16a34a"), "Pre-computed": ("🟡", "#d97706"), "Default": ("⚪", "#64748b")}.get(src, ("⚪", "#64748b"))

            markers_html = " · ".join(m["marker"] for m in profile.get("monitoring_markers", []))
            interactions_html = ", ".join(profile.get("known_interactions", [])) if profile.get("known_interactions") else "None identified"

            st.markdown(f"""
            <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:20px;margin:12px 0;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
                    <span style="font-family:DM Sans,sans-serif;font-size:22px;font-weight:600;color:#0f172a;">💊 {clean_name}</span>
                    <span style="font-size:13px;color:{src_info[1]};font-family:JetBrains Mono,monospace;">{src_info[0]} {src}</span>
                </div>
                <div style="font-size:16px;color:#334155;margin-bottom:10px;line-height:26px;"><em>{profile['description']}</em></div>
                <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
                    <span style="background:{'#fef2f2' if profile.get('hepatotoxic') else '#f0fdf4'};color:{'#dc2626' if profile.get('hepatotoxic') else '#16a34a'};padding:4px 12px;border-radius:100px;font-size:13px;font-weight:600;">{'⚠️ Hepatotoxic' if profile.get('hepatotoxic') else '✅ Low liver risk'}</span>
                    <span style="background:#eff6ff;color:#3b82f6;padding:4px 12px;border-radius:100px;font-size:13px;font-weight:600;">{profile.get('drug_class','Unknown')}</span>
                    <span style="background:#f8fafc;color:#64748b;padding:4px 12px;border-radius:100px;font-size:13px;font-weight:500;border:1px solid #e2e8f0;">📊 {markers_html}</span>
                </div>
                <div style="font-size:14px;color:#64748b;line-height:22px;">
                    <strong>Indication:</strong> {profile.get('primary_indication','N/A')} · 
                    <strong>Monitoring:</strong> {profile.get('monitoring_frequency','Per clinician')}
                    {(' · <strong style="color:#d97706;">⚠️ ' + profile.get('hepatotoxicity_detail','') + '</strong>') if profile.get('hepatotoxic') and profile.get('hepatotoxicity_detail') else ''}
                    <br><strong>Interactions:</strong> {interactions_html}
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.success(f"✅ **{clean_name}** added to monitoring portfolio. Select it from the dropdown above to begin surveillance.")
            st.rerun()

if selected_drug and selected_drug != "— Select a drug to investigate —" and selected_drug in drug_stats:
    ds = drug_stats[selected_drug]
    desc = DRUG_INFO.get(selected_drug, ds["indication"])
    injury_rate = (ds["injured"] / ds["total"] * 100) if ds["total"] > 0 else 0

    # ── Guard: newly added drug with 0 patients ──
    if ds["total"] == 0:
        cd_profile = st.session_state.get("custom_drugs", {}).get(selected_drug, None)

        st.markdown(f'<div class="step-header"><div class="step-number" style="font-size:22px;width:52px;height:52px;">2</div><div><div class="step-title" style="font-size:34px;font-weight:600;color:#0f172a;font-family:DM Sans,sans-serif;">Drug Safety Dashboard</div><div class="step-desc" style="font-size:20px;color:#64748b;font-family:DM Sans,sans-serif;">Population-level safety profile for {selected_drug} across all monitored patients</div></div></div>', unsafe_allow_html=True)

        # Drug info card
        st.markdown(f"""
        <div class="ev-card" style="border-left:4px solid {'#dc2626' if ds['hepatotoxic'] else '#3b82f6'};">
            <div class="ev-title" style="font-size:28px;font-weight:600;color:#0f172a;font-family:DM Sans,sans-serif;">💊 {selected_drug}</div>
            <div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;"><em>{desc}</em><br>{"⚠️ <strong>Known hepatotoxic agent</strong> — requires active liver monitoring" if ds["hepatotoxic"] else "No known hepatotoxicity signal"}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style="background:#eff6ff;border:2px dashed #bfdbfe;border-radius:16px;padding:48px;margin:24px 0;text-align:center;">
            <div style="font-size:48px;margin-bottom:16px;">📋</div>
            <div style="font-family:DM Sans,sans-serif;font-size:24px;font-weight:600;color:#0f172a;margin-bottom:8px;">No patients on {selected_drug} yet</div>
            <div style="font-size:18px;color:#64748b;line-height:30px;max-width:600px;margin:0 auto;">
                {selected_drug} has been added to your monitoring portfolio. Add the first patient below to start surveillance.
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Show MedGemma-generated drug profile if available
        if cd_profile:
            markers_html = ""
            for m in cd_profile.get("monitoring_markers", []):
                markers_html += f'<div style="display:flex;gap:8px;align-items:center;margin:4px 0;"><span style="background:#eff6ff;color:#3b82f6;padding:2px 10px;border-radius:6px;font-family:JetBrains Mono,monospace;font-size:14px;font-weight:600;">{m["marker"]}</span><span style="font-size:15px;color:#64748b;">Upper limit: {m["upper_limit"]} {m["unit"]} — {m.get("reason","")}</span></div>'
            st.markdown(f"""
            <div class="ev-card" style="margin:16px 0;">
                <div class="ev-label ev-label-i" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">MedGemma Drug Safety Profile — {selected_drug}</div>
                <div class="ev-body" style="font-size:18px;line-height:30px;color:#334155;font-family:DM Sans,sans-serif;">
                    <strong>Class:</strong> {cd_profile.get('drug_class','Unknown')} · <strong>Indication:</strong> {cd_profile.get('primary_indication','Not specified')}<br>
                    <strong>Hepatotoxicity:</strong> {'⚠️ ' + cd_profile.get('hepatotoxicity_detail','Yes') if cd_profile.get('hepatotoxic') else '✅ ' + cd_profile.get('hepatotoxicity_detail','Low risk')}<br>
                    <strong>Monitoring schedule:</strong> {cd_profile.get('monitoring_frequency','Per clinician')}
                    {('<br><strong>⚠️ Watch for interactions with:</strong> ' + ', '.join(cd_profile.get('known_interactions',[]))) if cd_profile.get('known_interactions') else ''}
                </div>
                <div style="margin-top:12px;"><strong>Lab markers to track:</strong></div>
                {markers_html}
            </div>
            """, unsafe_allow_html=True)

        # Quick-add first patient
        st.markdown(f'<div class="step-header"><div class="step-number" style="font-size:22px;width:52px;height:52px;">3</div><div><div class="step-title" style="font-size:34px;font-weight:600;color:#0f172a;font-family:DM Sans,sans-serif;">Add First Patient on {selected_drug}</div><div class="step-desc" style="font-size:20px;color:#64748b;font-family:DM Sans,sans-serif;">Start monitoring by adding a patient taking this drug</div></div></div>', unsafe_allow_html=True)

        with st.form("quick_add_patient_new_drug"):
            qc1, qc2, qc3 = st.columns([2, 1, 1])
            with qc1:
                qp_name = st.text_input("Patient Name", placeholder="e.g., Jane Smith")
            with qc2:
                qp_age = st.number_input("Age", min_value=1, max_value=120, value=50)
            with qc3:
                qp_sex = st.selectbox("Sex", ["Male", "Female"])
            qc4, qc5, qc6 = st.columns([1, 1, 1])
            with qc4:
                qp_dose = st.text_input("Dose", placeholder="e.g., 400mg twice daily")
            with qc5:
                qp_alt = st.number_input("Latest ALT (U/L)", min_value=0, value=45)
            with qc6:
                qp_ast = st.number_input("Latest AST (U/L)", min_value=0, value=35)
            qp_go = st.form_submit_button(f"➕ Add patient to {selected_drug} monitoring", type="primary", use_container_width=True)
            if qp_go and qp_name:
                is_hep = cd_profile.get("hepatotoxic", False) if cd_profile else False
                st.session_state.custom_patients.append({
                    "id": f"SV-CUSTOM-{len(st.session_state.custom_patients)+1:03d}",
                    "demographics": {"name": qp_name, "age": qp_age, "sex": qp_sex},
                    "medications": [{"name": selected_drug, "dose": qp_dose or "as prescribed", "indication": cd_profile.get("primary_indication","per clinician") if cd_profile else "per clinician", "hepatotoxic": is_hep}],
                    "lab_history": [{"date": datetime.now().strftime("%Y-%m-%d"), "results": {"ALT": {"value": qp_alt, "unit": "U/L"}, "AST": {"value": qp_ast, "unit": "U/L"}}}],
                    "clinical_notes": [], "clinical_images": [], "symptoms": []
                })
                st.success(f"✅ Added {qp_name} — now monitoring on {selected_drug}")
                st.rerun()

        st.stop()  # Don't render remaining steps for 0-patient drugs

    # ══════════════════════════════════════════════
    # STEP 2: DRUG POPULATION DASHBOARD
    # ══════════════════════════════════════════════
    st.markdown(f'<div class="step-header"><div class="step-number" style="font-size:22px;width:52px;height:52px;">2</div><div><div class="step-title" style="font-size:34px;font-weight:600;color:#0f172a;font-family:DM Sans,sans-serif;">Drug Safety Dashboard</div><div class="step-desc" style="font-size:20px;color:#64748b;font-family:DM Sans,sans-serif;">Population-level safety profile for {selected_drug} across all monitored patients</div></div></div>', unsafe_allow_html=True)

    # Drug info card
    st.markdown(f"""
    <div class="ev-card" style="border-left:4px solid {'#dc2626' if ds['hepatotoxic'] else '#3b82f6'};">
        <div class="ev-title" style="font-size:28px;font-weight:600;color:#0f172a;font-family:DM Sans,sans-serif;">💊 {selected_drug}</div>
        <div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;"><em>{desc}</em><br>{"⚠️ <strong>Known hepatotoxic agent</strong> — requires active liver monitoring" if ds["hepatotoxic"] else "No known hepatotoxicity signal"}</div>
    </div>
    """, unsafe_allow_html=True)

    # KPI cards
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.markdown(f'<div class="pred-box"><div class="pred-value" style="font-family:DM Serif Display,serif;font-size:60px;font-weight:400;color:#3b82f6;">{ds["total"]}</div><div class="pred-label" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;color:#64748b;">Patients on {selected_drug}</div></div>', unsafe_allow_html=True)
    with mc2:
        ic = "#dc2626" if ds["injured"] > 0 else "#16a34a"
        st.markdown(f'<div class="pred-box"><div class="pred-value" style="font-family:DM Serif Display,serif;font-size:60px;font-weight:400;color:{ic};">{ds["injured"]}</div><div class="pred-label" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;color:#64748b;">With Adverse Events</div></div>', unsafe_allow_html=True)
    with mc3:
        rc = "#dc2626" if injury_rate > 30 else "#d97706" if injury_rate > 15 else "#16a34a"
        st.markdown(f'<div class="pred-box"><div class="pred-value" style="font-family:DM Serif Display,serif;font-size:60px;font-weight:400;color:{rc};">{injury_rate:.0f}%</div><div class="pred-label" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;color:#64748b;" title="Percentage of monitored patients with ALT above 56 U/L (upper limit of normal)">Adverse Event Rate ℹ️</div></div>', unsafe_allow_html=True)

    # ── AE Distribution Bar Chart ──
    st.markdown(f"""
    <div class="ev-card ev-card-info">
        <div class="ev-label ev-label-i" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">Surveillance Trend — {selected_drug}</div>
        <div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">Aggregate adverse event rate across all monitored patients over the surveillance period. Each point represents the percentage of patients showing elevated liver markers (ALT &gt; 56 U/L) at that time. Industry standard: PSUR reporting every 6 months for the first 2 years post-launch.</div>
    </div>
    """, unsafe_allow_html=True)

    # Build aggregate AE rate trend using rolling last-known-value method
    # At each date, carry forward every patient's most recent ALT — stable denominator
    from collections import defaultdict

    # Collect all unique dates and per-patient lab timeline
    all_dates = set()
    patient_timelines = {}  # {patient_id: [(date, alt_value), ...]}
    for p_obj in ds["patient_objects"]:
        pid = p_obj["id"]
        timeline = []
        for lab in p_obj["lab_history"]:
            d = lab["date"]
            alt_val = lab["results"].get("ALT", {}).get("value", 0)
            timeline.append((d, alt_val))
            all_dates.add(d)
        patient_timelines[pid] = sorted(timeline, key=lambda x: x[0])

    sorted_dates = sorted(all_dates)

    if sorted_dates and len(sorted_dates) > 1:
        # For each date, compute each patient's last-known ALT
        ae_rates = []
        cohort_sizes = []
        elevated_counts = []
        for target_date in sorted_dates:
            total = 0
            elevated = 0
            for pid, timeline in patient_timelines.items():
                # Find most recent lab on or before target_date
                last_alt = None
                for d, alt_val in timeline:
                    if d <= target_date:
                        last_alt = alt_val
                    else:
                        break
                if last_alt is not None:
                    total += 1
                    if last_alt > 56:
                        elevated += 1
            rate = (elevated / total * 100) if total > 0 else 0
            ae_rates.append(rate)
            cohort_sizes.append(total)
            elevated_counts.append(elevated)

        fig_trend_surv = go.Figure()

        # AE rate trend line
        fig_trend_surv.add_trace(go.Scatter(
            x=sorted_dates, y=ae_rates,
            mode="lines+markers+text",
            line=dict(color="#dc2626", width=3),
            marker=dict(size=12, color="#dc2626"),
            text=[f"{r:.0f}%" for r in ae_rates],
            textposition="top center",
            textfont=dict(size=14, family="JetBrains Mono", color="#dc2626"),
            name="AE Rate",
            customdata=list(zip(cohort_sizes, elevated_counts)),
            hovertemplate="Date: %{x}<br>AE Rate: %{y:.1f}%<br>Cohort: %{customdata[0]} patients<br>Elevated: %{customdata[1]}<extra></extra>"
        ))

        # FAERS baseline
        faers_key_map_trend = {"Methotrexate": "methotrexate", "Amiodarone": "amiodarone"}
        fk_trend = faers_key_map_trend.get(selected_drug, None)
        if fk_trend:
            pop_for_baseline = calculate_drug_population_risk(all_patients, selected_drug, faers, fk_trend)
            if pop_for_baseline:
                faers_rate_val = pop_for_baseline["faers_rate"]
                fig_trend_surv.add_hline(y=faers_rate_val, line_dash="dash", line_color="#3b82f6",
                    annotation_text=f"National FAERS baseline ({faers_rate_val:.1f}%)", annotation_font_size=14, annotation_font_color="#3b82f6")

        # Confidence band
        upper = [min(r * 1.2, 100) for r in ae_rates]
        lower = [max(r * 0.8, 0) for r in ae_rates]
        fig_trend_surv.add_trace(go.Scatter(
            x=sorted_dates + sorted_dates[::-1], y=upper + lower[::-1],
            fill='toself', fillcolor='rgba(220,38,38,0.06)', line=dict(color='rgba(0,0,0,0)'),
            showlegend=False, name='Confidence Band'
        ))

        max_rate = max(ae_rates) if ae_rates else 100
        fig_trend_surv.update_layout(
            paper_bgcolor="#fff", plot_bgcolor="#f8f9fa",
            font=dict(family="DM Sans, sans-serif", size=18, color="#0f172a"),
            yaxis=dict(title="Patients with AE (%)", range=[0, min(max(max_rate * 1.4, 10), 105)], title_font=dict(size=18), tickfont=dict(size=16)),
            xaxis=dict(title="Surveillance Period", tickfont=dict(size=14), title_font=dict(size=18)),
            height=420, margin=dict(l=60, r=20, t=30, b=60), showlegend=False
        )
        st.plotly_chart(fig_trend_surv, use_container_width=True)

        # Cohort summary per period
        trend_dir = "📈 Rising" if ae_rates[-1] > ae_rates[0] else "📉 Declining" if ae_rates[-1] < ae_rates[0] else "➡️ Stable"
        trend_color = "#dc2626" if ae_rates[-1] > ae_rates[0] else "#16a34a" if ae_rates[-1] < ae_rates[0] else "#64748b"
        st.markdown(f"""
        <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px;">
            <div style="background:#f8f9fa;border-radius:10px;padding:12px 20px;flex:1;min-width:180px;text-align:center;">
                <div style="font-size:14px;color:#64748b;font-family:JetBrains Mono,monospace;">SURVEILLANCE WINDOW</div>
                <div style="font-size:22px;font-weight:600;color:#0f172a;">{sorted_dates[0]} → {sorted_dates[-1]}</div>
            </div>
            <div style="background:#f8f9fa;border-radius:10px;padding:12px 20px;flex:1;min-width:180px;text-align:center;">
                <div style="font-size:14px;color:#64748b;font-family:JetBrains Mono,monospace;">REPORTING PERIODS</div>
                <div style="font-size:22px;font-weight:600;color:#0f172a;">{len(sorted_dates)}</div>
            </div>
            <div style="background:#f8f9fa;border-radius:10px;padding:12px 20px;flex:1;min-width:180px;text-align:center;">
                <div style="font-size:14px;color:#64748b;font-family:JetBrains Mono,monospace;">CURRENT COHORT</div>
                <div style="font-size:22px;font-weight:600;color:#0f172a;">{cohort_sizes[-1]} patients</div>
            </div>
            <div style="background:{'#fef2f2' if ae_rates[-1] > ae_rates[0] else '#f0fdf4' if ae_rates[-1] < ae_rates[0] else '#f8f9fa'};border-radius:10px;padding:12px 20px;flex:1;min-width:180px;text-align:center;">
                <div style="font-size:14px;color:#64748b;font-family:JetBrains Mono,monospace;">TREND DIRECTION</div>
                <div style="font-size:22px;font-weight:600;color:{trend_color};">{trend_dir}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Fallback for single time point
        st.markdown(f'<div class="ev-card"><div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">Insufficient surveillance data points to render trend. Current AE rate: {injury_rate:.0f}% ({ds["injured"]}/{ds["total"]} patients with elevated ALT).</div></div>', unsafe_allow_html=True)

    # ── FAERS Comparison + 30/60/90 Day Prediction ──
    faers_key_map = {"Methotrexate": "methotrexate", "Amiodarone": "amiodarone"}
    fk = faers_key_map.get(selected_drug, None)

    if fk:
        pop = calculate_drug_population_risk(all_patients, selected_drug, faers, fk)
        if pop:
            ratio = pop["ratio_vs_faers"]
            rc = "#dc2626" if ratio > 2 else "#d97706" if ratio > 1.5 else "#16a34a"
            sig = "⚠️ SIGNAL — significantly above national average" if ratio > 2 else "↑ Slightly elevated vs. national average" if ratio > 1.5 else "✅ Within expected range"

            st.markdown(f"""
            <div class="ev-card">
                <div class="ev-label ev-label-c" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">FAERS Signal Detection</div>
                <div style="font-size:18px;color:#334155;margin-bottom:16px;line-height:30px;font-family:DM Sans,sans-serif;">Comparing adverse event rates at your facility against the national FDA FAERS baseline.</div>
                <div class="sig-row"><div class="sig-label">Your facility</div><div class="sig-track"><div class="sig-fill sig-fill-red" style="width:{min(pop['current_rate']/max(pop['current_rate'],pop['faers_rate'],1)*100,100)}%;">{pop['current_rate']:.1f}%</div></div><div style="font-family:'JetBrains Mono';font-size:14px;color:#64748b;">{pop['elevated_now']}/{pop['total_patients']} patients</div></div>
                <div class="sig-row"><div class="sig-label">National (FAERS)</div><div class="sig-track"><div class="sig-fill sig-fill-blue" style="width:{min(pop['faers_rate']/max(pop['current_rate'],pop['faers_rate'],1)*100,100)}%;">{pop['faers_rate']:.1f}%</div></div><div style="font-family:'JetBrains Mono';font-size:14px;color:#64748b;">{pop['faers_hepatic']:,}/{pop['faers_total']:,} reports</div></div>
                <div style="text-align:right;margin-top:12px;"><span style="font-family:DM Serif Display,serif;font-weight:700;font-size:28px;color:{rc};">{ratio:.1f}×</span> <span style="font-size:16px;color:#64748b;margin-left:8px;">{sig}</span></div>
            </div>
            """, unsafe_allow_html=True)

            # ── 30/60/90 Day Trend Prediction ──
            st.markdown(f"""
            <div class="ev-card ev-card-info">
                <div class="ev-label ev-label-i" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">📈 Predicted Trend — Next 90 Days</div>
                <div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">Projected adverse event rate based on current patient trajectories. The confidence band shows the range of expected outcomes.</div>
            </div>
            """, unsafe_allow_html=True)

            fig_trend = go.Figure()
            trend_x = ["Today", "30 Days", "60 Days", "90 Days"]
            trend_y = [pop["current_rate"], pop["predicted_30_day_rate"], pop["predicted_60_day_rate"], pop["predicted_90_day_rate"]]

            fig_trend.add_trace(go.Scatter(x=trend_x, y=trend_y, mode="lines+markers+text",
                line=dict(color="#dc2626", width=3), marker=dict(size=14, color="#dc2626"),
                text=[f"{v:.0f}%" for v in trend_y], textposition="top center",
                textfont=dict(size=16, family="JetBrains Mono", color="#dc2626"), name="Your facility"))

            fig_trend.add_hline(y=pop["faers_rate"], line_dash="dash", line_color="#3b82f6",
                annotation_text=f"National average ({pop['faers_rate']:.1f}%)", annotation_font_size=14, annotation_font_color="#3b82f6")

            upper_y = [v * 1.15 for v in trend_y]
            lower_y = [v * 0.85 for v in trend_y]
            fig_trend.add_trace(go.Scatter(x=trend_x + trend_x[::-1], y=upper_y + lower_y[::-1],
                fill='toself', fillcolor='rgba(220,38,38,0.08)', line=dict(color='rgba(0,0,0,0)'),
                showlegend=False, name='95% CI'))

            fig_trend.update_layout(paper_bgcolor="#fff", plot_bgcolor="#f8f9fa",
                font=dict(family="DM Sans, sans-serif", color="#0f172a", size=18),
                xaxis=dict(gridcolor="#f0f0f0", tickfont=dict(size=16)),
                yaxis=dict(gridcolor="#f0f0f0", title="Patients with adverse events (%)", range=[0, max(trend_y) * 1.4], title_font=dict(size=18), tickfont=dict(size=16)),
                height=380, margin=dict(l=60, r=20, t=20, b=40), showlegend=False)
            st.plotly_chart(fig_trend, use_container_width=True)

    # ── Drug Combination Signals — Consolidated Table ──
    combo_signals = []
    drug_patients_set = set(p["id"] for p in ds["patient_objects"])
    for other_drug, other_ds in drug_stats.items():
        if other_drug == selected_drug:
            continue
        other_set = set(p["id"] for p in other_ds["patient_objects"])
        overlap = drug_patients_set & other_set
        if overlap:
            overlap_patients = [p for p in ds["patients"] if p["id"] in overlap]
            overlap_injured = sum(1 for p in overlap_patients if p["alt"] > 56)
            if overlap_injured > 0:
                combo_signals.append({"drug": other_drug, "total": len(overlap), "injured": overlap_injured, "rate": overlap_injured/len(overlap)*100})

    if combo_signals:
        combo_rows = ""
        for cs in sorted(combo_signals, key=lambda x: -x["rate"]):
            combo_rows += f'<tr><td style="padding:10px 16px;font-size:18px;font-weight:500;color:#0f172a;">{selected_drug} + {cs["drug"]}</td><td style="padding:10px 16px;text-align:center;font-size:18px;color:#dc2626;font-weight:600;">{cs["injured"]}/{cs["total"]} ({cs["rate"]:.0f}%)</td><td style="padding:10px 16px;text-align:center;font-size:18px;color:#dc2626;font-weight:600;">{cs["total"]}</td></tr>'
        st.markdown(f"""
        <div class="ev-card ev-card-critical">
            <div class="ev-label ev-label-c" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">🛡️ Drug Combination Signals</div>
            <div class="ev-body" style="font-size:18px;line-height:30px;color:#334155;font-family:DM Sans,sans-serif;margin-bottom:16px;">These combination signals are <strong>invisible to FAERS</strong>, which tracks drugs individually. Sigveil detects interaction patterns across your population that no manual reporting system captures.</div>
            <table style="width:100%;border-collapse:collapse;">
                <thead><tr style="border-bottom:2px solid #fecaca;">
                    <th style="padding:10px 16px;text-align:left;font-size:14px;font-family:JetBrains Mono,monospace;color:#64748b;text-transform:uppercase;letter-spacing:1px;">Drug Pair</th>
                    <th style="padding:10px 16px;text-align:center;font-size:14px;font-family:JetBrains Mono,monospace;color:#64748b;text-transform:uppercase;letter-spacing:1px;">AE Rate</th>
                    <th style="padding:10px 16px;text-align:center;font-size:14px;font-family:JetBrains Mono,monospace;color:#64748b;text-transform:uppercase;letter-spacing:1px;">Patients</th>
                </tr></thead>
                <tbody>{combo_rows}</tbody>
            </table>
        </div>
        """, unsafe_allow_html=True)

    # ══════════════════════════════════════════════
    # STEP 3: MEDGEMMA DRUG-LEVEL SAFETY ASSESSMENT
    # ══════════════════════════════════════════════
    st.markdown(f'<div class="step-header"><div class="step-number" style="font-size:22px;width:52px;height:52px;">3</div><div><div class="step-title" style="font-size:34px;font-weight:600;color:#0f172a;font-family:DM Sans,sans-serif;">MedGemma Drug Safety Assessment</div><div class="step-desc" style="font-size:20px;color:#64748b;font-family:DM Sans,sans-serif;">AI-synthesized safety report based on aggregate patient analysis</div></div></div>', unsafe_allow_html=True)

    # Build aggregate assessment from patient-level MedGemma outputs
    drug_mg_patients = []
    for p in ds["patient_objects"]:
        if p["id"] in medgemma:
            drug_mg_patients.append({"patient": p, "mg": medgemma[p["id"]]["parsed"]})

    if drug_mg_patients:
        # Aggregate MedGemma findings
        high_risk_count = sum(1 for d in drug_mg_patients if d["mg"]["risk_level"] in ["CRITICAL", "HIGH"])
        icsr_needed = sum(1 for d in drug_mg_patients if d["mg"]["icsr_should_file"])
        hys_law_count = sum(1 for d in drug_mg_patients if d["mg"]["hys_law_met"])

        # Fix: Hy's Law positive patients are definitionally high/critical risk and need ICSRs
        # Override MedGemma's individual assessment when Hy's Law criteria are met
        hys_law_patient_ids = set(d["patient"]["id"] for d in drug_mg_patients if d["mg"]["hys_law_met"])
        non_hys_high_risk = sum(1 for d in drug_mg_patients if d["mg"]["risk_level"] in ["CRITICAL", "HIGH"] and d["patient"]["id"] not in hys_law_patient_ids)
        high_risk_count = max(high_risk_count, non_hys_high_risk + hys_law_count)
        icsr_needed = max(icsr_needed, hys_law_count)

        # Collect all recommended actions across patients
        all_actions = {}
        for d in drug_mg_patients:
            for a in d["mg"].get("recommended_actions", []):
                key = a["action"]
                if key not in all_actions:
                    all_actions[key] = {"action": a["action"], "priority": a["priority"], "count": 0}
                all_actions[key]["count"] += 1
        sorted_actions = sorted(all_actions.values(), key=lambda x: (-x["count"], x["priority"]))

        # Signal level
        if hys_law_count > 0:
            signal_level = "CRITICAL"
            signal_color = "#dc2626"
            signal_bg = "#fef2f2"
            signal_border = "#fecaca"
            signal_text = f"🚨 {hys_law_count} patient(s) show signs of serious liver damage caused by this drug — both liver enzymes and bilirubin are dangerously elevated (known as Hy's Law). This pattern is rare but can be life-threatening. A safety officer should review these cases immediately and consider whether the drug's safety label needs to be updated."
        elif high_risk_count > 0:
            signal_level = "HIGH"
            signal_color = "#d97706"
            signal_bg = "#fffbeb"
            signal_border = "#fde68a"
            signal_text = f"⚠️ {high_risk_count} out of {len(drug_mg_patients)} patients on this drug are showing concerning signs of liver problems. These patients need closer monitoring, and the care team should evaluate whether additional safety measures are needed."
        else:
            signal_level = "LOW"
            signal_color = "#16a34a"
            signal_bg = "#f0fdf4"
            signal_border = "#bbf7d0"
            signal_text = f"✅ No concerning safety patterns detected. All {len(drug_mg_patients)} monitored patients are within expected ranges. Routine monitoring continues."

        st.markdown(f"""
        <div style="background:{signal_bg};border:2px solid {signal_border};border-radius:16px;padding:32px;margin:16px 0;text-align:center;">
            <div style="font-family:DM Serif Display,serif;font-size:28px;color:{signal_color};margin-bottom:8px;">Drug Signal: {signal_level}</div>
            <div style="font-size:20px;color:#334155;line-height:34px;font-family:DM Sans,sans-serif;">{signal_text}</div>
        </div>
        """, unsafe_allow_html=True)

        # MedGemma synthesis summary
        mg_kpi1, mg_kpi2, mg_kpi3 = st.columns(3)
        with mg_kpi1:
            st.markdown(f'<div class="pred-box"><div class="pred-value" style="font-family:DM Serif Display,serif;font-size:48px;font-weight:400;color:{"#dc2626" if high_risk_count else "#16a34a"};">{high_risk_count}</div><div class="pred-label" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;color:#64748b;">High/Critical Risk</div></div>', unsafe_allow_html=True)
        with mg_kpi2:
            st.markdown(f'<div class="pred-box"><div class="pred-value" style="font-family:DM Serif Display,serif;font-size:48px;font-weight:400;color:{"#dc2626" if icsr_needed else "#16a34a"};">{icsr_needed}</div><div class="pred-label" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;color:#64748b;">ICSR Reports Needed</div></div>', unsafe_allow_html=True)
        with mg_kpi3:
            st.markdown(f'<div class="pred-box"><div class="pred-value" style="font-family:DM Serif Display,serif;font-size:48px;font-weight:400;color:{"#dc2626" if hys_law_count else "#16a34a"};">{hys_law_count}</div><div class="pred-label" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;color:#64748b;">Hy\'s Law Positive</div></div>', unsafe_allow_html=True)

        # Recommended actions (aggregated from all patient MedGemma outputs)
        if sorted_actions:
            st.markdown(f"""
            <div class="ev-card">
                <div class="ev-label ev-label-i" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">MedGemma Recommended Actions — {selected_drug}</div>
                <div class="ev-body" style="font-size:18px;line-height:30px;color:#334155;font-family:DM Sans,sans-serif;">Actions to protect <strong>patient safety</strong>, aggregated from individual assessments and ranked by frequency across cases.</div>
            </div>
            """, unsafe_allow_html=True)
            with st.expander(f"⚡ View {len(sorted_actions[:6])} Recommended Actions", expanded=False):
                for i, a in enumerate(sorted_actions[:6]):
                    pri_color = "#dc2626" if a["priority"] == "URGENT" else "#d97706" if a["priority"] == "HIGH" else "#3b82f6"
                    action_name = a["action"].rstrip(":")
                    action_desc = ACTION_CONTEXT.get(action_name, ACTION_CONTEXT.get(a["action"], ""))
                    st.markdown(f"""
                    <div class="act-card">
                        <div style="display:flex;align-items:center;gap:12px;">
                            <div style="background:{pri_color};color:#fff;font-size:12px;font-weight:700;padding:4px 10px;border-radius:6px;font-family:JetBrains Mono,monospace;">{a["priority"]}</div>
                            <div>
                                <div class="act-title" style="font-size:20px;font-weight:600;color:#0f172a;font-family:DM Sans,sans-serif;">{action_name}</div>
                                {f'<div class="act-desc" style="font-size:16px;color:#64748b;margin-top:4px;font-family:DM Sans,sans-serif;">{action_desc}</div>' if action_desc else ''}
                            </div>
                        </div>
                        <div class="act-desc" style="font-size:15px;color:#94a3b8;margin-top:6px;font-family:DM Sans,sans-serif;">Flagged in {a["count"]}/{len(drug_mg_patients)} patient analyses</div>
                    </div>
                    """, unsafe_allow_html=True)

        # (MedGemma architecture explanation moved to Kaggle writeup)
    else:
        st.markdown(f"""
        <div class="ev-card ev-card-info">
            <div class="ev-label ev-label-i" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">No MedGemma Data Available</div>
            <div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">MedGemma analysis has not been run for patients on {selected_drug}. Run patient-level analysis below to generate the drug-level safety assessment.</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Drug-Level PDF Export — above patient analysis ──
    if drug_mg_patients:
        drug_pdf_data, drug_pdf_ext = generate_drug_report_pdf(selected_drug, ds, signal_level, signal_text, high_risk_count, icsr_needed, hys_law_count, sorted_actions, drug_mg_patients)
        drug_mime = "application/pdf" if drug_pdf_ext == "pdf" else "text/plain"
        st.download_button(
            label=f"📄 Download Drug Safety Report — {selected_drug}",
            data=drug_pdf_data,
            file_name=f"sigveil_drug_report_{selected_drug.lower()}_{datetime.now().strftime('%Y%m%d')}.{drug_pdf_ext}",
            mime=drug_mime,
            use_container_width=True,
            key="drug_pdf_export"
        )

    # ══════════════════════════════════════════════
    # STEP 4: DRILL INTO FLAGGED PATIENTS
    # ══════════════════════════════════════════════
    st.markdown(f'<div class="step-header"><div class="step-number" style="font-size:22px;width:52px;height:52px;">4</div><div><div class="step-title" style="font-size:34px;font-weight:600;color:#0f172a;font-family:DM Sans,sans-serif;">Patient-Level Analysis</div><div class="step-desc" style="font-size:20px;color:#64748b;font-family:DM Sans,sans-serif;">Select a patient on {selected_drug} to run full MedGemma analysis</div></div></div>', unsafe_allow_html=True)

    # Select a patient for detailed analysis
    st.markdown('<div style="font-size:20px;font-weight:600;color:#0f172a;margin:16px 0 8px 0;font-family:DM Sans,sans-serif;">Select a patient for full MedGemma analysis:</div>', unsafe_allow_html=True)

    patient_labels = []
    drug_patient_indices = []
    for idx, p in enumerate(all_patients):
        if any(m["name"] == selected_drug for m in p["medications"]):
            r = calculate_patient_risk(p, faers)
            patient_labels.append(f"{p['demographics']['name']} — {p['demographics']['age']}{p['demographics']['sex'][0]} — {r['risk_level']} ({r['total_score']}%)")
            drug_patient_indices.append(idx)

    # Patient selector row with action buttons
    pcol1, pcol2, pcol3 = st.columns([6, 1, 1])

    if patient_labels:
        with pcol1:
            patient_options = ["— Select a patient —"] + patient_labels
            sel_raw = st.selectbox("Patient", range(len(patient_options)), format_func=lambda x: patient_options[x], label_visibility="collapsed", key="patient_drill_select")
        with pcol2:
            st.markdown("<div style='height:2px;'></div>", unsafe_allow_html=True)
            add_patient_btn = st.button("➕ Add Patient", use_container_width=True, key="add_patient_btn")
        with pcol3:
            st.markdown("<div style='height:2px;'></div>", unsafe_allow_html=True)
            update_patient_btn = st.button("✏️ Update", use_container_width=True, key="update_patient_btn")

        # Add Patient form
        if add_patient_btn:
            st.session_state["show_add_patient"] = not st.session_state.get("show_add_patient", False)
        if st.session_state.get("show_add_patient", False):
            with st.expander("➕ Add New Patient", expanded=True):
                with st.form("add_patient_form"):
                    ap_name = st.text_input("Patient Name", placeholder="e.g., Jane Smith")
                    apc1, apc2 = st.columns(2)
                    with apc1:
                        ap_age = st.number_input("Age", min_value=1, max_value=120, value=50)
                    with apc2:
                        ap_sex = st.selectbox("Sex", ["Male", "Female"])
                    ap_drug = st.text_input("Primary Medication", value=selected_drug)
                    ap_alt = st.number_input("Latest ALT (U/L)", min_value=0, value=45)
                    ap_ast = st.number_input("Latest AST (U/L)", min_value=0, value=35)
                    submitted = st.form_submit_button("Add Patient", type="primary")
                    if submitted and ap_name:
                        new_patient = {
                            "id": f"SV-CUSTOM-{len(st.session_state.custom_patients)+1:03d}",
                            "demographics": {"name": ap_name, "age": ap_age, "sex": ap_sex},
                            "medications": [{"name": ap_drug, "dose": "as prescribed", "indication": "per clinician", "hepatotoxic": ap_drug in ["Methotrexate", "Amiodarone"] or st.session_state.get("custom_drugs", {}).get(ap_drug, {}).get("hepatotoxic", False)}],
                            "lab_history": [{"date": datetime.now().strftime("%Y-%m-%d"), "results": {"ALT": {"value": ap_alt, "unit": "U/L"}, "AST": {"value": ap_ast, "unit": "U/L"}}}],
                            "clinical_notes": [], "clinical_images": [], "symptoms": []
                        }
                        st.session_state.custom_patients.append(new_patient)
                        st.success(f"✅ Added {ap_name} to monitoring pool.")
                        st.rerun()

        # Update Patient stub
        if update_patient_btn and sel_raw > 0:
            st.info("📝 Patient update functionality — upload new labs, clinical notes, or images for this patient. (Coming in next release)")

        if sel_raw == 0:
            st.stop()
        
        sel = sel_raw - 1
        patient_idx = drug_patient_indices[sel]
        patient = all_patients[patient_idx]
        risk = calculate_patient_risk(patient, faers)
        color = {"CRITICAL": "#dc2626", "HIGH": "#d97706", "MODERATE": "#d97706", "LOW": "#16a34a"}.get(risk["risk_level"], "#64748b")

        # ══════════════════════════════════════════════
        # PATIENT-LEVEL ANALYSIS (existing pipeline)
        # ══════════════════════════════════════════════

        # Build drug list with descriptions
        drug_html = ""
        for m in patient["medications"]:
            desc_m = DRUG_INFO.get(m["name"], m.get("indication", ""))
            ind = m.get("indication", "condition")
            warn = " ⚠️" if m.get("hepatotoxic") else ""
            cls = "feed-highlight" if m.get("hepatotoxic") else "feed-normal"
            drug_html += f'<div style="margin:6px 0;"><span class="{cls}">{m["name"]} ({m["dose"]}){warn}</span> — <span style="font-size:16px;color:#64748b;">for {ind}. {desc_m}</span></div>'

        # Clinical notes
        notes = patient.get("clinical_notes", [])
        note_title = "Clinical Notes"
        note_html = ""
        if notes and notes[-1].get("text", "").strip():
            latest_note = notes[-1]
            note_title = f"Clinical Notes — {latest_note.get('date', '')}"
            note_text = latest_note.get("text", "No notes available.")
            note_html = f'<div style="font-size:16px;color:#64748b;white-space:pre-wrap;">{note_text}</div>'
        else:
            # Synthetic note for demo — populated based on patient data
            p_alt = patient["lab_history"][-1]["results"].get("ALT", {}).get("value", 0) if patient["lab_history"] else 0
            p_name = patient["demographics"]["name"]
            p_date = patient["lab_history"][-1]["date"] if patient["lab_history"] else "2026-02-10"
            note_title = f"Clinical Notes — {p_date}"
            if p_alt > 100:
                note_html = f'<div style="font-size:16px;color:#64748b;white-space:pre-wrap;">Patient presents with fatigue, nausea, and mild RUQ discomfort. Labs show progressive elevation in hepatic enzymes. Medication review initiated. Will monitor closely and consider hepatology referral if worsening.</div>'
            elif p_alt > 56:
                note_html = f'<div style="font-size:16px;color:#64748b;white-space:pre-wrap;">Routine follow-up. Patient reports mild fatigue. Labs show mild transaminase elevation. Continuing current medications with increased monitoring frequency.</div>'
            else:
                note_html = f'<div style="font-size:16px;color:#64748b;white-space:pre-wrap;">Routine follow-up visit. No new complaints. Labs within normal limits. Continue current management plan.</div>'

        # Image analysis summary
        sample_img_dir = os.path.join(os.path.dirname(__file__), "data", "sample_images")
        patient_image_paths = []
        img_file_map = {
            "SV-001": ["scleral_icterus.jpeg", "hepatomegaly_ultrasound.jpeg"],
            "SV-003": ["lower_extremity_edema.jpg"],
            "SV-005": ["spider_angiomata.jpg"],
        }
        for fn in img_file_map.get(patient["id"], []):
            fp = os.path.join(sample_img_dir, fn)
            if os.path.exists(fp):
                patient_image_paths.append(fp)

        uploaded = st.session_state.uploaded_images.get(patient["id"], [])
        all_images = patient.get("clinical_images", []) + uploaded
        img_title = f"Clinical Images ({len(all_images) + len(patient_image_paths)})"
        img_items = ""
        for img in all_images:
            img_items += f'<div style="margin:4px 0;font-size:16px;color:#64748b;">📎 {img.get("filename", "image")}: {img.get("description", "")}</div>'
        for fp in patient_image_paths:
            img_items += f'<div style="margin:4px 0;font-size:16px;color:#64748b;">📎 {os.path.basename(fp)}</div>'
        if not img_items:
            img_items = '<div style="font-size:16px;color:#94a3b8;">No clinical images</div>'

        # Step 2: Patient overview
        st.markdown(f"""
        <div class="feed-grid">
            <div class="feed-card">
                <div class="feed-icon" style="font-size:28px;margin-bottom:14px;">💊</div>
                <div class="feed-title" style="font-size:24px;font-weight:600;color:#0f172a;font-family:DM Sans,sans-serif;">Medications ({len(patient['medications'])})</div>
                <div class="feed-content" style="font-size:18px;line-height:30px;color:#334155;">{drug_html}</div>
            </div>
            <div class="feed-card">
                <div class="feed-icon" style="font-size:28px;margin-bottom:14px;">📝</div>
                <div class="feed-title" style="font-size:24px;font-weight:600;color:#0f172a;font-family:DM Sans,sans-serif;">{note_title}</div>
                <div class="feed-content" style="font-size:18px;line-height:30px;color:#334155;">{note_html}</div>
            </div>
            <div class="feed-card">
                <div class="feed-icon" style="font-size:28px;margin-bottom:14px;">📸</div>
                <div class="feed-title" style="font-size:24px;font-weight:600;color:#0f172a;font-family:DM Sans,sans-serif;">{img_title}</div>
                <div class="feed-content" style="font-size:18px;line-height:30px;color:#334155;">{img_items}</div>
            </div>
        </div>
        <div style="font-size:15px; color:#64748b; margin:8px 0 20px 0;">
            <span class="feed-highlight" style="font-size:14px !important;">🔴 Red = Abnormal / Requires attention</span>&nbsp;&nbsp;
            <span class="feed-normal" style="font-size:14px !important;">⚪ Grey = Normal / Within range</span>
        </div>
        """, unsafe_allow_html=True)

        # Run Analysis button
        run = st.button("🧠 Run Full MedGemma Analysis", type="primary", use_container_width=True)

        if run or st.session_state.get(f"done_{patient['id']}", False):
            st.session_state[f"done_{patient['id']}"] = True
            has_mg = patient["id"] in medgemma

            if run:
                with st.status("🧠 Sigveil Agentic Pipeline — MedGemma 1.5 4B", expanded=True) as status:
                    mode_label = "LIVE" if agent.live_mode else "PRE-COMPUTED"
                    st.write(f"**Mode: {mode_label}** | Model: {agent.model_id}")

                    def pipeline_callback(msg):
                        st.write(msg)

                    pipeline_result = agent.run_full_pipeline(
                        patient=patient,
                        faers_data=faers,
                        image_paths=patient_image_paths if patient_image_paths else None,
                        callback=pipeline_callback
                    )

                    st.write(f"✅ Pipeline complete — {pipeline_result['steps_completed']} steps in {pipeline_result['pipeline_time_seconds']}s")
                    status.update(label=f"Analysis complete — {mode_label} mode — {pipeline_result['pipeline_time_seconds']}s", state="complete", expanded=False)

                st.session_state[f"pipeline_{patient['id']}"] = pipeline_result

            pipeline = st.session_state.get(f"pipeline_{patient['id']}", None)

            # Risk score hero
            bg = risk_bg(risk["risk_level"])
            bdr = risk_border(risk["risk_level"])
            desc_map = {"CRITICAL": "Active drug-induced liver injury detected. Immediate intervention required.",
                        "HIGH": "Elevated risk of liver injury. Close monitoring and specialist review recommended.",
                        "MODERATE": "Moderate risk indicators present. Continue monitoring with increased frequency.",
                        "LOW": "All values within normal limits. Continue routine monitoring."}

            hero_anim = "result-hero-critical" if risk["risk_level"] == "CRITICAL" else ""
            st.markdown(f"""
            <div class="result-hero {hero_anim}" style="background:{bg};border:2px solid {bdr};">
                <div class="result-score" style="font-family:DM Serif Display,serif;font-size:112px;font-weight:400;color:{color};">{risk['total_score']}%</div>
                <div class="result-label" style="color:{color};">⚠️ Adverse Drug Reaction Risk: {risk['risk_level']}</div>
                <div class="result-desc" style="font-size:22px;color:#64748b;line-height:34px;font-family:DM Sans,sans-serif;">{desc_map.get(risk['risk_level'], '')}</div>
            </div>
            """, unsafe_allow_html=True)

            # ── Patient detail tabs ──
            if has_mg:
                mg_parsed = medgemma[patient["id"]]["parsed"]
                mg_level = mg_parsed["risk_level"] or "N/A"
                mg_score = mg_parsed["risk_score"]

                tab_summary, tab_score, tab_actions, tab_evidence, tab_images, tab_labs, tab_icsr = st.tabs(["🎯 Summary", "📊 Score", "⚡ Actions", "🔬 Evidence", "📸 Images", "📈 Labs", "📋 ICSR"])

                with tab_summary:
                    # Dual score comparison
                    agree = risk["risk_level"] == mg_level
                    with st.expander("📊 Why Two Scores?", expanded=False):
                        st.markdown("""
                        <div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;"><strong>Rules Engine</strong> uses strict medical thresholds (e.g., "if liver enzyme ALT is 3× above normal AND bilirubin is elevated, flag as critical"). It's deterministic — same data always gives the same score. <strong>MedGemma AI</strong> reads the full clinical context like a doctor would — considering patient history, drug interactions, and clinical notes. It may rate risk differently because it weighs factors the rules can't capture. <strong>When they disagree, Sigveil takes the higher score for patient safety.</strong></div>
                        """, unsafe_allow_html=True)

                    ds1, ds2, ds3 = st.columns([2, 2, 3])
                    with ds1:
                        st.markdown(f'<div class="pred-box"><div class="dual-title" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;color:#64748b;">Rules Engine</div><div class="dual-value" style="font-family:DM Serif Display,serif;font-size:52px;font-weight:400;color:{color};">{risk["total_score"]}%</div><div class="dual-label" style="font-size:16px;color:{color};font-weight:600;">{risk["risk_level"]}</div><div class="dual-badge" style="font-size:15px;font-weight:600;font-family:DM Sans,sans-serif;">Deterministic · Auditable</div></div>', unsafe_allow_html=True)
                    with ds2:
                        mg_c = {"CRITICAL": "#dc2626", "HIGH": "#d97706", "MODERATE": "#d97706", "LOW": "#16a34a"}.get(mg_level, "#64748b")
                        st.markdown(f'<div class="pred-box"><div class="dual-title" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;color:#64748b;">MedGemma AI</div><div class="dual-value" style="font-family:DM Serif Display,serif;font-size:52px;font-weight:400;color:{mg_c};">{mg_score}%</div><div class="dual-label" style="font-size:16px;color:{mg_c};font-weight:600;">{mg_level}</div><div class="dual-badge" style="font-size:15px;font-weight:600;font-family:DM Sans,sans-serif;">Contextual · Adaptive</div></div>', unsafe_allow_html=True)
                    with ds3:
                        if agree:
                            st.markdown(f'<div class="ev-card ev-card-success" style="height:100%;display:flex;flex-direction:column;justify-content:center;"><div class="ev-label ev-label-g" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">✅ Assessment Aligned</div><div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">Both engines agree: <strong>{risk["risk_level"]}</strong></div></div>', unsafe_allow_html=True)
                        else:
                            higher = risk["risk_level"] if risk["total_score"] >= mg_score else mg_level
                            st.markdown(f'<div class="ev-card ev-card-critical" style="height:100%;display:flex;flex-direction:column;justify-content:center;"><div class="ev-label ev-label-c" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">⚠️ Assessment Divergence</div><div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">Scores diverge: Rules → {risk["risk_level"]} | MedGemma → {mg_level}. Sigveil defaults to <strong>{higher}</strong> for safety.</div></div>', unsafe_allow_html=True)

                    # MedGemma summary
                    if mg_parsed.get("summary"):
                        st.markdown(f'<div class="ev-card"><div class="ev-label ev-label-i" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">MedGemma Clinical Summary</div><div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">{mg_parsed["summary"]}</div></div>', unsafe_allow_html=True)

                with tab_score:
                    st.markdown('<div class="ev-card ev-card-info"><div class="ev-label ev-label-i" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">Transparent Scoring</div><div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">The rules engine score is deterministic — every point comes from a <strong>specific, auditable data point</strong>. Same patient data = same score every time. No black box. MedGemma provides a complementary contextual assessment. When they diverge, Sigveil defaults to the higher score for safety.</div></div>', unsafe_allow_html=True)

                    comp_colors = {"lab_severity":"#dc2626","lab_trajectory":"#d97706","drug_hepatotoxicity":"#d97706","clinical_symptoms":"#7b1fa2","risk_factors":"#3b82f6"}
                    comp_labels = {"lab_severity":"Lab Value Deviation","lab_trajectory":"Lab Trend Analysis","drug_hepatotoxicity":"Drug Hepatotoxicity Risk","clinical_symptoms":"Reported Symptoms","risk_factors":"Patient Risk Factors"}

                    # Score bar color legend
                    st.markdown(f"""
                    <div style="font-family:DM Sans,sans-serif;font-size:24px;font-weight:600;color:#0f172a;margin-bottom:12px;">Risk Score Breakdown: {risk['total_score']}/100</div>
                    <div style="display:flex;gap:20px;flex-wrap:wrap;margin-bottom:16px;">
                        <span style="font-size:14px;color:#64748b;display:flex;align-items:center;gap:6px;"><span style="width:12px;height:12px;border-radius:3px;background:#dc2626;display:inline-block;"></span> Lab values</span>
                        <span style="font-size:14px;color:#64748b;display:flex;align-items:center;gap:6px;"><span style="width:12px;height:12px;border-radius:3px;background:#d97706;display:inline-block;"></span> Trends & drug risk</span>
                        <span style="font-size:14px;color:#64748b;display:flex;align-items:center;gap:6px;"><span style="width:12px;height:12px;border-radius:3px;background:#7b1fa2;display:inline-block;"></span> Symptoms</span>
                        <span style="font-size:14px;color:#64748b;display:flex;align-items:center;gap:6px;"><span style="width:12px;height:12px;border-radius:3px;background:#3b82f6;display:inline-block;"></span> Patient factors</span>
                    </div>
                    """, unsafe_allow_html=True)

                    for ck, cv in risk["components"].items():
                        cl = comp_labels.get(ck, ck)
                        cc = comp_colors.get(ck, "#64748b")
                        sc = cv.get("score", 0)
                        mx = cv.get("max", 1)
                        pct = sc / mx * 100 if mx > 0 else 0
                        rationale = cv.get("rationale", "")
                        st.markdown(f"""
                        <div class="score-component">
                            <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;">
                                <div class="score-name" style="font-size:20px;font-weight:600;color:#0f172a;font-family:DM Sans,sans-serif;">{cl}</div>
                                <div class="score-value" style="font-family:JetBrains Mono,monospace;font-size:20px;font-weight:600;color:{cc};">{sc}/{mx}</div>
                            </div>
                            <div class="sig-track"><div class="sig-fill" style="width:{pct}%;background:{cc};">&nbsp;</div></div>
                            <div class="rationale-text" style="font-size:16px;color:#64748b;margin-top:6px;line-height:24px;font-family:DM Sans,sans-serif;">{rationale}</div>
                        </div>
                        """, unsafe_allow_html=True)

                with tab_actions:
                    for a in mg_parsed.get("recommended_actions", []):
                        pri_c = "#dc2626" if a["priority"] == "URGENT" else "#d97706" if a["priority"] == "HIGH" else "#3b82f6"
                        action_name = a["action"].rstrip(":")
                        action_desc = ACTION_CONTEXT.get(action_name, ACTION_CONTEXT.get(a["action"], ""))
                        st.markdown(f"""
                        <div class="act-card">
                            <div style="display:flex;align-items:center;gap:12px;">
                                <div style="background:{pri_c};color:#fff;font-size:12px;font-weight:700;padding:4px 10px;border-radius:6px;font-family:JetBrains Mono,monospace;">{a["priority"]}</div>
                                <div>
                                    <div class="act-title" style="font-size:20px;font-weight:600;color:#0f172a;font-family:DM Sans,sans-serif;">{action_name}</div>
                                    {f'<div class="act-desc" style="font-size:16px;color:#64748b;margin-top:4px;font-family:DM Sans,sans-serif;">{action_desc}</div>' if action_desc else ''}
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                with tab_evidence:
                    findings = mg_parsed.get("findings", [])
                    if findings:
                        for f_item in findings:
                            sev = f_item.get("severity", "INFO")
                            sev_c = "#dc2626" if sev == "CRITICAL" else "#d97706" if sev == "HIGH" else "#3b82f6"
                            st.markdown(f"""
                            <div class="ev-card" style="border-left:4px solid {sev_c};">
                                <div style="font-size:14px;font-weight:600;color:{sev_c};font-family:JetBrains Mono,monospace;letter-spacing:1px;text-transform:uppercase;margin-bottom:6px;">{sev}</div>
                                <div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">{f_item.get("finding", "")}</div>
                            </div>
                            """, unsafe_allow_html=True)
                    else:
                        # Generate evidence from available patient data
                        ev_items = []
                        latest_lab = patient["lab_history"][-1]["results"] if patient["lab_history"] else {}
                        alt_val = latest_lab.get("ALT", {}).get("value", 0)
                        ast_val = latest_lab.get("AST", {}).get("value", 0)
                        if alt_val > 56:
                            ev_items.append(("HIGH", f"ALT is elevated at {alt_val} U/L (normal: ≤56 U/L) — indicates liver cell damage"))
                        if ast_val > 40:
                            ev_items.append(("HIGH", f"AST is elevated at {ast_val} U/L (normal: ≤40 U/L) — indicates liver or muscle damage"))
                        hepatotoxic_meds = [m["name"] for m in patient["medications"] if m.get("hepatotoxic")]
                        if hepatotoxic_meds:
                            ev_items.append(("MODERATE", f"Patient is taking known liver-toxic medication(s): {', '.join(hepatotoxic_meds)}"))
                        if patient.get("clinical_images"):
                            ev_items.append(("INFO", f"{len(patient['clinical_images'])} clinical image(s) available for review"))
                        if not ev_items:
                            ev_items.append(("INFO", "No abnormal findings detected from available data"))
                        for sev, finding in ev_items:
                            sev_c = "#dc2626" if sev in ["CRITICAL", "HIGH"] else "#d97706" if sev == "MODERATE" else "#3b82f6"
                            st.markdown(f"""
                            <div class="ev-card" style="border-left:4px solid {sev_c};">
                                <div style="font-size:14px;font-weight:600;color:{sev_c};font-family:JetBrains Mono,monospace;letter-spacing:1px;text-transform:uppercase;margin-bottom:6px;">{sev}</div>
                                <div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">{finding}</div>
                            </div>
                            """, unsafe_allow_html=True)

                with tab_images:
                    if patient_image_paths:
                        st.markdown('<div style="display:flex;flex-wrap:wrap;gap:12px;margin:12px 0;">', unsafe_allow_html=True)
                        cols = st.columns(min(len(patient_image_paths), 4))
                        for i, fp in enumerate(patient_image_paths):
                            with cols[i % len(cols)]:
                                st.image(fp, caption=os.path.basename(fp), width=150)
                        st.markdown('</div>', unsafe_allow_html=True)
                    if pipeline and pipeline.get("image_analysis"):
                        st.markdown(f'<div class="ev-card"><div class="ev-label ev-label-i" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">MedGemma Image Analysis</div><div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">{pipeline["image_analysis"]}</div></div>', unsafe_allow_html=True)
                    elif not patient_image_paths:
                        st.markdown('<div class="ev-card ev-card-info"><div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">No clinical images available for this patient.</div></div>', unsafe_allow_html=True)

                with tab_labs:
                    dates = [l["date"] for l in patient["lab_history"]]
                    alt_v = [l["results"].get("ALT", {}).get("value") for l in patient["lab_history"]]
                    ast_v = [l["results"].get("AST", {}).get("value") for l in patient["lab_history"]]

                    fig_labs = go.Figure()
                    fig_labs.add_trace(go.Scatter(x=dates, y=alt_v, name="ALT", mode="lines+markers", line=dict(color="#dc2626", width=3), marker=dict(size=10)))
                    fig_labs.add_trace(go.Scatter(x=dates, y=ast_v, name="AST", mode="lines+markers", line=dict(color="#d97706", width=3), marker=dict(size=10)))
                    fig_labs.add_hline(y=56, line_dash="dash", line_color="#94a3b8", annotation_text="ALT upper limit (56)", annotation_font_size=14)
                    fig_labs.add_hline(y=40, line_dash="dash", line_color="#94a3b8", annotation_text="AST upper limit (40)", annotation_font_size=14)
                    fig_labs.update_layout(paper_bgcolor="#fff", plot_bgcolor="#f8f9fa", font=dict(family="DM Sans, sans-serif", size=18, color="#0f172a"), height=400, margin=dict(l=60, r=20, t=30, b=60), legend=dict(font=dict(size=16)))
                    st.plotly_chart(fig_labs, use_container_width=True)

                    # Plain English lab summary
                    latest_alt = alt_v[-1] if alt_v else 0
                    latest_ast = ast_v[-1] if ast_v else 0
                    first_alt = alt_v[0] if alt_v else 0
                    first_ast = ast_v[0] if ast_v else 0
                    alt_trend = "rising" if latest_alt > first_alt else "stable" if latest_alt == first_alt else "declining"
                    ast_trend = "rising" if latest_ast > first_ast else "stable" if latest_ast == first_ast else "declining"
                    alt_status = "dangerously above" if latest_alt > 3 * 56 else "above" if latest_alt > 56 else "within"
                    ast_status = "dangerously above" if latest_ast > 3 * 40 else "above" if latest_ast > 40 else "within"

                    summary_parts = []
                    summary_parts.append(f"<strong>ALT</strong> (a key liver enzyme) is currently at <strong>{latest_alt} U/L</strong>, which is {alt_status} the normal limit of 56 U/L. Over the monitoring period, ALT has been <strong>{alt_trend}</strong>.")
                    summary_parts.append(f"<strong>AST</strong> (another liver enzyme) is currently at <strong>{latest_ast} U/L</strong>, which is {ast_status} the normal limit of 40 U/L. AST has been <strong>{ast_trend}</strong>.")
                    if latest_alt > 56 and alt_trend == "rising":
                        summary_parts.append("⚠️ <strong>This is concerning</strong> — liver enzymes are elevated and getting worse over time, suggesting ongoing liver injury that needs immediate attention.")
                    elif latest_alt > 56:
                        summary_parts.append("⚠️ Liver enzymes are elevated, though the trend appears to be stabilizing. Continued monitoring is important.")
                    else:
                        summary_parts.append("✅ Liver enzymes are within normal limits. No signs of liver injury at this time.")

                    st.markdown(f"""
                    <div class="ev-card ev-card-info">
                        <div class="ev-label ev-label-i" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">📋 What This Chart Means</div>
                        <div class="ev-body" style="font-size:18px;line-height:30px;color:#334155;font-family:DM Sans,sans-serif;">{"<br><br>".join(summary_parts)}</div>
                    </div>
                    """, unsafe_allow_html=True)

                with tab_icsr:
                    # Override: If patient has critical risk score or Hy's Law, always recommend ICSR
                    should_file_icsr = mg_parsed["icsr_should_file"] or mg_parsed.get("hys_law_met", False) or risk["total_score"] >= 70
                    if should_file_icsr:
                        st.markdown(f'<div class="ev-card ev-card-critical"><div class="ev-label ev-label-c" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">⚠️ ICSR Filing Recommended</div><div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">Based on this patient\'s risk level and lab findings, an Individual Case Safety Report (ICSR) should be filed. ICSRs are standardized reports sent to regulators (like the FDA) to document suspected adverse drug reactions.</div></div>', unsafe_allow_html=True)
                        
                        # Patient ICSR PDF download
                        patient_pdf_data, patient_pdf_ext = generate_patient_report_pdf(patient, risk, mg_parsed, pipeline)
                        patient_mime = "application/pdf" if patient_pdf_ext == "pdf" else "text/plain"
                        st.download_button(
                            label=f"📄 Download ICSR Patient Report — {patient['demographics']['name']}",
                            data=patient_pdf_data,
                            file_name=f"sigveil_ICSR_{patient['id']}_{datetime.now().strftime('%Y%m%d')}.{patient_pdf_ext}",
                            mime=patient_mime,
                            use_container_width=True,
                            key="patient_icsr_pdf_export"
                        )
                    else:
                        st.markdown(f'<div class="ev-card ev-card-success"><div class="ev-label ev-label-g" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">ICSR Not Required</div><div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">Based on current findings, a formal safety report is not needed at this time. If the patient\'s condition worsens, this recommendation will be reassessed.</div></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="ev-card ev-card-info"><div class="ev-label ev-label-i" style="font-size:14px;font-family:JetBrains Mono,monospace;letter-spacing:1.2px;text-transform:uppercase;">MedGemma ICSR Assessment</div><div class="ev-body" style="font-size:20px;line-height:34px;color:#334155;font-family:DM Sans,sans-serif;">{mg_parsed["icsr_recommendation"]}</div></div>', unsafe_allow_html=True)

# ── FOOTER ──
st.markdown("---")
st.markdown('<div style="text-align:center;color:#80868b;font-size:14px;padding:8px 0;">Sigveil · Post-Market Drug Surveillance · Powered by MedGemma 1.5 4B · MedGemma Impact Challenge 2026 · Synthetic data · Not for clinical use</div>', unsafe_allow_html=True)

