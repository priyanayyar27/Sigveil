# 🛡️ Sigveil — Multimodal Pharmacovigilance Intelligence

**Built for the MedGemma Impact Challenge 2026**

Sigveil is a multimodal AI-powered pharmacovigilance platform that detects and predicts adverse drug reactions (ADRs) by simultaneously analyzing lab reports, EHR medication data, and clinical notes using Google's MedGemma 1.5 4B foundation model.

## The Problem

Drug-related morbidity and mortality costs **$528.4 billion annually** in the US — 16% of total healthcare expenditures (Watanabe et al., Annals of Pharmacotherapy, 2018). Yet **94% of adverse drug events go unreported** (Hazell & Shakir, Drug Safety, 2006). Current pharmacovigilance systems are reactive, text-only, and miss the multimodal signals that could save lives.

## What Sigveil Does

### Three-Layer Architecture:

**Layer 1 — DETECT:** MedGemma analyzes three data modalities simultaneously:
- 🔬 **Lab Reports**: Extracts values, identifies trends, calculates ULN multiples, assesses Hy's Law criteria
- 💊 **EHR/Medications**: Identifies hepatotoxic drugs, drug interactions, cumulative exposure risk
- 📝 **Clinical Notes**: Extracts symptom timelines, flags clinician attribution gaps, detects self-report discrepancies

**Layer 2 — PREDICT:** Synthesizes multimodal findings into a patient-level risk score with:
- 30-day and 90-day ADR probability predictions
- Evidence chain linking each data modality to the risk assessment
- AI-assisted causality assessment (Modified Naranjo Algorithm)

**Layer 3 — ACT:** Generates actionable outputs:
- Priority-ranked clinical recommendations
- Auto-drafted ICSR/MedWatch reports
- Drug-level signal detection (hospital rate vs. FAERS national data)

## Why MedGemma?

Sigveil uses MedGemma 1.5 4B because it's the **only** open-weight model that can:
1. **Read lab report documents** (document understanding — macro F1: 78%)
2. **Understand FHIR/EHR records** (EHRQA: 90%)
3. **Reason about medical text** (MedQA: 69%)
4. **Run on-premise** on a single GPU (4B parameters) — patient data never leaves the firewall

No other model combines all four capabilities in a privacy-preserving, deployable package.

## Running the Demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data

All patient data is **synthetic** — no real patient information is used. FAERS reference rates are derived from the publicly accessible openFDA database.

## Technical Stack

- **AI Model**: MedGemma 1.5 4B (google/medgemma-1.5-4b-it)
- **Frontend**: Streamlit + Plotly
- **Data Format**: FHIR-aligned JSON
- **Deployment**: Single GPU on-premise or Hugging Face Spaces

## Author

Built by Priyanka (Pri) — UC Davis MSBA candidate with 10+ years in pharmaceutical marketing (GSK), strategy & operations (Agoda/Booking Holdings), and product development.

## References

- Watanabe et al. (2018). Cost of Prescription Drug-Related Morbidity and Mortality. Annals of Pharmacotherapy. $528.4B annually.
- Hazell & Shakir (2006). Under-Reporting of Adverse Drug Reactions. Drug Safety. 94% underreporting.
- AHRQ PSNet. Reducing and Preventing Adverse Drug Events. 770,000+ annual injuries.
- Sellergren et al. (2025). MedGemma Technical Report. arXiv:2507.05201.
- openFDA FAERS Database (2004-2025).
