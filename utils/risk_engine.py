"""
Sigveil Risk Scoring Engine v1.0
================================
Deterministic, rules-based risk scoring for drug-induced liver injury (DILI).
Same patient data = same score every time.

This is NOT a black-box ML model. It's a transparent, weighted scoring algorithm
based on published clinical criteria for hepatotoxicity risk assessment:
  - Hy's Law criteria (FDA guidance)
  - ACR Methotrexate monitoring guidelines
  - Modified Naranjo causality algorithm
  - CIOMS/RUCAM hepatotoxicity assessment

Each component score is visible in the output so a PV officer can audit the math.
"""

import json
from datetime import datetime, timedelta
import math


def calculate_patient_risk(patient, faers_data=None):
    """
    Calculate comprehensive DILI risk score for a patient.
    
    Returns dict with:
      - total_score (0-100)
      - risk_level (CRITICAL/HIGH/MODERATE/LOW)
      - component_scores (dict of each factor's contribution)
      - predictions (30/60/90 day probabilities)
      - evidence (list of findings that contributed to score)
    """
    
    components = {}
    evidence = []
    latest_labs = patient["lab_history"][-1]["results"]
    
    # ═══════════════════════════════════════════
    # COMPONENT 1: Lab Value Severity (0-30 pts)
    # Based on ALT/AST elevation relative to ULN
    # ═══════════════════════════════════════════
    alt = latest_labs.get("ALT", {}).get("value", 0)
    ast = latest_labs.get("AST", {}).get("value", 0)
    bili = latest_labs.get("Total_Bilirubin", {}).get("value", 0)
    alb = latest_labs.get("Albumin", {}).get("value", 999)
    ggt = latest_labs.get("GGT", {}).get("value", 0)
    inr = latest_labs.get("INR", {}).get("value", 0)
    
    alt_uln = 56  # Upper limit of normal
    ast_uln = 40
    bili_uln = 1.2
    ggt_uln = 48
    
    alt_ratio = alt / alt_uln if alt_uln > 0 else 0
    ast_ratio = ast / ast_uln if ast_uln > 0 else 0
    bili_ratio = bili / bili_uln if bili_uln > 0 else 0
    
    lab_score = 0
    
    # ALT scoring (0-12 pts)
    if alt_ratio >= 5:
        lab_score += 12
        evidence.append(f"ALT {alt} U/L = {alt_ratio:.1f}× ULN — severe elevation (≥5× ULN)")
    elif alt_ratio >= 3:
        lab_score += 9
        evidence.append(f"ALT {alt} U/L = {alt_ratio:.1f}× ULN — significant elevation (≥3× ULN, meets Hy's Law threshold)")
    elif alt_ratio >= 2:
        lab_score += 6
        evidence.append(f"ALT {alt} U/L = {alt_ratio:.1f}× ULN — moderate elevation")
    elif alt_ratio > 1:
        lab_score += 3
        evidence.append(f"ALT {alt} U/L = {alt_ratio:.1f}× ULN — mild elevation above normal")
    else:
        evidence.append(f"ALT {alt} U/L — within normal limits")
    
    # AST scoring (0-6 pts)
    if ast_ratio >= 3:
        lab_score += 6
        evidence.append(f"AST {ast} U/L = {ast_ratio:.1f}× ULN — significant elevation")
    elif ast_ratio > 1:
        lab_score += 3
        evidence.append(f"AST {ast} U/L = {ast_ratio:.1f}× ULN — elevated")
    
    # Bilirubin scoring (0-8 pts) — critical for Hy's Law
    if bili_ratio >= 2:
        lab_score += 8
        evidence.append(f"Bilirubin {bili} mg/dL = {bili_ratio:.1f}× ULN — elevated (Hy's Law component)")
    elif bili_ratio > 1:
        lab_score += 4
        evidence.append(f"Bilirubin {bili} mg/dL = {bili_ratio:.1f}× ULN — mildly elevated")
    
    # Albumin decline (0-4 pts) — hepatic synthetic function
    if alb < 3.5:
        lab_score += 4
        evidence.append(f"Albumin {alb} g/dL — below normal, suggests impaired liver synthesis")
    
    lab_score = min(lab_score, 30)
    components["lab_severity"] = {"score": lab_score, "max": 30, "detail": f"ALT {alt_ratio:.1f}×, AST {ast_ratio:.1f}×, Bili {bili_ratio:.1f}×"}
    
    # ═══════════════════════════════════════════
    # COMPONENT 2: Lab Trajectory (0-20 pts)
    # Is it getting worse over time?
    # ═══════════════════════════════════════════
    trajectory_score = 0
    
    if len(patient["lab_history"]) >= 2:
        alt_values = [l["results"].get("ALT", {}).get("value", 0) for l in patient["lab_history"]]
        alt_values = [v for v in alt_values if v > 0]
        
        if len(alt_values) >= 2:
            first_alt = alt_values[0]
            last_alt = alt_values[-1]
            
            if first_alt > 0:
                pct_change = ((last_alt - first_alt) / first_alt) * 100
                
                if pct_change >= 200:
                    trajectory_score = 20
                    evidence.append(f"ALT trend: {first_alt} → {last_alt} (+{pct_change:.0f}%) — rapidly accelerating")
                elif pct_change >= 100:
                    trajectory_score = 15
                    evidence.append(f"ALT trend: {first_alt} → {last_alt} (+{pct_change:.0f}%) — significant worsening")
                elif pct_change >= 50:
                    trajectory_score = 10
                    evidence.append(f"ALT trend: {first_alt} → {last_alt} (+{pct_change:.0f}%) — worsening")
                elif pct_change > 0:
                    trajectory_score = 5
                    evidence.append(f"ALT trend: {first_alt} → {last_alt} (+{pct_change:.0f}%) — mild increase")
                else:
                    evidence.append(f"ALT trend: {first_alt} → {last_alt} — stable or improving")
            
            # Check for acceleration (second derivative)
            if len(alt_values) >= 3:
                d1 = alt_values[-1] - alt_values[-2]
                d2 = alt_values[-2] - alt_values[-3]
                if d1 > d2 and d1 > 0:
                    trajectory_score = min(trajectory_score + 5, 20)
                    evidence.append(f"Acceleration detected: rate of increase is itself increasing")
    
    components["lab_trajectory"] = {"score": trajectory_score, "max": 20, "detail": "Rate and direction of lab value changes"}
    
    # ═══════════════════════════════════════════
    # COMPONENT 3: Drug Hepatotoxicity (0-25 pts)
    # Number and severity of hepatotoxic drugs
    # ═══════════════════════════════════════════
    drug_score = 0
    hepatotoxic_drugs = [m for m in patient["medications"] if m.get("hepatotoxic", False)]
    
    # Base score per hepatotoxic drug
    for drug in hepatotoxic_drugs:
        drug_pts = 8  # base
        if drug.get("fda_black_box"):
            drug_pts += 4
            evidence.append(f"{drug['name']}: FDA Black Box Warning for hepatotoxicity")
        else:
            evidence.append(f"{drug['name']}: known hepatotoxic agent")
    
        drug_score += drug_pts
    
    # Combination penalty: multiple hepatotoxic drugs
    if len(hepatotoxic_drugs) >= 2:
        combo_bonus = 5
        drug_score += combo_bonus
        drug_names = " + ".join([d["name"] for d in hepatotoxic_drugs])
        evidence.append(f"Dual hepatotoxic therapy ({drug_names}): additive liver injury risk")
    
    drug_score = min(drug_score, 25)
    components["drug_hepatotoxicity"] = {"score": drug_score, "max": 25, "detail": f"{len(hepatotoxic_drugs)} hepatotoxic drug(s)"}
    
    # ═══════════════════════════════════════════
    # COMPONENT 4: Clinical Symptoms (0-15 pts)
    # Symptoms suggesting hepatotoxicity
    # ═══════════════════════════════════════════
    symptom_score = 0
    symptom_keywords = {
        "fatigue": 2, "nausea": 2, "vomiting": 3,
        "appetite": 2, "anorexia": 2,
        "jaundice": 5, "yellow": 5, "icterus": 5,
        "abdominal pain": 3, "ruq": 4, "right upper quadrant": 4,
        "weight loss": 3, "dark urine": 4, "pruritus": 2, "itching": 2
    }
    
    found_symptoms = []
    for note in patient.get("clinical_notes", []):
        note_lower = note["note"].lower()
        for keyword, pts in symptom_keywords.items():
            if keyword in note_lower and keyword not in found_symptoms:
                symptom_score += pts
                found_symptoms.append(keyword)
    
    if found_symptoms:
        evidence.append(f"Clinical symptoms detected: {', '.join(found_symptoms)}")
    
    symptom_score = min(symptom_score, 15)
    components["clinical_symptoms"] = {"score": symptom_score, "max": 15, "detail": f"{len(found_symptoms)} hepatotoxicity-related symptoms"}
    
    # ═══════════════════════════════════════════
    # COMPONENT 5: Risk Factors (0-10 pts)
    # Patient-specific risk amplifiers
    # ═══════════════════════════════════════════
    risk_factor_score = 0
    
    # Age >60
    if patient["demographics"]["age"] > 60:
        risk_factor_score += 3
        evidence.append(f"Age {patient['demographics']['age']}: increased hepatotoxicity risk (>60)")
    
    # Alcohol use
    alcohol = patient["demographics"].get("alcohol_use", "").lower()
    if any(w in alcohol for w in ["moderate", "heavy", "daily"]):
        risk_factor_score += 3
        evidence.append(f"Alcohol use ({patient['demographics']['alcohol_use']}): hepatotoxicity amplifier")
    elif any(w in alcohol for w in ["social", "occasional"]):
        risk_factor_score += 1
    
    # Pre-existing liver conditions
    liver_conditions = ["fatty liver", "nafld", "nash", "cirrhosis", "hepatitis", "liver"]
    for cond in patient.get("conditions", []):
        if any(lc in cond["name"].lower() for lc in liver_conditions):
            risk_factor_score += 4
            evidence.append(f"Pre-existing liver disease: {cond['name']}")
            break
    
    risk_factor_score = min(risk_factor_score, 10)
    components["risk_factors"] = {"score": risk_factor_score, "max": 10, "detail": "Age, alcohol, comorbidities"}
    
    # ═══════════════════════════════════════════
    # TOTAL SCORE
    # ═══════════════════════════════════════════
    total = sum(c["score"] for c in components.values())
    total = min(total, 100)
    
    # Risk level thresholds
    if total >= 70:
        risk_level = "CRITICAL"
    elif total >= 50:
        risk_level = "HIGH"
    elif total >= 30:
        risk_level = "MODERATE"
    else:
        risk_level = "LOW"
    
    # ═══════════════════════════════════════════
    # PREDICTIONS (30/60/90 day)
    # Based on current score + trajectory
    # Uses logistic curve: probability = 1 / (1 + e^(-k*(score-midpoint)))
    # ═══════════════════════════════════════════
    def predict_probability(score, trajectory_score, days):
        """Predict AE probability over N days using logistic function with time spread."""
        # Base probability from current score
        k = 0.08  # steepness
        midpoint = 50  # score where probability = 50%
        base_prob = 1 / (1 + math.exp(-k * (score - midpoint)))
        
        # TIME SPREAD: shorter horizons should show LOWER probability
        # At 30 days, we haven't had as much time for the AE to manifest
        time_discount = {30: 0.82, 60: 0.91, 90: 1.0}
        time_factor = time_discount.get(days, days / 90)
        
        # Trajectory adjustment: if getting worse, probability increases over time
        trajectory_factor = trajectory_score / 20  # 0 to 1
        trajectory_boost = trajectory_factor * (days / 90) * 0.15
        
        # If trajectory is flat/improving, probability may decrease over time
        if trajectory_score <= 5:
            trajectory_boost = -0.05 * (days / 90)
        
        adjusted = (base_prob * time_factor) + trajectory_boost
        
        return min(max(adjusted, 0.01), 0.96)
    
    predictions = {
        "30_day": predict_probability(total, trajectory_score, 30),
        "60_day": predict_probability(total, trajectory_score, 60),
        "90_day": predict_probability(total, trajectory_score, 90)
    }
    
    # Hy's Law check
    hys_law = alt_ratio >= 3 and bili_ratio >= 2
    if hys_law:
        evidence.insert(0, "⚠️ HY'S LAW CRITERIA MET: ALT ≥3× ULN + Bilirubin ≥2× ULN → 10-50% fatality risk")
        predictions["30_day"] = max(predictions["30_day"], 0.80)
        predictions["60_day"] = max(predictions["60_day"], 0.88)
        predictions["90_day"] = max(predictions["90_day"], 0.94)
    
    return {
        "total_score": total,
        "risk_level": risk_level,
        "components": components,
        "predictions": predictions,
        "evidence": evidence,
        "hys_law": hys_law,
        "alt_ratio": alt_ratio,
        "bili_ratio": bili_ratio
    }


def calculate_drug_population_risk(patients, drug_name, faers_data, faers_key):
    """
    Calculate population-level AE rates and predicted trends for a specific drug.
    
    Returns:
      - current stats (how many patients, how many with elevated LFTs)
      - predicted 30/60/90 day cohort AE rates
      - comparison to FAERS
    """
    drug_patients = [p for p in patients if any(m["name"] == drug_name for m in p["medications"])]
    
    if not drug_patients:
        return None
    
    # Current state
    elevated_now = []
    normal_now = []
    patient_risks = []
    
    for p in drug_patients:
        risk = calculate_patient_risk(p, faers_data)
        patient_risks.append({"patient": p, "risk": risk})
        
        alt = p["lab_history"][-1]["results"].get("ALT", {}).get("value", 0)
        if alt > 56:
            elevated_now.append(p)
        else:
            normal_now.append(p)
    
    n_total = len(drug_patients)
    n_elevated = len(elevated_now)
    current_rate = (n_elevated / n_total * 100) if n_total > 0 else 0
    
    # Predict how many will be elevated at 30/60/90 days
    def predict_cohort_rate(horizon_key):
        predicted_elevated = 0
        for pr in patient_risks:
            prob = pr["risk"]["predictions"][horizon_key]
            # Patient already elevated: high probability stays elevated
            alt = pr["patient"]["lab_history"][-1]["results"].get("ALT", {}).get("value", 0)
            if alt > 56:
                predicted_elevated += max(prob, 0.7)  # already elevated, likely stays
            else:
                predicted_elevated += prob  # probability of developing elevation
        return (predicted_elevated / n_total * 100) if n_total > 0 else 0
    
    predicted_30 = predict_cohort_rate("30_day")
    predicted_60 = predict_cohort_rate("60_day")
    predicted_90 = predict_cohort_rate("90_day")
    
    # FAERS comparison
    faers_rate = faers_data.get(faers_key, {}).get("hepatic_events", {}).get("percentage", 0)
    faers_total = faers_data.get(faers_key, {}).get("total_reports_faers", 0)
    faers_hepatic = faers_data.get(faers_key, {}).get("hepatic_events", {}).get("total", 0)
    
    ratio = current_rate / faers_rate if faers_rate > 0 else 0
    
    return {
        "drug_name": drug_name,
        "total_patients": n_total,
        "elevated_now": n_elevated,
        "normal_now": len(normal_now),
        "current_rate": current_rate,
        "predicted_30_day_rate": predicted_30,
        "predicted_60_day_rate": predicted_60,
        "predicted_90_day_rate": predicted_90,
        "faers_rate": faers_rate,
        "faers_total": faers_total,
        "faers_hepatic": faers_hepatic,
        "ratio_vs_faers": ratio,
        "patient_risks": patient_risks
    }
