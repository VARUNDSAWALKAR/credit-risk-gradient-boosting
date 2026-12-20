const GRADE_W = { A: -1.40, B: -0.85, C: -0.55, D: 1.15, E: 1.45, F: 1.75, G: 3.10 };
const HOME_W = { OWN: -1.05, MORTGAGE: -0.55, RENT: 0.65, OTHER: 0.55 };
const INTENT_W = { VENTURE: -0.45, EDUCATION: -0.30, PERSONAL: -0.10, HOMEIMPROVEMENT: 0.25, MEDICAL: 0.30, DEBTCONSOLIDATION: 0.38 };

function localScore(d) {
  const lpi = d.loan_amnt / Math.max(d.person_income, 1000);
  let logit = -1.65 + (GRADE_W[d.loan_grade] || 0) + (HOME_W[d.person_home_ownership] || 0) + (INTENT_W[d.loan_intent] || 0);
  logit += d.cb_person_default_on_file === "Y" ? 0.55 : -0.15;
  logit += 0.14 * (d.loan_int_rate - 11.0) - 0.04 * Math.min(d.person_emp_length, 20);
  if (lpi > 0.30) logit += 2.15 + 3.0 * (lpi - 0.30);
  else if (lpi > 0.15) logit += 0.65 * ((lpi - 0.15) / 0.15);
  else logit -= 0.45;
  const prob = 1 / (1 + Math.exp(-logit));
  const pred = prob >= 0.5 ? 1 : 0;
  return {
    default_probability: Number(prob.toFixed(4)),
    predicted_class: pred,
    prediction_label: pred === 1 ? "Default (High Risk)" : "Non-Default (Approved)",
    risk_band: prob >= 0.5 ? "High Risk" : (prob >= 0.25 ? "Moderate Risk" : "Low Risk"),
    computed_loan_percent_income: Number(lpi.toFixed(3)),
    scoring_engine: "Client-Side Fallback Engine",
  };
}

document.getElementById("risk-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {
    person_age: Number(document.getElementById("person_age").value),
    person_income: Number(document.getElementById("person_income").value),
    person_emp_length: Number(document.getElementById("person_emp_length").value),
    loan_amnt: Number(document.getElementById("loan_amnt").value),
    loan_int_rate: Number(document.getElementById("loan_int_rate").value),
    person_home_ownership: document.getElementById("person_home_ownership").value,
    loan_grade: document.getElementById("loan_grade").value,
    loan_intent: document.getElementById("loan_intent").value,
    cb_person_default_on_file: document.getElementById("cb_person_default_on_file").value,
  };
  let res;
  try {
    const r = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!r.ok) throw new Error("API unavailable");
    res = await r.json();
  } catch {
    res = localScore(payload);
  }
  const box = document.getElementById("result-box");
  box.style.display = "block";
  box.className = "result-box " + (res.risk_band === "High Risk" ? "high" : res.risk_band === "Moderate Risk" ? "mod" : "low");
  box.innerHTML = `
    <strong>Prediction:</strong> ${res.prediction_label} (${res.risk_band})<br>
    <strong>Estimated Default Probability:</strong> ${(res.default_probability * 100).toFixed(1)}% &nbsp;|&nbsp;
    <strong>Loan-to-Income Ratio:</strong> ${(res.computed_loan_percent_income * 100).toFixed(1)}%<br>
    <small>Engine: ${res.scoring_engine}</small>
  `;
});
