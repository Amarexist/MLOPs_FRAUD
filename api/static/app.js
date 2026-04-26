const form = document.getElementById("prediction-form");
const submitBtn = document.getElementById("submit-btn");
const sampleBtn = document.getElementById("sample-btn");
const resultCard = document.getElementById("result-card");
const errorCard = document.getElementById("error-card");
const riskBadge = document.getElementById("risk-badge");
const probabilityEl = document.getElementById("fraud-probability");
const rawPredictionEl = document.getElementById("raw-prediction");
const resultInsightEl = document.getElementById("result-insight");
const scoreRingEl = document.getElementById("score-ring");
const inlineWarningEl = document.getElementById("inline-warning");
const apiStatusEl = document.getElementById("api-status");
const presetButtons = document.querySelectorAll("[data-scenario]");

function resolveApiBaseUrl() {
  const configured = window.localStorage.getItem("fraudApiBaseUrl");
  if (configured) {
    return configured.replace(/\/$/, "");
  }

  const isFileProtocol = window.location.protocol === "file:";
  const isFastApiOrigin = window.location.protocol.startsWith("http") && window.location.port === "8000";
  return isFileProtocol || !isFastApiOrigin ? "http://localhost:8000" : "";
}

const API_BASE_URL = resolveApiBaseUrl();

function apiUrl(path) {
  return `${API_BASE_URL}${path}`;
}

function setError(message) {
  errorCard.textContent = message;
  errorCard.hidden = false;
}

function clearError() {
  errorCard.hidden = true;
  errorCard.textContent = "";
}

function setApiStatus(text, stateClass) {
  apiStatusEl.textContent = text;
  apiStatusEl.className = `status ${stateClass}`;
}

async function checkApiStatus() {
  try {
    const response = await fetch(apiUrl("/health"));
    if (!response.ok) {
      throw new Error("Health check failed");
    }

    const data = await response.json();
    const isReady = data.status === "ok";
    setApiStatus(isReady ? "API Online" : "Model Unavailable", isReady ? "status-up" : "status-down");
  } catch (error) {
    setApiStatus("API Offline", "status-down");
  }
}

function applyScenario(name) {
  const scenarios = {
    normal: {
      step: 9,
      type: "PAYMENT",
      amount: 1850,
      oldbalanceOrg: 2200,
      newbalanceOrig: 350,
      oldbalanceDest: 7200,
      newbalanceDest: 9050,
    },
    suspicious: {
      step: 1,
      type: "TRANSFER",
      amount: 500000,
      oldbalanceOrg: 500000,
      newbalanceOrig: 0,
      oldbalanceDest: 0,
      newbalanceDest: 0,
    },
  };

  const selected = scenarios[name];
  if (!selected) {
    return;
  }

  for (const [key, value] of Object.entries(selected)) {
    const field = form.elements.namedItem(key);
    if (field) {
      field.value = String(value);
    }
  }

  evaluateInlineWarning();
}

function evaluateInlineWarning() {
  const payload = getPayload();
  const senderDrop = payload.oldbalanceOrg - payload.newbalanceOrig;
  const receiverIncrease = payload.newbalanceDest - payload.oldbalanceDest;
  const expected = payload.amount;
  const mismatch = Math.abs(senderDrop - expected) > 0.01 || Math.abs(receiverIncrease - expected) > 0.01;

  if (mismatch && payload.amount > 0) {
    inlineWarningEl.textContent = "Balance deltas do not match the amount exactly. This can be a suspicious signal in fraud analysis.";
    inlineWarningEl.hidden = false;
  } else {
    inlineWarningEl.hidden = true;
    inlineWarningEl.textContent = "";
  }
}

function setResult(data) {
  const probability = Number(data.fraud_probability || 0);
  const isHighRisk = Number(data.fraud_prediction) === 1 || probability >= 0.5;

  probabilityEl.textContent = `${(probability * 100).toFixed(2)}%`;
  rawPredictionEl.textContent = `Model prediction: ${data.fraud_prediction} (${isHighRisk ? "fraud" : "non-fraud"})`;
  resultInsightEl.textContent = isHighRisk
    ? "High-risk profile detected. Consider holding this transaction for manual review and additional verification."
    : "Low-risk profile detected. Transaction characteristics look consistent with normal activity.";

  scoreRingEl.style.setProperty("--score", String(Math.min(100, Math.max(0, probability * 100))));
  scoreRingEl.classList.toggle("high", isHighRisk);

  riskBadge.textContent = isHighRisk ? "High Risk" : "Low Risk";
  riskBadge.classList.toggle("high", isHighRisk);
  resultCard.hidden = false;
}

function getPayload() {
  const formData = new FormData(form);
  return {
    step: Number(formData.get("step")),
    type: String(formData.get("type")),
    amount: Number(formData.get("amount")),
    oldbalanceOrg: Number(formData.get("oldbalanceOrg")),
    newbalanceOrig: Number(formData.get("newbalanceOrig")),
    oldbalanceDest: Number(formData.get("oldbalanceDest")),
    newbalanceDest: Number(formData.get("newbalanceDest")),
  };
}

sampleBtn.addEventListener("click", () => {
  applyScenario("suspicious");
  form.requestSubmit();
});

for (const button of presetButtons) {
  button.addEventListener("click", () => {
    applyScenario(button.getAttribute("data-scenario"));
  });
}

form.addEventListener("input", evaluateInlineWarning);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearError();
  evaluateInlineWarning();
  submitBtn.disabled = true;
  submitBtn.textContent = "Scoring...";
  form.setAttribute("aria-busy", "true");

  try {
    const response = await fetch(apiUrl("/predict"), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(getPayload()),
    });

    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || `Request failed with ${response.status}`);
    }

    const data = await response.json();
    setResult(data);
  } catch (error) {
    setError(error.message || "Failed to get prediction.");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Predict Fraud Risk";
    form.setAttribute("aria-busy", "false");
  }
});

checkApiStatus();
evaluateInlineWarning();
