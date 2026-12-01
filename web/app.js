const $ = (id) => document.getElementById(id);
let featureNames = [];

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const body = await response.json().catch(() => ({ detail: "Unexpected server response" }));
  if (!response.ok) throw new Error(body.detail || "Request failed");
  return body;
}

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[character]);
}

function setServiceStatus(status) {
  const indicator = document.querySelector(".status-dot");
  if (indicator) {
    indicator.classList.toggle("is-ready", status === "ready");
    indicator.classList.toggle("is-offline", status === "offline");
  }
  $("model-status").classList.toggle("is-ready", status === "ready");
  $("model-status").classList.toggle("is-offline", status === "offline");
}

async function loadSchema() {
  try {
    const data = await api("/api/v1/model/schema");
    featureNames = data.features;
    $("feature-help").textContent =
      `${data.feature_count} numeric inputs from the trained model. Threshold: ${Number(data.threshold).toFixed(4)}`;
    $("feature-fields").innerHTML = featureNames.map((name, index) =>
      `<label title="${esc(name)}">${esc(name)}<input type="number" step="any" name="feature_${index}" value="0" required></label>`
    ).join("");

    $("model-status").textContent = "Ready";
    setServiceStatus("ready");
    $("model-foot").textContent = `${data.feature_count} features · Random Forest`;
    $("api-status").textContent = "API connected";
    $("form-message").textContent = "Enter the model features or load a synthetic sample.";
  } catch (error) {
    $("feature-help").textContent = "Model schema unavailable. Check that model artifacts are present.";
    $("feature-fields").innerHTML = `<div class="empty">${esc(error.message)}</div>`;
    $("model-status").textContent = "Offline";
    setServiceStatus("offline");
    $("model-foot").textContent = "Model artifacts unavailable";
    $("api-status").textContent = "Model unavailable";
  }
}

async function refresh() {
  try {
    const [all, flagged] = await Promise.all([
      api("/api/v1/transactions?limit=1"),
      api("/api/v1/transactions?flagged_only=true&limit=1"),
    ]);
    $("total-count").textContent = all.total.toLocaleString();
    $("flagged-count").textContent = flagged.total.toLocaleString();

    const data = await api("/api/v1/transactions?limit=20");
    $("transactions-body").innerHTML = data.items.length
      ? data.items.map((transaction) => {
          const date = new Date(transaction.created_at).toLocaleString();
          const reference = transaction.external_id || `#${transaction.id}`;
          const score = transaction.risk_score === null
            ? "—"
            : `${Number(transaction.risk_score).toFixed(2)}%`;
          const statusClass = transaction.is_flagged ? "flagged" : "";
          const statusLabel = transaction.is_flagged ? "Flagged" : "Clear";
          return `<tr>
            <td>${esc(reference)}</td>
            <td>${esc(transaction.currency)} ${Number(transaction.amount).toLocaleString()}</td>
            <td>${score}</td>
            <td><span class="badge ${esc(transaction.risk_level)}">${esc(transaction.risk_level)}</span></td>
            <td class="decision ${statusClass}">${statusLabel}</td>
            <td>${esc(date)}</td>
          </tr>`;
        }).join("")
      : '<tr><td colspan="6" class="empty">No assessments yet. Score your first transaction above.</td></tr>';
  } catch (error) {
    $("transactions-body").innerHTML =
      `<tr><td colspan="6" class="empty">${esc(error.message)}</td></tr>`;
  }
}

$("score-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!featureNames.length) {
    $("form-message").textContent = "Model schema is unavailable.";
    return;
  }

  const form = new FormData(event.currentTarget);
  const features = {};
  featureNames.forEach((name, index) => {
    features[name] = Number(form.get(`feature_${index}`));
  });

  const payload = {
    external_id: form.get("external_id") || null,
    amount: Number(form.get("amount")),
    currency: form.get("currency"),
    channel: form.get("channel"),
    sender_account: form.get("sender_account"),
    receiver_account: form.get("receiver_account"),
    features,
  };

  $("score-btn").disabled = true;
  $("score-btn").textContent = "Scoring transaction…";
  $("form-message").textContent = "Sending features to the model…";

  try {
    const transaction = await api("/api/v1/transactions/score", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    $("result").classList.remove("hidden");
    $("result").innerHTML = `
      <div class="result-top">
        <div>
          <div class="result-label">Model risk score</div>
          <div class="result-score">${Number(transaction.risk_score).toFixed(2)}<small>%</small></div>
        </div>
        <span class="badge ${esc(transaction.risk_level)}">${esc(transaction.risk_level)}</span>
      </div>
      <p>${esc(transaction.recommendation)}</p>
      <div class="result-meta">Model output: ${(Number(transaction.model_probability) * 100).toFixed(2)}% · Review decision: ${transaction.is_flagged ? "Flagged for human review" : "No alert triggered"}</div>`;
    $("form-message").textContent = "Assessment saved to history.";
    await refresh();
    $("result").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    $("form-message").textContent = error.message;
  } finally {
    $("score-btn").disabled = false;
    $("score-btn").textContent = "Run fraud assessment";
  }
});

$("demo-btn").addEventListener("click", async () => {
  const button = $("demo-btn");
  button.disabled = true;
  $("form-message").textContent = "Loading a synthetic sample…";

  try {
    const sample = await api("/api/v1/demo/sample");
    const form = $("score-form");

    for (const [key, value] of Object.entries(sample.transaction)) {
      const input = form.elements.namedItem(key);
      if (input) input.value = value;
    }
    featureNames.forEach((name, index) => {
      const input = document.querySelector(`#feature-fields input[name="feature_${index}"]`);
      if (input) input.value = sample.features[name];
    });

    $("form-message").textContent = "Sample loaded. Scoring the transaction…";
    form.requestSubmit();
  } catch (error) {
    $("form-message").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

$("investigation-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = $("investigation-submit");
  button.disabled = true;
  button.textContent = "Investigating…";
  $("investigation-status").textContent = "Retrieving guidance and transaction context…";

  try {
    const result = await api("/api/v1/investigation/chat", {
      method: "POST",
      body: JSON.stringify({ message: $("investigation-message").value.trim() }),
    });
    $("investigation-answer").classList.remove("hidden");
    $("investigation-answer").innerHTML =
      `<div class="eyebrow">${esc(result.agent)} · ${esc(result.retrieval)}</div><p>${esc(result.answer)}</p>`;
    $("investigation-status").textContent = "Check the evidence and use human review.";
  } catch (error) {
    $("investigation-status").textContent = error.message;
    $("investigation-answer").classList.remove("hidden");
    $("investigation-answer").textContent = error.message;
  } finally {
    button.disabled = false;
    button.textContent = "Ask assistant";
  }
});

$("zero-btn").addEventListener("click", () => {
  document.querySelectorAll("#feature-fields input").forEach((input) => {
    input.value = "0";
  });
});
$("refresh-btn").addEventListener("click", refresh);

loadSchema();
refresh();
