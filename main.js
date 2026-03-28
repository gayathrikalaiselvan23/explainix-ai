document.addEventListener("DOMContentLoaded", () => {
  initUploadPage();
  initDashboardPage();
  initExplainPage();
});

function initUploadPage() {
  const form = document.getElementById("uploadForm");
  const dataFile = document.getElementById("dataFile");
  const targetColumn = document.getElementById("targetColumn");
  const fileHint = document.getElementById("fileHint");
  const spinner = document.getElementById("spinnerOverlay");

  if (!form || !dataFile) return;

  dataFile.addEventListener("change", () => {
    const file = dataFile.files[0];
    if (!file) return;
    fileHint.textContent = `Selected file: ${file.name}`;
    const reader = new FileReader();

    reader.onload = (event) => {
      const text = event.target.result;
      const firstLine = text.split(/\r?\n/)[0];
      const columns = firstLine.split(",").map((header) => header.trim()).filter(Boolean);
      if (columns.length) {
        targetColumn.innerHTML = `<option value="">Auto detect target</option>` + columns.map((col) => `<option value="${col}">${col}</option>`).join("");
      }
    };

    reader.readAsText(file);
  });

  form.addEventListener("submit", () => {
    if (spinner) {
      spinner.classList.add("show");
      spinner.classList.remove("hide");
    }
  });
}

function initDashboardPage() {
  if (!window.dashboardData) return;
  const data = window.dashboardData;
  buildTargetDistribution(data.target_summary);
  buildFeatureImportance(data.feature_importance);
  buildCorrelationHeatmap(data.correlation);
}

function initExplainPage() {
  if (!window.explainData) return;
  buildExplainFeatureChart(window.explainData.feature_importance);
}

function buildTargetDistribution(summary) {
  const ctx = document.getElementById("targetDistributionChart");
  if (!ctx) return;
  new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: summary.map((item) => item.label),
      datasets: [{
        data: summary.map((item) => item.value),
        backgroundColor: ["#7c3aed", "#38bdf8", "#8b5cf6", "#a5b4fc", "#cbd5e1"],
        hoverOffset: 8,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom", labels: { color: "#475569" } },
      },
    },
  });
}

function buildFeatureImportance(items) {
  const ctx = document.getElementById("featureImportanceChart");
  if (!ctx) return;
  new Chart(ctx, {
    type: "bar",
    data: {
      labels: items.map((item) => item.feature),
      datasets: [{
        label: "Importance",
        data: items.map((item) => item.importance),
        backgroundColor: "#6366f1",
        borderRadius: 12,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (ctx) => `${ctx.dataset.label}: ${ctx.parsed.y.toFixed(3)}` } },
      },
      scales: {
        x: { ticks: { color: "#64748b" }, grid: { display: false } },
        y: { ticks: { color: "#64748b" }, grid: { drawBorder: false } },
      },
    },
  });
}

function buildCorrelationHeatmap(correlation) {
  const element = document.getElementById("heatmapChart");
  if (!element) return;
  const trace = {
    z: correlation.matrix,
    x: correlation.labels,
    y: correlation.labels,
    type: "heatmap",
    colorscale: "Blues",
    reversescale: false,
  };
  const layout = {
    margin: { l: 60, r: 20, t: 30, b: 60 },
    xaxis: { tickangle: -45, tickfont: { color: "#475569" } },
    yaxis: { tickfont: { color: "#475569" } },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
  };
  Plotly.newPlot(element, [trace], layout, { responsive: true, displayModeBar: false });
}

function buildExplainFeatureChart(items) {
  const ctx = document.getElementById("explainFeatureChart");
  if (!ctx) return;
  new Chart(ctx, {
    type: "bar",
    data: {
      labels: items.map((item) => item.feature),
      datasets: [{
        label: "SHAP value",
        data: items.map((item) => item.importance),
        backgroundColor: "#0ea5e9",
        borderRadius: 12,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#475569" }, grid: { drawBorder: false } },
        y: { ticks: { color: "#475569" }, grid: { display: false } },
      },
    },
  });
}
