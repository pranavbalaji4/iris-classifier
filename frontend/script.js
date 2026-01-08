const form = document.getElementById("input-form");
const status = document.getElementById("status");
const results = document.getElementById("results");
const predicted = document.getElementById("predicted");
const probList = document.getElementById("prob-list");
const contribList = document.getElementById("contrib-list");
const ctx = document.getElementById("contrib-chart").getContext("2d");
let chart = null;

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  status.textContent = "Calling backend...";
  const fd = new FormData(form);
  const body = {
    sepal_length: parseFloat(fd.get("sepal_length")),
    sepal_width: parseFloat(fd.get("sepal_width")),
    petal_length: parseFloat(fd.get("petal_length")),
    petal_width: parseFloat(fd.get("petal_width")),
  };

  try {
    const resp = await fetch("http://localhost:8000/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      throw new Error("Network response was not ok");
    }
    const data = await resp.json();
    status.textContent = "";

    // Display predicted class
    predicted.textContent = data.predicted_class;

    // Display probabilities
    probList.innerHTML = "";
    for (const [cls, p] of Object.entries(data.probabilities)) {
      const li = document.createElement("li");
      li.textContent = `${cls}: ${ (p * 100).toFixed(2) }%`;
      probList.appendChild(li);
    }

    // Display contributions and draw bar chart
    const featureNames = Object.keys(data.feature_contributions);
    const contribValues = featureNames.map(k => data.feature_contributions[k]);

    contribList.innerHTML = "";
    featureNames.forEach((name, i) => {
      const li = document.createElement("li");
      li.textContent = `${name}: ${contribValues[i].toFixed(4)}`;
      contribList.appendChild(li);
    });

    // Chart.js bar chart
    if (chart) chart.destroy();
    chart = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: featureNames,
        datasets: [{
          label: 'Contribution (linear approx)',
          data: contribValues,
          backgroundColor: contribValues.map(v => v >= 0 ? 'rgba(75,192,192,0.6)' : 'rgba(255,99,132,0.6)'),
          borderColor: contribValues.map(v => v >= 0 ? 'rgba(75,192,192,1)' : 'rgba(255,99,132,1)'),
          borderWidth: 1
        }]
      },
      options: {
        scales: { y: { beginAtZero: false } }
      }
    });

    results.hidden = false;
  } catch (err) {
    status.textContent = "Error: " + err.message;
    results.hidden = true;
  }
});