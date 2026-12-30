"use strict";

// Illustrative probit parameters, ordered from easiest to hardest.
// For each response, use the mode of the posterior in Eq. 2.
const discrimination = [0.55, 0.75, 1, 1.25, 2.1];
const difficulty = [-1.5, -0.75, 0, 0.75, 1.5];
const defaults = ["11100", "00111"];

function normalCDF(x) {
  // Integrate the normal density by its power series around zero.
  if (x < -8) return 0;
  if (x > 8) return 1;
  let term = x, total = term;
  for (let k = 3; k < 301; k += 2) {
    term *= x * x / k;
    const next = total + term;
    if (next === total) break;
    total = next;
  }
  return Math.max(0, Math.min(1, 0.5 + total * Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI)));
}

function inference(pattern) {
  const signs = Array.from(pattern, v => v === "1" ? 1 : -1);
  function posterior(z) {
    return signs.reduce((p, s, i) =>
      p * normalCDF(s * discrimination[i] * (z - difficulty[i])), Math.exp(-z * z / 2));
  }
  // The posterior is strictly log-concave for this model.
  let left = -3, right = 3;
  for (let n = 0; n < 48; n++) {
    const step = (right - left) / 3;
    if (posterior(left + step) < posterior(right - step)) left += step;
    else right -= step;
  }
  const mode = (left + right) / 2;
  const peak = posterior(mode);
  const line = Array.from({length: 241}, (_, i) => {
    const z = i / 40 - 3;
    return (i ? "L" : "M") + (190 + 60 * z).toFixed(1) + " " +
      (138 - 116 * posterior(z) / peak).toFixed(2);
  }).join("");
  return {mode, line, points: pattern.split("1").length - 1};
}

function formatMode(value) {
  return Math.abs(value) < 0.005 ? "0.00" : value.toFixed(2);
}

function setupFigure() {
  const rows = [...document.querySelectorAll(".row")];
  const traces = [...document.querySelectorAll(".trace")];
  const state = defaults.slice();
  const cache = new Map();
  const cells = rows.map((row, i) => {
    const buttons = Array.from(state[i], (_, j) => {
      const button = document.createElement("button");
      button.type = "button";
      button.addEventListener("click", () => {
        const current = state[i];
        state[i] = current.slice(0, j) + (current[j] === "1" ? "0" : "1") + current.slice(j + 1);
        draw();
      });
      row.append(button);
      return button;
    });
    const total = document.createElement("span");
    const reward = document.createElement("span");
    reward.className = "reward";
    row.append(total, reward);
    return {buttons, total, reward};
  });

  function draw() {
    const result = state.map((pattern, i) => {
      if (!cache.has(pattern)) cache.set(pattern, inference(pattern));
      const estimate = cache.get(pattern);
      const row = cells[i];
      row.buttons.forEach((btn, j) => {
        const pass = pattern[j] === "1";
        btn.setAttribute("aria-pressed", String(pass));
        btn.setAttribute("aria-label", "Criterion " + (j + 1) + " passed");
        btn.title = (pass ? "Pass" : "Fail") + " · Difficulty " + difficulty[j] +
          " · Discrimination " + discrimination[j];
      });
      row.total.textContent = estimate.points + "/5";
      row.reward.textContent = formatMode(estimate.mode);
      const trace = traces[i];
      const x = 190 + 60 * estimate.mode;
      trace.querySelector("path").setAttribute("d", estimate.line + "L370 138H10Z");
      trace.querySelector(".curve").setAttribute("d", estimate.line);
      const marker = trace.querySelector("line");
      marker.setAttribute("x1", x);
      marker.setAttribute("x2", x);
      marker.setAttribute("y1", 22);
      marker.setAttribute("y2", 138);
      const dot = trace.querySelector("circle");
      dot.setAttribute("cx", x);
      dot.setAttribute("cy", 22);
      return estimate;
    });
    const [a, b] = result;
    const winner = a.mode > b.mode ? "A" : "B";
    let message = "RRT gives response " + winner + " the higher reward.";
    if (state[0] === state[1]) message = "Identical verdicts give identical rewards.";
    else if (a.points === b.points) message = "The point totals tie, but RRT ranks " + winner + " higher.";
    else if ((a.mode - b.mode) * (a.points - b.points) < 0) message = winner + " earns fewer points but a higher RRT reward.";
    document.getElementById("outcome").textContent = message;
    document.getElementById("chartdesc").textContent = result.map((r, i) =>
      "Response " + rows[i].dataset.row + " passes " + r.points +
      " criteria and has a reward of " + formatMode(r.mode) + ".").join(" ");
  }
  document.getElementById("restore").addEventListener("click", () => {
    state.splice(0, 2, ...defaults);
    draw();
  });
  draw();
  document.querySelector(".demo").hidden = false;
}

function setupCitation() {
  const button = document.getElementById("copy-bib");
  const code = document.getElementById("bibtex");
  const label = button.querySelector("span");
  let timeout;
  button.hidden = false;
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(code.textContent);
      label.textContent = "Copied";
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(code);
      label.textContent = "Text selected";
    }
    clearTimeout(timeout);
    timeout = setTimeout(() => { label.textContent = "Copy BibTeX"; }, 2300);
  });
}

setupCitation();
setupFigure();
