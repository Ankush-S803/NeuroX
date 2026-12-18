// Landing page: fill the results table and the per-class recall bars
// with the real numbers from /api/stats (read from the results/ folder).
const pct = (x) => `${(x * 100).toFixed(1)}%`;

fetch("/api/stats")
  .then((r) => r.json())
  .then((stats) => {
    const rows = document.getElementById("model-rows");
    if (stats.models) {
      const best = Math.max(...stats.models.map((m) => m.accuracy));
      rows.innerHTML = stats.models
        .map((m) => `<tr class="${m.accuracy === best ? "best" : ""}">
            <td>${m.model}</td><td class="num">${pct(m.accuracy)}</td><td class="num">${pct(m.f1_macro)}</td></tr>`)
        .join("");
    } else {
      rows.innerHTML = '<tr><td colspan="3">Results are not available on this server.</td></tr>';
    }
    if (stats.densenet_recall) {
      document.querySelectorAll(".recall").forEach((el) => {
        const r = stats.densenet_recall[el.dataset.class];
        el.innerHTML = `Found ${pct(r)} of test scans
          <div class="meter" role="img" aria-label="${pct(r)}"><span style="width:${r * 100}%"></span></div>`;
      });
    }
  })
  .catch(() => {
    document.getElementById("model-rows").innerHTML =
      '<tr><td colspan="3">Could not load results from the server.</td></tr>';
  });
