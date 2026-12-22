(function () {
  const PREFERRED_SPOTLIGHTS = [
    "botella_2025_mict_vs_sit_individual",
    "bergman_1999_training_lactate_kinetics",
    "dohlmann_2018_hit_intrinsic_mito",
    "filipas_2022_pyramidal_vs_polarized",
  ];

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function shortSha(sha) {
    return sha ? String(sha).slice(0, 7) : "local";
  }

  function fmtNum(v) {
    if (v === null || v === undefined || v === "") return "—";
    if (typeof v === "number") {
      if (Math.abs(v) >= 1000 || (Math.abs(v) > 0 && Math.abs(v) < 0.001)) {
        return v.toExponential(2);
      }
      return Number(v.toPrecision(4)).toString();
    }
    return String(v);
  }

  function fmtFriendly(v, unit) {
    if (typeof v !== "number") return fmtNum(v);
    if (unit === "fold_change") {
      const pct = (v - 1) * 100;
      const sign = pct >= 0 ? "+" : "";
      return `${sign}${pct.toFixed(1)}%`;
    }
    if (unit === "%" || unit === "percent") return `${fmtNum(v)}%`;
    return unit ? `${fmtNum(v)} ${unit}` : fmtNum(v);
  }

  function hydrate(data) {
    const meta = data.meta || {
      model_name: "wob-human-physiology",
      model_repo: "CosteaPaul/wob_human_physiology",
      lit_repo: "CosteaPaul/wob_literature",
    };
    const sc = data.scorecard || {};
    const catalog = data.catalog || [];
    const concepts = data.concepts || [];
    const c = sc.counts || {};
    const passing = (c.passed || 0) + (c.resolved_discrepancy || 0);
    const totalChecks = catalog.reduce((acc, p) => acc + (p.records ? p.records.length : 0), 0);
    const unverified = catalog.filter((p) => !p.human_verified).length;
    const modelUrl = `https://github.com/${meta.model_repo}`;
    const litUrl = `https://github.com/${meta.lit_repo}`;

    const statsEl = document.getElementById("wob-live-stats");
    if (statsEl) {
      statsEl.innerHTML = `
        <div class="wob-stat-card">
          <div class="wob-stat-label">Studies Passing</div>
          <div class="wob-stat-value wob-pass">${passing} / ${sc.total_papers || 0}</div>
          <div class="wob-stat-sub">One shared set of equations (${c.resolved_discrepancy || 0} newly resolved).</div>
        </div>
        <div class="wob-stat-card">
          <div class="wob-stat-label">Open Targets</div>
          <div class="wob-stat-value wob-open">${c.open_discrepancy || 0}</div>
          <div class="wob-stat-sub">Studies still winning the argument — tracked openly.</div>
        </div>
        <div class="wob-stat-card">
          <div class="wob-stat-label">Quantitative Checks</div>
          <div class="wob-stat-value">${totalChecks}</div>
          <div class="wob-stat-sub">Endpoints across ${concepts.filter((x) => x.rows.length > 0).length} domains.</div>
        </div>
        <div class="wob-stat-card">
          <div class="wob-stat-label">Needs Human Audit</div>
          <div class="wob-stat-value wob-accent">${unverified}</div>
          <div class="wob-stat-sub">Auto-extracted papers (⏳) — help double-check!</div>
        </div>
      `;
    }

    const conceptBySlug = Object.fromEntries(concepts.map((x) => [x.slug, x]));
    document.querySelectorAll("[data-wob-concept]").forEach((el) => {
      const slug = el.getAttribute("data-wob-concept");
      const sec = conceptBySlug[slug];
      if (!sec) return;
      const total = sec.rows.length;
      const passCount = sec.rows.filter((r) => r.passed).length;
      const cls = total === 0 ? "wob-badge-muted" : passCount === total ? "wob-badge-pass" : "wob-badge-open";
      el.innerHTML = `<span class="wob-badge ${cls}">${passCount} / ${total} passing</span>`;
    });

    const spotEl = document.getElementById("wob-live-spotlights");
    if (spotEl) {
      const byId = Object.fromEntries(catalog.map((p) => [p.paper_id, p]));
      const chosen = [];
      for (const id of PREFERRED_SPOTLIGHTS) {
        if (byId[id] && (byId[id].records || []).length > 0) chosen.push(byId[id]);
        if (chosen.length >= 3) break;
      }
      if (chosen.length < 3) {
        for (const p of catalog) {
          if (chosen.length >= 3) break;
          if (!chosen.includes(p) && (p.records || []).length > 0) chosen.push(p);
        }
      }
      const litRef = meta.lit_commit || "main";
      spotEl.innerHTML = chosen
        .map((p) => {
          const rec = (p.records || []).find((r) => typeof r.model_value === "number") || p.records[0];
          const isPass = p.status === "passed" || p.status === "resolved_discrepancy";
          const badge = isPass
            ? `<span class="wob-badge wob-badge-pass">✅ Passing</span>`
            : `<span class="wob-badge wob-badge-open">🎯 Open Target</span>`;
          const paperUrl = `${litUrl}/blob/${litRef}/papers/${p.paper_id}/paper.md`;
          return `<div class="wob-spot-card">
            <div class="wob-spot-top">
              <span class="wob-spot-meta">${esc(p.authors || p.paper_id)} (${esc(p.year || "")})</span>
              ${badge}
            </div>
            <div class="wob-spot-title">${esc(p.title || p.paper_id)}</div>
            <div class="wob-spot-row">
              <div>
                <div class="wob-spot-k">Sample check</div>
                <code>${esc(rec.param_key || rec.model_param)}</code>
              </div>
              <div class="wob-spot-nums">
                <div><div class="wob-spot-k">Model</div><strong>${esc(fmtFriendly(rec.model_value, rec.unit))}</strong></div>
                <div><div class="wob-spot-k">Study</div><span>${esc(fmtFriendly(rec.reported_value, rec.unit))}</span></div>
              </div>
            </div>
            <div class="wob-spot-foot">
              <a href="${paperUrl}">Read paper notes</a>
              <a href="./evidence.html?q=${encodeURIComponent(p.paper_id)}">View all checks →</a>
            </div>
          </div>`;
        })
        .join("");
    }

    const provEl = document.getElementById("wob-live-provenance");
    if (provEl) {
      const mSha = meta.model_commit
        ? `<a href="${modelUrl}/commit/${meta.model_commit}"><code>${shortSha(meta.model_commit)}</code></a>`
        : `<code>local</code>`;
      const lSha = meta.lit_commit
        ? `<a href="${litUrl}/commit/${meta.lit_commit}"><code>${shortSha(meta.lit_commit)}</code></a>`
        : `<code>local</code>`;
      provEl.innerHTML = `Model <code>v${esc(sc.wob_human_physiology_version)}</code> @ ${mSha} · Literature @ ${lSha} · Built <code>${esc((sc.generated_at || "").slice(0, 19).replace("T", " "))} UTC</code> · JSON: <a href="./data/scorecard.json">scorecard</a> · <a href="./data/catalog.json">catalog</a> · <a href="./data/distributional.json">distributional</a>`;
    }
  }

  function run() {
    if (!document.getElementById("wob-live-stats") && !document.getElementById("wob-live-spotlights")) return;
    fetch("./data/site_data.json")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then(hydrate)
      .catch(() => {});
  }

  if (typeof document$ !== "undefined") {
    document$.subscribe(run);
  } else {
    document.addEventListener("DOMContentLoaded", run);
  }
})();
