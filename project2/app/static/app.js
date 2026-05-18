const MAX_TEAM_HEROES = 5;
const LANE_MODE_TARGETS = {
  safe_lane: ["position_1", "position_5"],
  off_lane: ["position_3", "position_4"],
  mid_lane: ["position_2"],
};

const state = {
  meta: null,
  heroesById: new Map(),
  teamPositionsByHeroId: new Map(),
  teamComp: [],
  teamCompSummary: null,
  expandedHeroId: null,
  searchTimer: null,
  laneMode: null,
};

function selectedInts(element) {
  return Array.from(element.selectedOptions).map((option) => Number(option.value));
}

function option(label, value) {
  const node = document.createElement("option");
  node.textContent = label;
  node.value = value;
  return node;
}

function formatPct(value) {
  return `${(Number(value) * 100).toFixed(1)}%`;
}

function formatPP(value) {
  const numeric = Number(value || 0);
  return `${numeric > 0 ? "+" : ""}${numeric.toFixed(1)} pp`;
}

function formatScore(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "n/a";
  return Number(value).toFixed(2);
}

function formatTeamCompScore(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "n/a";
  return `${(Number(value) * 100).toFixed(1)}%`;
}

function formatScoreDelta(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "n/a";
  const numeric = Number(value);
  return `${numeric > 0 ? "+" : ""}${numeric.toFixed(2)}`;
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => {
    const entities = {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    };
    return entities[char];
  });
}

function formatPValue(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "n/a";
  const numeric = Number(value);
  if (numeric < 0.001) return "<0.001";
  return numeric.toFixed(3);
}

function readableToken(value) {
  return String(value || "n/a").replaceAll("_", " ");
}

function titleCaseToken(value) {
  return String(value || "")
    .split("_")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1).toLowerCase())
    .join("-");
}

function laneStyleLabel(style) {
  const labels = state.meta?.lane_style_labels || {};
  return labels[style] || readableToken(style);
}

function rankBandLabel(band) {
  if (band === "all") return "All";
  return titleCaseToken(band);
}

function occupiedTeamPositions() {
  const occupied = new Set();
  state.teamComp.forEach((heroId) => {
    const position = teamPositionByHeroId(heroId);
    const laneStyle = position?.lane_style;
    if (typeof laneStyle === "string" && laneStyle.startsWith("position_")) {
      occupied.add(laneStyle);
    }
  });
  return occupied;
}

function resolvedLaneStyleForMode(mode) {
  const targets = LANE_MODE_TARGETS[mode] || [];
  if (!targets.length) return "flex";
  const occupied = occupiedTeamPositions();
  const openTarget = targets.find((target) => !occupied.has(target));
  return openTarget || "flex";
}

function syncLaneStyleFromMode() {
  const laneStyle = document.getElementById("lane-style");
  const resolvedStyle = resolvedLaneStyleForMode(state.laneMode);
  if (state.laneMode && resolvedStyle === "flex") {
    state.laneMode = null;
  }
  laneStyle.value = state.laneMode ? resolvedStyle : "flex";
  updateLaneButtons();
}

function updateLaneButtons() {
  document.querySelectorAll(".lane-button").forEach((button) => {
    const isSelected = button.dataset.laneMode === state.laneMode;
    button.setAttribute("aria-pressed", String(isSelected));
  });
}

function selectLaneMode(mode) {
  state.laneMode = state.laneMode === mode ? null : mode;
  state.expandedHeroId = null;
  syncLaneStyleFromMode();
  document.getElementById("picker-form").requestSubmit();
}

function compactPositionLabel(style, fallbackLabel) {
  const labels = {
    position_1: "Carry",
    position_2: "Mid",
    position_3: "Offlane",
    position_4: "Soft Support",
    position_5: "Hard Support",
  };
  return labels[style] || fallbackLabel || "Position";
}

function positionCountsLabel(counts) {
  const entries = Object.entries(counts || {}).sort(([left], [right]) => left.localeCompare(right));
  if (!entries.length) return "unknown";
  return entries.map(([style, count]) => `${laneStyleLabel(style)} x${count}`).join(" · ");
}

function styleEvidenceLabel(rec) {
  if (rec.position_stat_eligible) return "stat-sig observed position";
  if (rec.lane_style_observed) return "observed position sample";
  if (rec.lane_style_source && rec.lane_style_source !== "default") return "metadata hint";
  return "neutral";
}

function observedPositionLabel(rec) {
  const matches = Number(rec.observed_position_matches || 0);
  if (!matches) return "not available";
  const shownRate =
    rec.observed_position_smoothed_win_rate === null || rec.observed_position_smoothed_win_rate === undefined
      ? rec.observed_position_win_rate
      : rec.observed_position_smoothed_win_rate;
  const rate = shownRate === null ? "n/a" : formatPct(shownRate);
  return `${matches.toLocaleString()} · ${rate}`;
}

function positionDeltaLabel(rec) {
  if (rec.position_strength_delta_pp === null || rec.position_strength_delta_pp === undefined) return "n/a";
  const value = Number(rec.position_strength_delta_pp);
  return `${value > 0 ? "+" : ""}${value.toFixed(1)} pp`;
}

function positionSignalLabel(rec) {
  if (!rec.position_stat_signal) return "n/a";
  if (rec.position_stat_eligible) return "FDR significant";
  return readableToken(rec.position_stat_signal);
}

function recommendationWinRate(rec) {
  if (rec.recommendation_win_rate !== null && rec.recommendation_win_rate !== undefined) {
    return Number(rec.recommendation_win_rate);
  }
  if (rec.observed_position_win_rate !== null && rec.observed_position_win_rate !== undefined) {
    return Number(rec.observed_position_win_rate);
  }
  if (rec.rank_win_rate !== null && rec.rank_win_rate !== undefined) {
    return Number(rec.rank_win_rate);
  }
  return Number(rec.estimated_win_rate);
}

function recommendationWinRateLabel(rec) {
  if (rec.recommendation_win_rate_source === "observed_position_win_rate") return "Observed position win rate";
  if (rec.recommendation_win_rate_source === "rank_band_win_rate") return "Win Rate";
  return "Win Rate";
}

function recommendationPositionLabel(rec) {
  const selectedStyle = document.getElementById("lane-style").value;
  if (selectedStyle !== "flex") return compactPositionLabel(selectedStyle, rec.lane_style_label || laneStyleLabel(selectedStyle));
  const label = rec.primary_position_label || "";
  if (label && label !== "unknown") {
    return compactPositionLabel(rec.primary_position_style, label);
  }
  return rec.lane_style_label || laneStyleLabel(selectedStyle);
}

function recommendationObservationCount(rec) {
  const selectedStyle = document.getElementById("lane-style").value;
  if (selectedStyle === "flex") return Number(rec.primary_position_observed_matches || 0);
  return Number(rec.observed_position_matches || 0);
}

function recommendationObservationLabel(rec) {
  const count = recommendationObservationCount(rec);
  return count > 0 ? count.toLocaleString() : "n/a";
}

function hasTeamContext() {
  return state.teamComp.length > 0;
}

function headlineRate(rec) {
  if (hasTeamContext()) return Number(rec.estimated_win_rate);
  return recommendationWinRate(rec);
}

function headlineRateLabel(rec) {
  if (hasTeamContext()) return "Team-adjusted estimate";
  return recommendationWinRateLabel(rec);
}

function headlineMetric(rec) {
  if (hasTeamContext()) {
    return ["Team Comp", formatTeamCompScore(rec.team_comp_score ?? rec.team_context_score)];
  }
  return [recommendationWinRateLabel(rec), formatPct(recommendationWinRate(rec))];
}

function sortValue(rec) {
  if (hasTeamContext()) return Number(rec.team_comp_score ?? rec.team_context_score ?? rec.score ?? 0);
  return recommendationWinRate(rec);
}

function heroImageUrl(heroId) {
  return `/static/hero_portraits/${Number(heroId)}.png`;
}

function heroById(heroId) {
  return state.heroesById.get(Number(heroId));
}

function teamPositionByHeroId(heroId) {
  const positions = state.teamCompSummary?.team_comp_primary_positions || [];
  const position = positions.find((item) => Number(item.hero_id) === Number(heroId)) || null;
  if (position) {
    state.teamPositionsByHeroId.set(Number(heroId), position);
    return position;
  }
  return state.teamPositionsByHeroId.get(Number(heroId)) || null;
}

function cacheRecommendationPosition(rec) {
  const selectedStyle = document.getElementById("lane-style").value;
  const scoredStyle = selectedStyle !== "flex" ? selectedStyle : rec.primary_position_style;
  if (!scoredStyle || !String(scoredStyle).startsWith("position_")) return;
  const scoredLabel = selectedStyle !== "flex" ? laneStyleLabel(scoredStyle) : rec.primary_position_label || laneStyleLabel(scoredStyle);
  const scoredMatches =
    selectedStyle !== "flex"
      ? Number(rec.observed_position_matches || 0)
      : Number(rec.primary_position_observed_matches || 0);
  const scoredPickShare =
    selectedStyle !== "flex"
      ? Number(rec.observed_position_pick_share || 0)
      : Number(rec.primary_position_pick_share || 0);
  state.teamPositionsByHeroId.set(Number(rec.hero_id), {
    hero_id: Number(rec.hero_id),
    hero_name: rec.hero_name,
    lane_style: scoredStyle,
    label: scoredLabel,
    observed_matches: scoredMatches,
    observed_pick_share: scoredPickShare,
    source: selectedStyle !== "flex" ? rec.lane_style_source || "scored_position" : rec.primary_position_source || "recommendation",
    rank_band: rec.primary_position_rank_band || document.getElementById("rank-band").value,
  });
}

function teamChipPositionLabel(heroId) {
  const position = teamPositionByHeroId(heroId);
  if (!position) return "Position";
  return compactPositionLabel(position.lane_style, position.label || laneStyleLabel(position.lane_style));
}

function attachPortraitFallback(image) {
  image.addEventListener("error", () => {
    image.classList.add("is-missing");
  });
}

function boundedTopK() {
  const input = document.getElementById("top-k");
  const value = Math.min(10, Math.max(1, Number(input.value || 10)));
  input.value = value;
  return value;
}

function selectedHeroes(selectElement) {
  return selectedInts(selectElement)
    .map((heroId) => heroById(heroId))
    .filter(Boolean);
}

function renderHeroPreview(selectId, targetId) {
  const select = document.getElementById(selectId);
  const target = document.getElementById(targetId);
  const heroes = selectedHeroes(select);
  target.innerHTML = "";
  if (!heroes.length) {
    const empty = document.createElement("span");
    empty.className = "hero-preview-empty";
    empty.textContent = "None selected";
    target.append(empty);
    return;
  }

  heroes.slice(0, 8).forEach((hero) => {
    const chip = document.createElement("span");
    chip.className = "hero-chip";
    const image = document.createElement("img");
    image.src = heroImageUrl(hero.hero_id);
    image.alt = "";
    image.loading = "lazy";
    attachPortraitFallback(image);
    const name = document.createElement("span");
    name.textContent = hero.hero_name;
    chip.append(image, name);
    target.append(chip);
  });
}

function refreshHeroPreviews() {
  renderHeroPreview("excluded-heroes", "excluded-preview");
}

function selectedAllyPositions() {
  const positions = {};
  state.teamComp.forEach((heroId) => {
    const position = teamPositionByHeroId(heroId);
    if (position?.lane_style && String(position.lane_style).startsWith("position_")) {
      positions[String(heroId)] = position.lane_style;
    }
  });
  return positions;
}

function renderTeamCompSummary(summary = state.teamCompSummary) {
  const target = document.getElementById("team-comp-score");
  if (!target) return;
  const count = state.teamComp.length;
  if (!count) {
    target.innerHTML = `
      <span>Team Comp</span>
      <strong>n/a</strong>
      <small>0/${MAX_TEAM_HEROES} slots</small>
    `;
    return;
  }
  if (!summary) {
    target.innerHTML = `
      <span>Team Comp</span>
      <strong>...</strong>
      <small>${count}/${MAX_TEAM_HEROES} slots</small>
    `;
    return;
  }
  const supportedPairs = Number(summary.team_comp_supported_pairs || 0);
  const totalPairs = Number(summary.team_comp_total_pairs || 0);
  const balance = summary.team_comp_balance_label || "unknown";
  target.innerHTML = `
    <span>Team Comp</span>
    <strong>${formatTeamCompScore(summary.team_comp_score)}</strong>
    <small>${count}/${MAX_TEAM_HEROES} slots · ${supportedPairs}/${totalPairs} pairs · ${escapeHtml(balance)}</small>
  `;
}

function renderTeamStats(summary) {
  const target = document.getElementById("recommendations");
  if (!summary) {
    target.innerHTML = "<p>No team comp statistics are available for this bucket.</p>";
    return;
  }
  const primaryPositions = summary.team_comp_primary_positions || [];
  const dynamics = summary.team_dynamics || {};
  const labels = [
    ["Team shape", dynamics.team_shape || summary.team_shape_label || "Balanced"],
    ["Strongest lane", dynamics.strongest_lane || summary.strongest_lane_label || "Even lanes"],
    ["Farm profile", dynamics.farm_profile || summary.farm_profile_label || "Balanced farm"],
    ["Risk", dynamics.risk || summary.team_risk_label || "Unclear"],
  ];
  target.innerHTML = `
    <article class="team-summary-card">
      <div>
        <h3>Team dynamics</h3>
      </div>
      <div class="team-dynamics-grid">
        ${labels
          .map(
            ([label, value]) =>
              `<div class="team-dynamics-card"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`
          )
          .join("")}
      </div>
      <div class="position-list">
        ${primaryPositions
          .map(
            (item) => `
              <div class="position-list__row">
                <strong>${escapeHtml(item.hero_name)}</strong>
                <span>${escapeHtml(item.label)} · ${Number(item.observed_matches || 0).toLocaleString()} observations</span>
              </div>
            `
          )
          .join("")}
      </div>
    </article>
  `;
}

function renderTeamBucket() {
  const target = document.getElementById("team-bucket");
  target.innerHTML = "";

  state.teamComp.forEach((heroId) => {
    const hero = heroById(heroId);
    if (!hero) return;
    const chip = document.createElement("div");
    chip.className = "team-chip";

    const image = document.createElement("img");
    image.src = heroImageUrl(hero.hero_id);
    image.alt = "";
    image.loading = "lazy";
    attachPortraitFallback(image);

    const name = document.createElement("span");
    name.className = "team-chip__name";
    name.textContent = hero.hero_name;

    const position = document.createElement("span");
    position.className = "team-chip__position";
    position.textContent = teamChipPositionLabel(hero.hero_id);
    const detailedPosition = teamPositionByHeroId(hero.hero_id);
    if (detailedPosition?.label) position.title = detailedPosition.label;

    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.addEventListener("click", () => removeHeroFromTeam(hero.hero_id));

    chip.append(image, name, position, remove);
    target.append(chip);
  });

  for (let index = state.teamComp.length; index < MAX_TEAM_HEROES; index += 1) {
    const slot = document.createElement("div");
    slot.className = "team-slot";
    slot.textContent = index === 0 && state.teamComp.length === 0 ? "Drop here" : `Slot ${index + 1}`;
    target.append(slot);
  }
  renderTeamCompSummary();
}

function addHeroToTeam(heroId) {
  const normalized = Number(heroId);
  if (!heroById(normalized)) return;
  if (state.teamComp.includes(normalized)) return;
  if (state.teamComp.length >= MAX_TEAM_HEROES) return;
  window.clearTimeout(state.searchTimer);
  document.getElementById("hero-search").value = "";
  state.teamComp.push(normalized);
  state.teamCompSummary = null;
  state.expandedHeroId = null;
  syncLaneStyleFromMode();
  renderTeamBucket();
  document.getElementById("picker-form").requestSubmit();
}

function removeHeroFromTeam(heroId) {
  state.teamComp = state.teamComp.filter((existing) => existing !== Number(heroId));
  state.teamCompSummary = null;
  syncLaneStyleFromMode();
  renderTeamBucket();
  document.getElementById("picker-form").requestSubmit();
}

function clearTeamComp() {
  if (!state.teamComp.length) return;
  state.teamComp = [];
  state.teamCompSummary = null;
  syncLaneStyleFromMode();
  renderTeamBucket();
  document.getElementById("picker-form").requestSubmit();
}

function recommendationMetrics(rec) {
  const rows = [];
  if (hasTeamContext()) {
    rows.push(
      ["Team Comp score", formatTeamCompScore(rec.team_comp_score ?? rec.team_context_score)],
      ["Pre-balance score", formatTeamCompScore(rec.team_comp_pre_balance_score)],
      ["Score change if added", formatScoreDelta(rec.team_comp_score_delta)],
      ["Lineup synergy lift", formatPP(rec.team_comp_coverage_adjusted_synergy_pp)],
      ["Position balance", readableToken(rec.team_comp_balance_label || "unknown")],
      ["Primary positions", positionCountsLabel(rec.team_comp_position_counts || {})],
      ["Position penalty", `-${formatTeamCompScore(rec.team_comp_position_penalty || 0)}`],
      [
        "Lineup pair observations",
        `${Number(rec.team_comp_pair_observations || 0).toLocaleString()} pair rows`,
      ],
      [
        "Lineup pair coverage",
        `${Number(rec.team_comp_supported_pairs || 0).toLocaleString()}/${Number(
          rec.team_comp_total_pairs || 0
        ).toLocaleString()} (${formatPct(rec.team_comp_pair_coverage || 0)})`,
      ],
      [
        "Pair source",
        `${Number(rec.team_comp_rank_band_pairs || 0).toLocaleString()} rank-band · ${Number(
          rec.team_comp_all_rank_fallback_pairs || 0
        ).toLocaleString()} all-rank fallback`,
      ],
      ["Candidate synergy lift", formatPP(rec.ally_synergy_delta_pp)],
      ["Team-adjusted estimate", formatPct(rec.estimated_win_rate)],
      ["Synergy observations", `${Number(rec.ally_synergy_matches || 0).toLocaleString()} pair rows`],
      ["Synergy coverage", formatPct(rec.ally_synergy_coverage || 0)],
      ["Synergy confidence", rec.ally_synergy_confidence || "none"]
    );
  } else {
    const [label, value] = headlineMetric(rec);
    rows.push([label, value]);
  }
  return [
    ...rows,
    ["Model score", rec.score.toFixed(2)],
    ["Trend", `${rec.trend_pp > 0 ? "+" : ""}${rec.trend_pp.toFixed(1)} pp`],
    ["Observation confidence", rec.confidence],
    ["Rank p-value", formatPValue(rec.p_value_vs_baseline)],
    ["Stat signal", readableToken(rec.statistical_signal)],
    ["Style evidence", styleEvidenceLabel(rec)],
    ["Position observations", observedPositionLabel(rec)],
    ["Position delta", positionDeltaLabel(rec)],
    ["Position q-value", formatPValue(rec.position_q_value)],
    ["Position signal", positionSignalLabel(rec)],
  ];
}

async function loadMeta() {
  const response = await fetch("/api/meta");
  if (!response.ok) throw new Error(`Meta request failed: ${response.status}`);
  state.meta = await response.json();
  state.heroesById = new Map(state.meta.heroes.map((hero) => [Number(hero.hero_id), hero]));

  const rankBand = document.getElementById("rank-band");
  state.meta.rank_bands.forEach((band) => rankBand.append(option(rankBandLabel(band), band)));
  rankBand.value = state.meta.rank_bands.includes("all") ? "all" : state.meta.rank_bands[0];

  const laneStyle = document.getElementById("lane-style");
  laneStyle.value = "flex";
  document.querySelectorAll(".lane-button").forEach((button) => {
    const targets = LANE_MODE_TARGETS[button.dataset.laneMode] || [];
    button.hidden = !targets.some((target) => state.meta.lane_styles.includes(target));
  });
  syncLaneStyleFromMode();

  const excluded = document.getElementById("excluded-heroes");
  state.meta.heroes.forEach((hero) => excluded.append(option(hero.hero_name, hero.hero_id)));

  document.getElementById("top-k").value = 10;
  refreshHeroPreviews();
  renderTeamBucket();
  const status = document.getElementById("status");
  status.classList.remove("status--loading", "status--error");
  status.classList.add("status--live");
  status.setAttribute("aria-label", `${state.meta.model_name} loaded`);
  const window = state.meta.data_window || {};
  const matchCount = Number(window.matches || 0);
  document.getElementById("data-window").textContent =
    matchCount > 0 ? `Total matches: ${matchCount.toLocaleString()}` : "Match count unavailable";
}

function renderRecommendations(recommendations) {
  const target = document.getElementById("recommendations");
  target.innerHTML = "";
  if (!recommendations.length) {
    const searchQuery = document.getElementById("hero-search").value.trim();
    target.innerHTML = searchQuery
      ? "<p>No quick picks matched that hero search.</p>"
      : hasTeamContext()
      ? "<p>No non-overlapping farm-position quick picks matched the current team bucket.</p>"
      : "<p>No supported quick picks matched the current filters.</p>";
    return;
  }
  recommendations.forEach((rec, index) => {
    cacheRecommendationPosition(rec);
    const laneLabel = recommendationPositionLabel(rec);
    const [headlineLabel, headlineValue] = headlineMetric(rec);
    const expanded = Number(state.expandedHeroId) === Number(rec.hero_id);
    const alreadySelected = state.teamComp.includes(Number(rec.hero_id));
    const canAdd = !alreadySelected && state.teamComp.length < MAX_TEAM_HEROES;

    const row = document.createElement("article");
    row.className = `pick-row${expanded ? " is-expanded" : ""}${hasTeamContext() ? " is-team-context" : ""}`;
    row.draggable = true;
    row.dataset.heroId = String(rec.hero_id);
    row.addEventListener("dragstart", (event) => {
      event.dataTransfer.setData("text/plain", String(rec.hero_id));
      event.dataTransfer.effectAllowed = "copy";
    });

    row.innerHTML = `
      <div class="pick-row__top">
        <button class="pick-row__summary" type="button" aria-expanded="${expanded}">
          <span class="pick-rank">${index + 1}</span>
          <img src="${heroImageUrl(rec.hero_id)}" alt="" loading="lazy" />
          <span class="pick-name">
            <strong>${escapeHtml(rec.hero_name)}</strong>
            <span>${escapeHtml(laneLabel)}</span>
          </span>
          <span class="pick-stat">
            <span>${escapeHtml(headlineLabel)}</span>
            <strong>${escapeHtml(headlineValue)}</strong>
          </span>
          <span class="pick-support">
            <span>Observations</span>
            <strong>${escapeHtml(recommendationObservationLabel(rec))}</strong>
          </span>
        </button>
        <button class="add-team-button" type="button" ${canAdd ? "" : "disabled"}>
          ${alreadySelected ? "In team" : "Add"}
        </button>
      </div>
      <div class="pick-details" ${expanded ? "" : "hidden"}>
        <div class="pick-details__header">
          <img src="${heroImageUrl(rec.hero_id)}" alt="" loading="lazy" />
          <div>
            <h3>${escapeHtml(rec.hero_name)}</h3>
            <p>${escapeHtml(laneLabel)}</p>
          </div>
        </div>
        <div class="pick-details__metrics">
          ${recommendationMetrics(rec)
            .map(
              ([label, value]) =>
                `<div class="metric-row"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`
            )
            .join("")}
        </div>
        <div class="why">${rec.why.map((item) => `<span>${escapeHtml(item)}</span>`).join("")}</div>
      </div>
    `;

    row.querySelectorAll("img").forEach(attachPortraitFallback);
    row.querySelector(".pick-row__summary").addEventListener("click", () => {
      state.expandedHeroId = expanded ? null : Number(rec.hero_id);
      renderRecommendations(recommendations);
    });
    row.querySelector(".add-team-button").addEventListener("click", () => addHeroToTeam(rec.hero_id));
    target.append(row);
  });
}

async function recommend(event) {
  event.preventDefault();
  const topK = boundedTopK();
  syncLaneStyleFromMode();
  const payload = {
    rank_band: document.getElementById("rank-band").value,
    lane_style: document.getElementById("lane-style").value,
    hero_search: document.getElementById("hero-search").value.trim(),
    ally_heroes: state.teamComp,
    ally_positions: selectedAllyPositions(),
    excluded_heroes: selectedInts(document.getElementById("excluded-heroes")),
    top_k: topK,
  };
  document.getElementById("result-title").textContent = state.teamComp.length
    ? state.teamComp.length >= MAX_TEAM_HEROES
      ? "Team comp complete"
      : "Team-aware quick picks"
    : "Highest win-rate quick picks";
  const target = document.getElementById("recommendations");
  target.innerHTML = "<p>Scoring picks...</p>";
  const response = await fetch("/api/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const body = await response.text();
    target.innerHTML = `<p class="error">Recommendation failed: ${body}</p>`;
    return;
  }
  const result = await response.json();
  state.teamCompSummary = result.team_comp || null;
  renderTeamCompSummary();
  if (result.request?.team_full) {
    document.getElementById("result-title").textContent = "Team comp statistics";
    renderTeamStats(result.team_comp);
    return;
  }
  const recommendations = [...result.recommendations]
    .sort(
      (left, right) =>
        sortValue(right) - sortValue(left) ||
        Number(right.team_synergy_sort_delta_pp || 0) - Number(left.team_synergy_sort_delta_pp || 0) ||
        recommendationWinRate(right) - recommendationWinRate(left) ||
        Number(right.matches || 0) - Number(left.matches || 0) ||
        Number(right.score || 0) - Number(left.score || 0)
    )
    .slice(0, topK);
  renderRecommendations(recommendations);
}

function submitSearch() {
  window.clearTimeout(state.searchTimer);
  state.searchTimer = window.setTimeout(() => {
    state.expandedHeroId = null;
    document.getElementById("picker-form").requestSubmit();
  }, 180);
}

const bucket = document.getElementById("team-bucket");
bucket.addEventListener("dragover", (event) => {
  event.preventDefault();
  bucket.classList.add("is-dragging");
});
bucket.addEventListener("dragleave", () => bucket.classList.remove("is-dragging"));
bucket.addEventListener("drop", (event) => {
  event.preventDefault();
  bucket.classList.remove("is-dragging");
  addHeroToTeam(event.dataTransfer.getData("text/plain"));
});

document.getElementById("picker-form").addEventListener("submit", recommend);
document.getElementById("rank-band").addEventListener("change", () => document.getElementById("picker-form").requestSubmit());
document.getElementById("top-k").addEventListener("change", () => document.getElementById("picker-form").requestSubmit());
document.getElementById("hero-search").addEventListener("input", submitSearch);
document.querySelectorAll(".lane-button").forEach((button) => {
  button.addEventListener("click", () => selectLaneMode(button.dataset.laneMode));
});
document.getElementById("excluded-heroes").addEventListener("change", () => {
  refreshHeroPreviews();
  document.getElementById("picker-form").requestSubmit();
});
document.getElementById("clear-team").addEventListener("click", clearTeamComp);
loadMeta()
  .then(() => document.getElementById("picker-form").requestSubmit())
  .catch((error) => {
    const status = document.getElementById("status");
    status.classList.remove("status--loading", "status--live");
    status.classList.add("status--error");
    status.setAttribute("aria-label", "Model failed to load");
    document.getElementById("recommendations").innerHTML = `<p class="error">${error.message}</p>`;
  });
