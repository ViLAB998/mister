import { h, render } from "preact";
import { useEffect, useState } from "preact/hooks";
import htm from "htm";
import { LANGUAGES, browserLanguage, number, percent, season, setLanguage, t } from "./i18n.js";

const html = htm.bind(h);

const ROLES = ["P", "D", "C", "A"];
const FORMATIONS = ["3-4-3", "3-5-2", "4-3-3", "4-4-2", "4-5-1", "5-3-2", "5-4-1"];
const DEFAULT_LEAGUE = {
  teams: 10,
  credits: 500,
  goalkeepers: 3,
  defenders: 8,
  midfielders: 8,
  forwards: 6,
  budget_goalkeepers: 8,
  budget_defenders: 17,
  budget_midfielders: 30,
  budget_forwards: 45,
  bench_weight: 0.15,
};
const LEAGUE_FIELDS = [
  ["teams", "league.teams"],
  ["credits", "league.credits"],
  ["goalkeepers", "P"],
  ["defenders", "D"],
  ["midfielders", "C"],
  ["forwards", "A"],
  ["budget_goalkeepers", "% P"],
  ["budget_defenders", "% D"],
  ["budget_midfielders", "% C"],
  ["budget_forwards", "% A"],
  ["bench_weight", "league.bench"],
];
const PAGES = ["round", "season", "lineup", "auction", "check"];
const SHOWN = 40;

class ApiError extends Error {
  constructor(body) {
    super(describe(body));
    this.players = body.players || [];
  }
}

function describe(body) {
  if (Array.isArray(body.detail)) {
    return body.detail.map((item) => `${item.loc.slice(1).join(".")}: ${item.msg}`).join("; ");
  }
  return body.detail || t("common.failed");
}

async function api(path, payload) {
  const options = payload
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }
    : undefined;
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new ApiError(body);
  }
  return body;
}

function query(params) {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== "" && value !== null && value !== undefined) {
      search.set(key, value);
    }
  }
  return search.toString();
}

function decimal(text) {
  const value = Number(String(text).replace(",", "."));
  return Number.isFinite(value) ? value : 0;
}

function useStored(key, initial) {
  const [value, setValue] = useState(() => {
    try {
      const saved = localStorage.getItem(key);
      return saved ? JSON.parse(saved) : initial;
    } catch {
      return initial;
    }
  });
  const store = (next) => {
    setValue(next);
    try {
      localStorage.setItem(key, JSON.stringify(next));
    } catch {
      return;
    }
  };
  return [value, store];
}

function useHash() {
  const read = () => window.location.hash.slice(1) || "round";
  const [hash, setHash] = useState(read);
  useEffect(() => {
    const listener = () => setHash(read());
    window.addEventListener("hashchange", listener);
    return () => window.removeEventListener("hashchange", listener);
  }, []);
  return hash;
}

function useRequest(load, dependencies) {
  const [state, setState] = useState({ data: null, error: null, loading: true });
  useEffect(() => {
    let active = true;
    setState((previous) => ({ ...previous, loading: true }));
    load()
      .then((data) => active && setState({ data, error: null, loading: false }))
      .catch((error) => active && setState({ data: null, error, loading: false }));
    return () => {
      active = false;
    };
  }, dependencies);
  return state;
}

const points = (value) => number(value, 1);

function Role({ role }) {
  return html`<span class="role">${role || "?"}</span>`;
}

function Failure({ error, names = {} }) {
  if (!error) {
    return null;
  }
  const players = error.players || [];
  return html`<div class="error">
    ${error.message}
    ${players.length > 0 && html`: ${players.map((key) => names[key] || key).join(", ")}`}
  </div>`;
}

function Loading({ loading }) {
  return loading ? html`<p class="muted">${t("common.loading")}</p>` : null;
}

function Table({ children }) {
  return html`<div class="scroll"><table>${children}</table></div>`;
}

function Filters({ filters, setFilters, children }) {
  const set = (key) => (event) => setFilters({ ...filters, [key]: event.target.value });
  return html`<div class="controls">
    <label>${t("common.team")}<input value=${filters.team} onInput=${set("team")} placeholder=${t("common.teamHint")} /></label>
    <label>${t("common.player")}<input value=${filters.player} onInput=${set("player")} placeholder=${t("common.playerHint")} /></label>
    <label
      >${t("common.role")}
      <select value=${filters.role} onChange=${set("role")}>
        <option value="">${t("common.all")}</option>
        ${ROLES.map((role) => html`<option value=${role}>${role}</option>`)}
      </select>
    </label>
    ${children}
  </div>`;
}

function RosterButton({ player, roster, toggle }) {
  const inside = roster.some((entry) => entry.player_key === player.player_key);
  return html`<button class="link" onClick=${() => toggle(player)}>
    ${inside ? t("common.remove") : t("common.add")}
  </button>`;
}

function NextRound({ roster, toggle }) {
  const [filters, setFilters] = useState({ team: "", player: "", role: "" });
  const { data, error, loading } = useRequest(
    () => api(`/predictions?${query({ ...filters, limit: 60 })}`),
    [filters.team, filters.player, filters.role],
  );
  return html`<section>
    <h2>${t("round.title")}</h2>
    <${Filters} filters=${filters} setFilters=${setFilters} />
    <${Failure} error=${error} />
    <${Loading} loading=${loading && !data} />
    ${data &&
    html`<${Table}>
      <thead>
        <tr>
          <th>${t("common.player")}</th>
          <th class="wide">${t("common.team")}</th>
          <th class="wide">${t("common.opponent")}</th>
          <th>${t("common.role")}</th>
          <th class="number">${t("common.plays")}</th>
          <th class="number wide">${t("common.goals")}</th>
          <th class="number wide">${t("common.assists")}</th>
          <th class="number">${t("common.points")}</th>
          <th></th>
        </tr>
      </thead>
      <tbody>
        ${data.players.map(
          (player) => html`<tr>
            <td>${player.name}<div class="narrow muted">${player.team} · ${player.home ? "" : "@ "}${player.opponent}</div></td>
            <td class="wide">${player.team}</td>
            <td class="wide">${player.home ? "" : "@ "}${player.opponent}</td>
            <td><${Role} role=${player.role} /></td>
            <td class="number">${percent(player.p_played)}</td>
            <td class="number wide">${number(player.exp_goals, 2)}</td>
            <td class="number wide">${number(player.exp_assists, 2)}</td>
            <td class="number"><strong>${points(player.exp_points)}</strong></td>
            <td><${RosterButton} player=${player} roster=${roster} toggle=${toggle} /></td>
          </tr>`,
        )}
      </tbody>
    <//>`}
  </section>`;
}

function Season({ roster, toggle }) {
  const [filters, setFilters] = useState({ team: "", player: "", role: "" });
  const { data, error, loading } = useRequest(
    () => api(`/projections?${query({ ...filters, limit: 60 })}`),
    [filters.team, filters.player, filters.role],
  );
  return html`<section>
    <h2>${t("season.title")}${data ? ` · ${t("season.from", { round: data.from_round })}` : ""}</h2>
    <${Filters} filters=${filters} setFilters=${setFilters} />
    <${Failure} error=${error} />
    <${Loading} loading=${loading && !data} />
    ${data &&
    html`<${Table}>
      <thead>
        <tr>
          <th>${t("common.player")}</th>
          <th class="wide">${t("common.team")}</th>
          <th>${t("common.role")}</th>
          <th class="number wide">${t("season.matches")}</th>
          <th class="number">${t("season.appearances")}</th>
          <th class="number wide">${t("common.goals")}</th>
          <th class="number wide">${t("common.assists")}</th>
          <th class="number">${t("common.points")}</th>
          <th></th>
        </tr>
      </thead>
      <tbody>
        ${data.players.map(
          (player) => html`<tr>
            <td>${player.name}<div class="narrow muted">${player.team}</div></td>
            <td class="wide">${player.team}</td>
            <td><${Role} role=${player.role} /></td>
            <td class="number wide">${player.matches}</td>
            <td class="number">${number(player.exp_appearances, 1)}</td>
            <td class="number wide">${number(player.exp_goals, 1)}</td>
            <td class="number wide">${number(player.exp_assists, 1)}</td>
            <td class="number"><strong>${points(player.exp_points)}</strong></td>
            <td><${RosterButton} player=${player} roster=${roster} toggle=${toggle} /></td>
          </tr>`,
        )}
      </tbody>
    <//>`}
  </section>`;
}

function PlayerSearch({ onPick, exclude }) {
  const [text, setText] = useState("");
  const [found, setFound] = useState([]);
  useEffect(() => {
    if (text.trim().length < 3) {
      setFound([]);
      return;
    }
    api(`/predictions?${query({ player: text.trim(), limit: 8 })}`)
      .then((body) => setFound(body.players))
      .catch(() => setFound([]));
  }, [text]);
  return html`<div class="search">
    <label>${t("search.label")}<input value=${text} onInput=${(event) => setText(event.target.value)} placeholder=${t("search.hint")} /></label>
    <div class="chips">
      ${found
        .filter((player) => !exclude.includes(player.player_key))
        .map(
          (player) => html`<button class="chip" onClick=${() => onPick(player)}>
            <${Role} role=${player.role} /> ${player.name} · ${player.team}
          </button>`,
        )}
    </div>
  </div>`;
}

function Lineup({ roster, setRoster, toggle }) {
  const [formations, setFormations] = useStored("mister.formations", FORMATIONS);
  const [maxPerTeam, setMaxPerTeam] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const names = Object.fromEntries(roster.map((entry) => [entry.player_key, entry.name]));

  const update = (key, change) =>
    setRoster(roster.map((entry) => (entry.player_key === key ? { ...entry, ...change } : entry)));
  const flip = (formation) =>
    setFormations(
      formations.includes(formation)
        ? formations.filter((item) => item !== formation)
        : [...formations, formation],
    );

  const build = async () => {
    setError(null);
    try {
      const roles = Object.fromEntries(
        roster.filter((entry) => entry.chosenRole).map((entry) => [entry.player_key, entry.chosenRole]),
      );
      setResult(
        await api("/lineup", {
          players: roster.map((entry) => entry.player_key),
          roles,
          formations,
          locked: roster.filter((entry) => entry.locked).map((entry) => entry.player_key),
          excluded: roster.filter((entry) => entry.excluded).map((entry) => entry.player_key),
          max_per_team: maxPerTeam === "" ? null : Number(maxPerTeam),
        }),
      );
    } catch (failure) {
      setResult(null);
      setError(failure);
    }
  };

  const check = (entry, field) =>
    html`<input type="checkbox" checked=${entry[field]} onChange=${(event) => update(entry.player_key, { [field]: event.target.checked })} />`;

  return html`<section>
      <h2>${t("lineup.roster", { count: roster.length })}</h2>
      <${PlayerSearch} onPick=${toggle} exclude=${roster.map((entry) => entry.player_key)} />
      <p class="muted">${t("lineup.note")}</p>
      ${roster.length > 0 &&
      html`<${Table}>
        <thead>
          <tr>
            <th>${t("common.player")}</th>
            <th>${t("common.role")}</th>
            <th class="center">${t("lineup.lock")}</th>
            <th class="center">${t("lineup.exclude")}</th>
            <th class="center">${t("lineup.kept")}</th>
            <th></th>
          </tr>
        </thead>
        <tbody>
          ${roster.map(
            (entry) => html`<tr>
              <td>${entry.name}<div class="muted">${entry.team}</div></td>
              <td>
                <select
                  value=${entry.chosenRole || ""}
                  onChange=${(event) => update(entry.player_key, { chosenRole: event.target.value })}
                >
                  <option value="">${entry.role ? t("lineup.ours", { role: entry.role }) : t("lineup.choose")}</option>
                  ${ROLES.map((role) => html`<option value=${role}>${role}</option>`)}
                </select>
              </td>
              <td class="center">${check(entry, "locked")}</td>
              <td class="center">${check(entry, "excluded")}</td>
              <td class="center">${check(entry, "owned")}</td>
              <td><button class="link" onClick=${() => toggle(entry)}>${t("common.remove")}</button></td>
            </tr>`,
          )}
        </tbody>
      <//>`}
    </section>
    <section>
      <h2>${t("lineup.best")}</h2>
      <div class="chips">
        ${FORMATIONS.map(
          (formation) => html`<label class="chip">
            <input type="checkbox" checked=${formations.includes(formation)} onChange=${() => flip(formation)} />
            ${formation}
          </label>`,
        )}
      </div>
      <div class="controls">
        <label>${t("lineup.maxTeam")}<input class="short" type="number" inputmode="numeric" min="1" value=${maxPerTeam} onInput=${(event) => setMaxPerTeam(event.target.value)} /></label>
        <button class="primary" onClick=${build} disabled=${roster.length < 11}>${t("lineup.build")}</button>
      </div>
      ${roster.length < 11 && html`<p class="muted">${t("lineup.needs")}</p>`}
      <${Failure} error=${error} names=${names} />
      ${result &&
      html`<div class="summary">
          <div><strong>${result.formation}</strong><span>${t("lineup.formation")}</span></div>
          <div><strong>${points(result.exp_points)}</strong><span>${t("lineup.expected")}</span></div>
          <div><strong>${t("lineup.roundLabel", { round: result.round })}</strong><span>Serie A ${season(result.season)}</span></div>
        </div>
        <${LineupTable} title=${t("lineup.starters")} players=${result.starters} starter=${true} />
        <${LineupTable} title=${t("lineup.bench")} players=${result.bench} starter=${false} />`}
    </section>`;
}

function LineupTable({ title, players, starter }) {
  return html`<${Table}>
    <thead>
      <tr>
        <th>${title}</th>
        <th>${t("common.role")}</th>
        <th class="wide">${t("common.opponent")}</th>
        <th class="number">${t("common.plays")}</th>
        <th class="number">${t("common.points")}</th>
      </tr>
    </thead>
    <tbody>
      ${players.map(
        (player) => html`<tr class=${starter ? "starter" : ""}>
          <td>${player.name}<div class="muted">${player.team}</div></td>
          <td><${Role} role=${player.role} /></td>
          <td class="wide">${player.home ? "" : "@ "}${player.opponent}</td>
          <td class="number">${percent(player.p_played)}</td>
          <td class="number">${points(player.exp_points)}</td>
        </tr>`,
      )}
    </tbody>
  <//>`;
}

function LeagueForm({ league, setLeague }) {
  const [texts, setTexts] = useState({});
  const set = (key) => (event) => {
    setTexts({ ...texts, [key]: event.target.value });
    setLeague({ ...league, [key]: decimal(event.target.value) });
  };
  const shown = (key) => texts[key] ?? (key === "bench_weight" ? number(league[key], 2) : String(league[key]));
  const total =
    league.budget_goalkeepers + league.budget_defenders + league.budget_midfielders + league.budget_forwards;
  const reset = () => {
    setTexts({});
    setLeague(DEFAULT_LEAGUE);
  };
  return html`<section>
    <h2>${t("league.title")}</h2>
    <div class="grid">
      ${LEAGUE_FIELDS.map(
        ([key, label]) => html`<label>
          ${label.includes(".") ? t(label) : label}
          <input type="text" inputmode=${key === "bench_weight" ? "decimal" : "numeric"} value=${shown(key)} onInput=${set(key)} />
        </label>`,
      )}
    </div>
    <p class="muted">
      ${t("league.note", { total })}
      <button class="link" onClick=${reset}>${t("league.reset")}</button>
    </p>
  </section>`;
}

function PriceTable({ players, onSimilar }) {
  return html`<${Table}>
    <thead>
      <tr>
        <th>${t("common.player")}</th>
        <th>${t("common.role")}</th>
        <th class="number wide">${t("prices.points")}</th>
        <th class="number wide">${t("prices.low")}</th>
        <th class="number">${t("prices.fair")}</th>
        <th class="number">${t("prices.high")}</th>
        ${onSimilar && html`<th></th>`}
      </tr>
    </thead>
    <tbody>
      ${players.map(
        (player) => html`<tr>
          <td>${player.name}<div class="muted">${player.team}</div></td>
          <td><${Role} role=${player.role} /></td>
          <td class="number wide">${points(player.exp_points)}</td>
          <td class="number wide">${player.low}</td>
          <td class="number"><strong>${player.price}</strong></td>
          <td class="number">${player.high}</td>
          ${onSimilar && html`<td><button class="link" onClick=${() => onSimilar(player)}>${t("prices.similar")}</button></td>`}
        </tr>`,
      )}
    </tbody>
  <//>`;
}

function Prices({ league }) {
  const [filters, setFilters] = useState({ team: "", player: "", role: "" });
  const [target, setTarget] = useState(null);
  const leagueQuery = query(league);
  const prices = useRequest(
    () => api(`/auction/prices?${query({ ...filters, limit: 60 })}&${leagueQuery}`),
    [filters.team, filters.player, filters.role, leagueQuery],
  );
  const similar = useRequest(
    () => (target ? api(`/auction/similar/${target.player_key}?${leagueQuery}`) : Promise.resolve(null)),
    [target && target.player_key, leagueQuery],
  );
  return html`${target &&
    html`<section>
      <h2>${t("prices.similarTo", { name: target.name })}</h2>
      <${Failure} error=${similar.error} />
      ${similar.data &&
      html`<${PriceTable} players=${similar.data.map((found) => found.player)} />
        <p class="muted">${t("prices.similarity")}: ${similar.data.map((found) => `${found.player.name} ${number(found.similarity, 2)}`).join(" · ")}</p>`}
    </section>`}
    <section>
      <h2>${t("prices.title")}</h2>
      <${Filters} filters=${filters} setFilters=${setFilters} />
      <${Failure} error=${prices.error} />
      ${prices.data && html`<${PriceTable} players=${prices.data.players} onSimilar=${setTarget} />`}
    </section>`;
}

function Advice({ league, roster }) {
  const [creditsLeft, setCreditsLeft] = useState("");
  const [taken, setTaken] = useStored("mister.taken", []);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const owned = roster.filter((entry) => entry.owned);
  const names = Object.fromEntries([...roster, ...taken].map((entry) => [entry.player_key, entry.name]));

  const advise = async () => {
    setError(null);
    try {
      setResult(
        await api("/auction/advice", {
          league,
          credits_left: creditsLeft === "" ? null : Number(creditsLeft),
          owned: owned.map((entry) => entry.player_key),
          taken: taken.map((entry) => entry.player_key),
          alternatives: 3,
        }),
      );
    } catch (failure) {
      setResult(null);
      setError(failure);
    }
  };
  const pickTaken = (player) =>
    setTaken([...taken, { player_key: player.player_key, name: player.name, team: player.team }]);

  return html`<section>
    <h2>${t("advice.title")}</h2>
    <p class="muted">${t("advice.note", { count: owned.length })}</p>
    <div class="controls">
      <label>${t("advice.creditsLeft")}<input class="short" type="number" inputmode="numeric" min="0" value=${creditsLeft} onInput=${(event) => setCreditsLeft(event.target.value)} /></label>
      <button class="primary" onClick=${advise}>${t("advice.suggest")}</button>
    </div>
    <${PlayerSearch} onPick=${pickTaken} exclude=${taken.map((entry) => entry.player_key)} />
    <div class="chips">
      ${taken.map(
        (entry) => html`<span class="chip">
          ${entry.name} · ${t("advice.taken")}
          <button class="link" onClick=${() => setTaken(taken.filter((item) => item.player_key !== entry.player_key))}>×</button>
        </span>`,
      )}
    </div>
    <${Failure} error=${error} names=${names} />
    ${result &&
    html`<div class="summary">
        <div><strong>${result.formation}</strong><span>${t("lineup.formation")}</span></div>
        <div><strong>${points(result.exp_points)}</strong><span>${t("advice.eleven")}</span></div>
        <div><strong>${points(result.bench_points)}</strong><span>${t("advice.benchPoints")}</span></div>
        <div><strong>${result.spent} / ${result.credits_left}</strong><span>${t("advice.spent")}</span></div>
        <div><strong>${result.remaining}</strong><span>${t("advice.left")}</span></div>
      </div>
      <${Table}>
        <thead>
          <tr>
            <th>${t("advice.buy")}</th>
            <th>${t("common.role")}</th>
            <th class="number">${t("prices.fair")}</th>
            <th class="number">${t("prices.high")}</th>
            <th class="wide">${t("advice.outbid")}</th>
          </tr>
        </thead>
        <tbody>
          ${result.buy.map(
            (purchase) => html`<tr class=${purchase.starter ? "starter" : ""}>
              <td>${purchase.player.name}<div class="muted">${purchase.player.team}</div></td>
              <td><${Role} role=${purchase.player.role} /></td>
              <td class="number"><strong>${purchase.player.price}</strong></td>
              <td class="number">${purchase.player.high}</td>
              <td class="muted wide">${purchase.alternatives.map((other) => `${other.name} (${other.price})`).join(", ")}</td>
            </tr>`,
          )}
        </tbody>
      <//>
      <p class="muted">${t("advice.starters")}</p>`}
  </section>`;
}

function Auction({ roster }) {
  const [league, setLeague] = useStored("mister.league", DEFAULT_LEAGUE);
  return html`<${LeagueForm} league=${league} setLeague=${setLeague} />
    <${Advice} league=${league} roster=${roster} />
    <${Prices} league=${league} />`;
}

function Models() {
  const { data, error } = useRequest(() => api("/models"), []);
  return html`<section>
    <h2>${t("models.title")}</h2>
    <${Failure} error=${error} />
    ${data &&
    html`<${Table}>
      <thead>
        <tr>
          <th>${t("models.target")}</th>
          <th>${t("models.model")}</th>
          <th class="wide">${t("models.version")}</th>
          <th class="number">${t("models.skill")}</th>
          <th class="number wide">${t("models.rows")}</th>
          <th class="wide">${t("models.seasons")}</th>
        </tr>
      </thead>
      <tbody>
        ${data.map(
          (model) => html`<tr>
            <td>${model.target}</td>
            <td>${model.model}</td>
            <td class="wide">${model.version}</td>
            <td class="number">${number(model.skill, 3)}</td>
            <td class="number wide">${number(model.rows, 0)}</td>
            <td class="wide">${model.seasons}</td>
          </tr>`,
        )}
      </tbody>
    <//>`}
    <p class="muted">${t("models.note")}</p>
  </section>`;
}

function Source({ source }) {
  return html`<span class=${`badge ${source === "live" ? "live" : ""}`}>
    ${source === "live" ? t("check.live") : t("check.walkForward")}
  </span>`;
}

function RoundSummary({ check }) {
  const metrics = check.metrics;
  return html`<div class="cards">
    <div class="card"><strong>${percent(metrics.played_accuracy)}</strong><span>${t("check.playedRight")}</span>
      <small>${t("check.goals", { expected: number(metrics.exp_goals, 1), scored: metrics.goals })}</small></div>
    <div class="card accent"><strong>${points(metrics.model.top_points)}</strong><span>${t("check.top")}</span></div>
    <div class="card"><strong>${points(metrics.baseline.top_points)}</strong><span>${t("check.form")}</span></div>
    <div class="card"><strong>${points(metrics.best_points)}</strong><span>${t("check.best")}</span></div>
    <div class="card"><strong>${points(metrics.average_points)}</strong><span>${t("check.average")}</span></div>
    <div class="card"><strong>${number(metrics.model.rank_correlation, 2)}</strong>
      <span>${t("check.correlation", { form: number(metrics.baseline.rank_correlation, 2) })}</span></div>
  </div>`;
}

function SeasonChecks({ rounds, selected, onSelect }) {
  return html`<${Table}>
    <thead>
      <tr>
        <th>${t("check.round", { round: "" }).trim()}</th>
        <th class="number">${t("check.rightPlays")}</th>
        <th class="number wide">${t("check.goalsCol")}</th>
        <th class="number">${t("check.mister")}</th>
        <th class="number">${t("check.formCol")}</th>
        <th class="number wide">${t("check.bestCol")}</th>
        <th class="number wide">${t("check.corrCol")}</th>
      </tr>
    </thead>
    <tbody>
      ${[...rounds].reverse().map(
        (check) => html`<tr class=${`clickable ${check.round === selected ? "selected" : ""}`} onClick=${() => onSelect(check.round)}>
          <td>${check.round}${check.source === "live" ? html` <span class="dot" title=${t("check.live")}></span>` : ""}</td>
          <td class="number">${percent(check.metrics.played_accuracy)}</td>
          <td class="number wide">${number(check.metrics.exp_goals, 1)} / ${check.metrics.goals}</td>
          <td class=${`number ${check.metrics.model.top_points >= check.metrics.baseline.top_points ? "better" : ""}`}>
            ${points(check.metrics.model.top_points)}
          </td>
          <td class="number">${points(check.metrics.baseline.top_points)}</td>
          <td class="number wide">${points(check.metrics.best_points)}</td>
          <td class="number wide">${number(check.metrics.model.rank_correlation, 2)}</td>
        </tr>`,
      )}
    </tbody>
  <//>`;
}

function CheckedPlayers({ check }) {
  const [filters, setFilters] = useState({ team: "", player: "", role: "" });
  const [order, setOrder] = useState("expected");
  const [all, setAll] = useState(false);
  const wanted = (player) =>
    (!filters.team || player.team.toLowerCase().includes(filters.team.toLowerCase())) &&
    (!filters.player || player.name.toLowerCase().includes(filters.player.toLowerCase())) &&
    (!filters.role || player.role === filters.role);
  const players = check.players
    .filter(wanted)
    .sort((a, b) => (order === "expected" ? b.exp_points - a.exp_points : b.points - a.points));
  const shown = all ? players : players.slice(0, SHOWN);
  return html`<section>
    <h2>${t("check.players", { round: check.round })}</h2>
    <${Filters} filters=${filters} setFilters=${setFilters}>
      <label>${t("check.sort")}
        <select value=${order} onChange=${(event) => setOrder(event.target.value)}>
          <option value="expected">${t("check.byExpected")}</option>
          <option value="scored">${t("check.byScored")}</option>
        </select>
      </label>
    <//>
    <${Table}>
      <thead>
        <tr>
          <th>${t("common.player")}</th>
          <th>${t("common.role")}</th>
          <th class="number wide">${t("common.plays")}</th>
          <th class="center">${t("check.didPlay")}</th>
          <th class="number wide">${t("common.goals")}</th>
          <th class="number">${t("check.expected")}</th>
          <th class="number">${t("check.scored")}</th>
        </tr>
      </thead>
      <tbody>
        ${shown.map(
          (player) => html`<tr>
            <td>${player.name}<div class="muted">${player.team} · ${player.opponent}</div></td>
            <td><${Role} role=${player.role} /></td>
            <td class="number wide">${percent(player.p_played)}</td>
            <td class="center">${player.played ? "✓" : html`<span class="muted">–</span>`}</td>
            <td class="number wide">${number(player.exp_goals, 2)} / ${player.goals}</td>
            <td class="number">${points(player.exp_points)}</td>
            <td class="number"><strong>${points(player.points)}</strong></td>
          </tr>`,
        )}
      </tbody>
    <//>
    ${!all && players.length > SHOWN &&
    html`<button class="link" onClick=${() => setAll(true)}>${t("check.more", { count: players.length })}</button>`}
  </section>`;
}

function Check() {
  const rounds = useRequest(() => api("/checks"), []);
  const [selected, setSelected] = useState(null);
  const chosen = selected ?? (rounds.data && rounds.data.length ? rounds.data[rounds.data.length - 1].round : null);
  const detail = useRequest(
    () => (chosen === null ? Promise.resolve(null) : api(`/checks/${chosen}`)),
    [chosen],
  );
  return html`<section>
      <h2>${t("check.title")}</h2>
      <p class="muted">${t("check.intro")}</p>
      <${Failure} error=${rounds.error} />
      <${Loading} loading=${rounds.loading && !rounds.data} />
      ${detail.data &&
      html`<div class="heading">
          <h3>${t("check.round", { round: detail.data.round })}</h3>
          <${Source} source=${detail.data.source} />
        </div>
        <${RoundSummary} check=${detail.data} />
        <p class="muted">${t("check.explain")}</p>`}
    </section>
    ${rounds.data &&
    html`<section>
      <h2>${t("check.season")}</h2>
      <${SeasonChecks} rounds=${rounds.data} selected=${chosen} onSelect=${setSelected} />
    </section>`}
    <${Failure} error=${detail.error} />
    ${detail.data && html`<${CheckedPlayers} check=${detail.data} />`}`;
}

function App() {
  const page = useHash();
  const [lang, setLang] = useStored("mister.language", browserLanguage());
  setLanguage(lang);
  const [roster, setRoster] = useStored("mister.roster", []);
  const round = useRequest(() => api("/predictions?limit=1"), []);
  const toggle = (player) => {
    if (roster.some((entry) => entry.player_key === player.player_key)) {
      setRoster(roster.filter((entry) => entry.player_key !== player.player_key));
    } else {
      setRoster([
        ...roster,
        { player_key: player.player_key, name: player.name, team: player.team, role: player.role },
      ]);
    }
  };
  const pages = {
    round: html`<${NextRound} roster=${roster} toggle=${toggle} />`,
    season: html`<${Season} roster=${roster} toggle=${toggle} />`,
    lineup: html`<${Lineup} roster=${roster} setRoster=${setRoster} toggle=${toggle} />`,
    auction: html`<${Auction} roster=${roster} />`,
    check: html`<${Check} />`,
    models: html`<${Models} />`,
  };
  return html`<header>
      <div class="brand">
        <h1>Mister</h1>
        <span class="round">${round.data ? t("header.round", { season: season(round.data.season), round: round.data.round }) : ""}</span>
      </div>
      <div class="languages">
        ${LANGUAGES.map(
          (code) => html`<button class=${code === lang ? "active" : ""} onClick=${() => setLang(code)}>${code.toUpperCase()}</button>`,
        )}
      </div>
      <nav>
        ${PAGES.map((key) => html`<a href=${`#${key}`} class=${page === key ? "active" : ""}>${t(`nav.${key}`)}</a>`)}
      </nav>
    </header>
    <main>${pages[page] || pages.round}</main>
    <footer>
      <a href="#models" class=${page === "models" ? "active" : ""}>${t("footer.models")}</a>
      <a href="/docs">${t("footer.api")}</a>
    </footer>`;
}

render(html`<${App} />`, document.getElementById("app"));