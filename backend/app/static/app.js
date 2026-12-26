"use strict";

const $ = (id) => document.getElementById(id);
const state = { key: "", demo: false, status: "", selected: null, busy: false };

/* Build elements with text nodes only, so stored data can never become markup. */
function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (value === null || value === undefined || value === false) continue;
    if (name === "class") node.className = value;
    else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name === "width") node.style.width = value;
    else node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.flat().filter((child) => child !== null && child !== undefined));
  return node;
}

const words = (value) => {
  const text = String(value || "unknown").replaceAll("_", " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
};
const money = (value, currency = "INR", digits = 0) =>
  new Intl.NumberFormat("en-IN", { style: "currency", currency, maximumFractionDigits: digits }).format(Number(value));
const percent = (value) => `${(Number(value) * 100).toFixed(1)}%`;
const when = (value) =>
  new Date(value).toLocaleString("en-IN", {
    day: "numeric", month: "short", hour: "numeric", minute: "2-digit", timeZone: "Asia/Kolkata",
  });
const STATUS = {
  open: "New", diagnosed: "New", planned: "Planned", waiting_approval: "Needs approval",
  action_scheduled: "Scheduled", action_executed: "Waiting for payment",
  waiting_customer: "Waiting for payment", recovered: "Recovered",
  escalated: "With a person", stopped: "Stopped",
};
const WHO = {
  system: "Agent", razorpay: "Razorpay", ml_model: "Model", policy_engine: "Policy", human: "Person",
};
const badge = (status) => h("span", { class: `state ${status}` }, STATUS[status] || words(status));

async function api(path, options = {}) {
  const headers = { "Content-Type": "application/json" };
  if (state.key) headers["X-API-Key"] = state.key;
  const response = await fetch(`/api${path}`, { ...options, headers });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(typeof body.detail === "string" ? body.detail : "Something went wrong.");
    error.status = response.status;
    throw error;
  }
  return body;
}

function notify(message, good = false) {
  $("notice").textContent = message || "";
  $("notice").hidden = !message;
  $("notice").classList.toggle("good", good);
}

async function run(work, button) {
  if (state.busy) return;
  state.busy = true;
  if (button) button.disabled = true;
  try {
    await work();
  } catch (error) {
    if (error.status === 401 || error.status === 503) showKeyForm(error.message);
    else notify(error.message);
  } finally {
    state.busy = false;
    if (button) button.disabled = false;
  }
}

function showKeyForm(message) {
  $("cases-view").hidden = true;
  $("results-view").hidden = true;
  $("keyform").hidden = false;
  notify(state.key ? message : "");
}

/* ---------- Cases ---------- */

function renderFigures(data) {
  const count = (status) => (data.by_status[status] ? data.by_status[status].cases : 0);
  const figure = (label, value, lead) =>
    h("div", { class: lead && "lead" }, h("p", { class: "label" }, label), h("p", { class: "value" }, value));
  const lead = figure(
    `Recovered from ${money(data.amount_at_risk)} at risk`,
    `${money(data.recovered_amount)} (${percent(data.recovery_rate)})`, true,
  );
  lead.append(h("div", { class: "bar" }, h("i", { width: percent(data.recovery_rate) })));
  $("figures").replaceChildren(
    lead,
    figure("Need approval", String(count("waiting_approval"))),
    figure("With a person", String(count("escalated"))),
    figure("Recovered cases", `${count("recovered")} of ${data.cases}`),
  );
  const filters = [["", "All"], ["waiting_approval", "Needs approval"], ["action_scheduled", "Scheduled"],
    ["action_executed", "Waiting"], ["recovered", "Recovered"], ["escalated", "With a person"], ["stopped", "Stopped"]];
  $("filters").replaceChildren(...filters.map(([value, label]) =>
    h("button", {
      type: "button", "aria-pressed": String(state.status === value),
      onclick: () => { state.status = value; state.selected = null; run(load); },
    }, label)));
}

function renderRows(cases) {
  if (!cases.length) {
    $("rows").replaceChildren(h("p", { class: "empty" }, "No cases with this status."));
    return;
  }
  $("rows").replaceChildren(...cases.map((item) =>
    h("button", {
      type: "button", class: "row", "aria-current": item.id === state.selected,
      onclick: () => run(() => open(item.id, true)), "data-id": item.id,
    },
    h("strong", {}, words(item.failure_class)),
    h("span", { class: "amount" }, money(item.amount_at_risk, item.currency)),
    h("small", {}, words(item.case_type)),
    badge(item.status))));
}

function decisionTable(event, currency) {
  const rows = event.data.ranked.map((item, index) =>
    h("tr", { class: index === 0 && "chosen" },
      h("td", {}, words(item.action), index === 0 ? " (chosen)" : "",
        item.policy === "requires_approval" ? h("div", { class: "muted" }, "Needs approval") : null),
      h("td", {}, h("div", { class: "chance" },
        h("div", { class: "bar" }, h("i", { width: percent(item.probability) })), percent(item.probability))),
      h("td", { class: "num" }, money(item.cost, currency, 2)),
      h("td", { class: "num" }, money(item.expected_value, currency))));
  return h("div", { class: "scroll" }, h("table", {},
    h("thead", {}, h("tr", {}, h("th", {}, "Option"), h("th", {}, "Chance of payment"),
      h("th", { class: "num" }, "Cost"), h("th", { class: "num" }, "Expected value"))),
    h("tbody", {}, rows)));
}

function renderDetail(item) {
  const last = (type) => item.audit.filter((event) => event.type === type).at(-1);
  const diagnosed = item.audit.find((event) => event.type === "case_diagnosed");
  const scored = last("action_scored");
  const checked = last("policy_checked");
  const blocked = checked && checked.data.blocked ? checked.data.blocked : [];
  const pending = item.actions.find((action) => action.status === "requires_approval");
  const parts = [
    h("div", { class: "head" },
      h("h2", {}, `${money(item.amount_at_risk, item.currency, 2)}`), badge(item.status)),
    h("p", { class: "summary" }, h("strong", {}, `${words(item.failure_class)}. `),
      diagnosed ? diagnosed.message : ""),
    h("p", { class: "muted" }, [
      item.payment_method && item.payment_method !== "unknown" ? words(item.payment_method) : null,
      item.customer && item.customer.phone ? item.customer.phone : null,
      Number(item.recovered_amount) > 0 ? `${money(item.recovered_amount, item.currency, 2)} recovered` : null,
      item.customer && item.customer.do_not_contact ? "Asked not to be contacted" : null,
    ].filter(Boolean).join(", ")),
  ];

  if (item.status === "waiting_approval" && pending) {
    const request = last("approval_requested");
    const decide = (verb) => (event) => run(async () => {
      await api(`/cases/${item.id}/${verb}`, { method: "POST", body: JSON.stringify({ approver: "Dashboard user" }) });
      await load();
      await open(item.id);
      notify(verb === "approve" ? "Approved. The agent has taken the next step." : "Rejected. Recovery has stopped.", true);
    }, event.currentTarget);
    parts.push(h("div", { class: "approval" },
      h("p", {}, h("strong", {}, `${words(pending.action_type)} needs your approval. `),
        request && request.data.reason ? request.data.reason : ""),
      h("div", { class: "buttons" },
        h("button", { type: "button", class: "primary", onclick: decide("approve") }, "Approve"),
        h("button", { type: "button", onclick: decide("reject") }, "Reject and stop"))));
  }

  if (scored) {
    parts.push(h("h3", {}, "Why the agent chose this"), decisionTable(scored, item.currency));
    if (blocked.length) {
      parts.push(h("ul", { class: "blocked muted" }, blocked.map((rule) =>
        h("li", {}, `${words(rule.action)} blocked: ${rule.explanation}`))));
    }
  }

  const taken = item.actions.filter((action) => !["proposed", "requires_approval"].includes(action.status));
  if (taken.length) {
    parts.push(h("h3", {}, "Steps taken"), h("div", { class: "scroll" }, h("table", {}, h("tbody", {},
      taken.map((action) => h("tr", {},
        h("td", {}, words(action.action_type),
          action.message ? h("blockquote", {}, action.message) : null,
          action.message && !action.customer_notified
            ? h("p", { class: "muted" }, "Prepared, not sent. Customer messages are off.") : null),
        h("td", {}, h("span", { class: `state ${action.status}` }, words(action.status))),
        h("td", { class: "num muted" }, action.executed_at || action.scheduled_for
          ? when(action.executed_at || action.scheduled_for) : "")))))));
  }

  parts.push(h("h3", {}, "Audit trail"), h("ol", { class: "trail" }, item.audit.map((event) =>
    h("li", {}, h("time", { datetime: event.at }, when(event.at)),
      h("span", { class: "who" }, WHO[event.actor] || words(event.actor)), h("span", {}, event.message)))));
  $("detail").replaceChildren(...parts);
}

async function open(id, focus = false) {
  state.selected = id;
  document.querySelectorAll(".row").forEach((row) =>
    row.dataset.id === id ? row.setAttribute("aria-current", "") : row.removeAttribute("aria-current"));
  renderDetail(await api(`/cases/${id}`));
  if (focus && window.innerWidth <= 960) $("detail").scrollIntoView({ behavior: "smooth" });
}

async function load() {
  const [summary, cases] = await Promise.all([
    api("/summary"), api(`/cases?limit=500${state.status ? `&status=${state.status}` : ""}`),
  ]);
  renderFigures(summary);
  if (!state.selected || !cases.some((item) => item.id === state.selected)) {
    const first = cases.find((item) => item.status === "waiting_approval") || cases[0];
    state.selected = first ? first.id : null;
  }
  renderRows(cases);
  if (state.selected) await open(state.selected);
  else $("detail").replaceChildren(h("p", { class: "empty" }, summary.cases
    ? "Choose another status to see its cases." : "No cases yet. They appear when Razorpay reports a failed payment."));
}

/* ---------- Results ---------- */

async function loadResults() {
  const { agent, policies } = await api("/results");
  const parts = [];
  if (agent) {
    const totals = agent.runs.reduce((sum, item) => ({
      cases: sum.cases + item.cases, risk: sum.risk + Number(item.amount_at_risk),
      got: sum.got + Number(item.recovered_amount), none: sum.none + Number(item.do_nothing_expected),
    }), { cases: 0, risk: 0, got: 0, none: 0 });
    parts.push(h("section", {},
      h("h2", {}, "The whole agent, start to finish"),
      h("p", {}, `${totals.cases} simulated cases in ${agent.runs.length} separate runs. The agent recovered ${percent(totals.got / totals.risk)} of the money at risk. Doing nothing would be expected to bring in ${percent(totals.none / totals.risk)}. Approvals were given automatically.`),
      h("div", { class: "scroll" }, h("table", {},
        h("thead", {}, h("tr", {}, ["Run", "At risk", "Recovered", "By payment link", "By a person", "Doing nothing"].map((label, i) =>
          h("th", { class: i > 0 && "num" }, label)))),
        h("tbody", {}, agent.runs.map((item, index) => h("tr", {},
          h("td", {}, `${index + 1}`), h("td", { class: "num" }, money(item.amount_at_risk)),
          h("td", { class: "num" }, percent(item.recovery_rate)),
          h("td", { class: "num" }, percent(item.recovered_by.payment_link / item.amount_at_risk)),
          h("td", { class: "num" }, percent(item.recovered_by.person / item.amount_at_risk)),
          h("td", { class: "num" }, percent(item.do_nothing_rate)))))))));
  }
  if (policies) {
    const names = { rules_first: "Fixed rules", recoverai_catboost_erv: "CatBoost (used by the agent)", logistic_erv: "Logistic regression" };
    parts.push(h("section", {},
      h("h2", {}, "Choosing the first step"),
      h("p", {}, `${policies.evaluated_case_count} new simulated cases, ${policies.rollouts_per_case} tries each. Each method picks one action per case.`),
      h("div", { class: "scroll" }, h("table", {},
        h("thead", {}, h("tr", {}, h("th", {}, "Method"), h("th", {}, "Money recovered"))),
        h("tbody", {}, Object.entries(names).filter(([key]) => policies.summaries[key]).map(([key, label]) =>
          h("tr", { class: key === "recoverai_catboost_erv" && "chosen" }, h("td", {}, label),
            h("td", {}, h("div", { class: "chance" }, h("div", { class: "bar" },
              h("i", { width: percent(policies.summaries[key].recovered_amount_rate) })),
            percent(policies.summaries[key].recovered_amount_rate))))))))));
  }
  parts.push(h("p", { class: "muted" }, "Every result here comes from simulated customers, not real payments."));
  $("results-view").replaceChildren(...parts);
}

/* ---------- Start ---------- */

function showClock(clock) {
  if (!clock) return;
  $("now").textContent = `Day ${clock.day + 1}, ${when(clock.now)}`;
}

function show(view) {
  document.querySelectorAll("nav button").forEach((button) =>
    button.dataset.view === view ? button.setAttribute("aria-current", "page") : button.removeAttribute("aria-current"));
  $("keyform").hidden = true;
  $("cases-view").hidden = view !== "cases";
  $("results-view").hidden = view !== "results";
  return view === "cases" ? load() : loadResults();
}

document.querySelectorAll("nav button").forEach((button) =>
  button.addEventListener("click", () => run(() => { notify(""); return show(button.dataset.view); })));
$("advance").addEventListener("click", (event) => run(async () => {
  showClock(await api("/demo/advance?hours=24", { method: "POST" }));
  notify("");
  await show("cases");
}, event.currentTarget));
$("reset").addEventListener("click", (event) => run(async () => {
  showClock(await api("/demo/reset", { method: "POST" }));
  state.selected = null; state.status = "";
  notify("");
  await show("cases");
}, event.currentTarget));
$("keyform").addEventListener("submit", (event) => {
  event.preventDefault();
  state.key = $("key").value.trim();
  run(() => { notify(""); return show("cases"); });
});

run(async () => {
  const status = await api("/status");
  state.demo = status.demo;
  $("mode").hidden = !status.demo;
  $("mode").textContent = "Demo with simulated payments";
  $("clock").hidden = !status.demo;
  showClock(status.clock);
  await show("cases");
});
