"use strict";

const $ = (id) => document.getElementById(id);
const state = { key: "", view: "overview", status: "", query: "", cases: [], selected: null, busy: false, stories: {} };
const VIEWS = {
  overview: ["Overview", "overview-view"], cases: ["Cases", "cases-view"],
  results: ["Results", "results-view"],
};
const METHODS = {
  one_step: "One step at a time", one_step_patient: "One step at a time, waits 4 days",
  person_last: "Asks a person last", person_last_patient: "Asks a person last, waits 4 days",
  planner: "Planner (used by the agent)",
};

/* Real cases from the demo that each show one thing the agent does. */
const STORIES = {
  second_try: ["The first try failed", "The agent waits, plans again and gets paid."],
  approval: ["A person decides", "The amount is large, so the agent asks first."],
  outage: ["Razorpay was down", "The agent tries again until the link works."],
  do_not_contact: ["Do not contact", "The customer said no, so the agent stops."],
};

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
  if (value === "upi") return "UPI";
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
  for (const [, id] of Object.values(VIEWS)) $(id).hidden = true;
  $("keyform").hidden = false;
  notify(state.key ? message : "");
}

/* ---------- Overview ---------- */

const bar = (share) => h("div", { class: "bar" }, h("i", { width: percent(share) }));

function showWaiting(summary) {
  const waiting = summary.by_status.waiting_approval ? summary.by_status.waiting_approval.cases : 0;
  $("waiting").textContent = String(waiting);
  $("waiting").hidden = !waiting;
  $("waiting").setAttribute("aria-label", `${waiting} waiting for approval`);
  return waiting;
}

function goToCase(id, status = "") {
  state.status = status; state.query = ""; state.selected = id;
  $("query").value = "";
  return run(() => show("cases"));
}

async function loadOverview() {
  const [data, approvals, results] = await Promise.all([
    api("/summary"), api("/cases?status=waiting_approval&limit=500"), api("/results"),
  ]);
  const count = (status) => (data.by_status[status] ? data.by_status[status].cases : 0);
  const tile = (value, label) => h("div", {}, h("strong", {}, String(value)), label);
  const waiting = showWaiting(data);

  const stories = Object.entries(STORIES).filter(([name]) => state.stories[name]);
  const intro = h("section", { class: "intro" },
    h("p", { class: "lead" }, "RecoverAI plans the best way to recover each failed payment, and asks a person when it matters."),
    stories.length ? h("div", { class: "stories" }, stories.map(([name, [title, text]]) =>
      h("button", { type: "button", class: "card", onclick: () => goToCase(state.stories[name]) },
        h("strong", {}, title), h("span", {}, text), h("span", { class: "go" }, "See this case")))) : null);

  const recovered = h("section", { class: "money card" },
    h("h3", {}, "Money recovered"),
    h("p", { class: "huge" }, money(data.recovered_amount)),
    h("p", {}, `${percent(data.recovery_rate)} of ${money(data.amount_at_risk)} at risk`),
    h("div", { class: "tiles" },
      tile(data.cases, "cases in all"), tile(count("recovered"), "paid in full"),
      tile(count("action_scheduled") + count("action_executed") + count("waiting_customer"), "in progress"),
      tile(count("escalated"), "with a person")));

  const queue = h("section", {},
    h("div", { class: "section" }, h("h3", {}, "Needs your approval"),
      waiting > 3 ? h("button", { type: "button", onclick: () => { state.status = "waiting_approval"; state.selected = null; run(() => show("cases")); } }, `View all ${waiting}`) : null),
    h("div", { class: "stack card" }, approvals.length
      ? approvals.slice(0, 3).map((item) => h("button", { type: "button", onclick: () => goToCase(item.id, "waiting_approval") },
        h("strong", {}, words(item.failure_class)), h("strong", {}, money(item.amount_at_risk, item.currency)),
        h("small", {}, words(item.case_type))))
      : h("p", { class: "empty" }, "Nothing is waiting for you.")));

  const reasons = Object.entries(data.by_failure)
    .sort(([, a], [, b]) => Number(b.at_risk) - Number(a.at_risk)).slice(0, 4)
    .map(([reason, row]) => {
      const share = Number(row.at_risk) ? row.recovered / row.at_risk : 0;
      return h("div", {}, h("span", {}, words(reason)),
        h("strong", {}, `${money(row.recovered)} of ${money(row.at_risk)}`), bar(share));
    });

  const tested = results.decisions && results.decisions.results.typical;
  const proof = tested && h("section", {},
    h("div", { class: "section" }, h("h3", {}, "Planning ahead recovers more"),
      h("button", { type: "button", onclick: () => run(() => show("results")) }, "See the proof")),
    h("div", { class: "card pink" },
      h("div", { class: "versus" }, ["one_step", "person_last_patient", "planner"].map((name) =>
        h("div", {}, h("span", {}, METHODS[name]), h("strong", {}, percent(tested[name].money_recovered)),
          bar(tested[name].money_recovered)))),
      h("p", { class: "muted" }, `Money recovered in a separate test of ${tested.planner.cases} simulated cases.`)));

  $("overview-view").replaceChildren(
    intro,
    h("div", { class: "hero" }, recovered, queue),
    h("div", { class: proof ? "lower split" : "lower" }, proof || null,
      h("section", {}, h("div", { class: "section" }, h("h3", {}, "Biggest reasons for failure")),
        h("div", { class: "card padded" }, h("div", { class: "versus" }, reasons)))));
}

/* ---------- Cases ---------- */

function renderFilters() {
  const filters = [["", "All"], ["waiting_approval", "Needs approval"], ["action_scheduled", "Scheduled"],
    ["action_executed", "Waiting"], ["recovered", "Recovered"], ["escalated", "With a person"], ["stopped", "Stopped"]];
  $("filters").replaceChildren(...filters.map(([value, label]) =>
    h("button", {
      type: "button", "aria-pressed": String(state.status === value),
      onclick: () => { state.status = value; state.selected = null; run(() => show("cases")); },
    }, label)));
}

function matches(item) {
  const text = [words(item.failure_class), words(item.case_type), STATUS[item.status], item.id,
    item.amount_at_risk, money(item.amount_at_risk, item.currency)].join(" ").toLowerCase();
  return text.includes(state.query.toLowerCase());
}

function renderRows() {
  const cases = state.cases.filter(matches);
  if (!cases.length) {
    $("rows").replaceChildren(h("p", { class: "empty" },
      state.query ? `No cases match "${state.query}".` : "No cases with this status."));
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

const span = (hours) => (hours >= 48 ? `${Math.round(hours / 24)} days` : `${Math.round(hours)} hours`);

function planSteps(plan) {
  return h("ol", { class: "plan" }, plan.map((step, index) => h("li", {},
    index === 0 ? "First" : "If that fails",
    h("strong", {}, words(step.action)),
    h("p", { class: "big" }, percent(step.chance)),
    `chance, then wait ${span(step.follow_up_hours)}`)));
}

/* What each recorded rule check means, for each way it can turn out. */
const RULES = {
  do_not_contact: { ok: () => "Customer can be contacted", blocked: () => "Customer asked not to be contacted" },
  risk: { ok: () => "No fraud warning", review: () => "A risk check failed, so a person must review this first" },
  original_payment: {
    ok: () => "Original payment still unpaid when the link was made",
    blocked: () => "The original payment went through, so nobody was asked to pay again",
    review: () => "The original payment changed in Razorpay, so a person must check it",
  },
  dispute: { ok: () => "No open dispute", blocked: () => "The customer has an open dispute" },
  message_limit: {
    ok: (item) => `${item.used} of ${item.limit} messages used in ${item.days} days`,
    blocked: (item) => `All ${item.limit} messages used in ${item.days} days`,
  },
  retry_limit: {
    ok: (item) => `${item.used} of ${item.limit} retries used`, blocked: (item) => `All ${item.limit} retries used`,
  },
  quiet_hours: { ok: () => "Daytime, so messages are allowed", wait: () => "Night time, so messages wait until morning" },
  approval: {
    ok: (item, currency) => `Under ${money(item.limit, currency)}, no approval needed`,
    approval: (item, currency) => `Over ${money(item.limit, currency)}, a person must approve`,
  },
};
const RESULT = { ok: "Passed", blocked: "Stopped", wait: "Wait", approval: "Ask", review: "Review" };

/* What Razorpay last said about the payment that first failed. */
function originalPayment(audit) {
  const last = audit.filter((event) => event.data && event.data.original_payment).at(-1);
  if (!last) return [];
  const result = { failed: "ok", captured: last.type === "case_escalated" ? "review" : "blocked" };
  return [{ rule: "original_payment", result: result[last.data.original_payment] || "review" }];
}

function ruleList(checks, currency) {
  return h("ul", { class: "rules" }, checks.filter((item) => RULES[item.rule]).map((item) =>
    h("li", {}, h("span", { class: `verdict is-${item.result}` }, RESULT[item.result]),
      RULES[item.rule][item.result](item, currency))));
}

/* The history without the parts already explained above it. */
function timeline(item) {
  const hidden = ["case_created", "case_diagnosed", "policy_checked", "case_recovered"];
  let plans = 0;
  const steps = item.audit.map((event) => {
    if (hidden.includes(event.type)) return null;
    let text = event.message.replace("Customer outreach is inside merchant-configured quiet hours.",
      "It is night time, so this waits until morning.");
    let extra = null;
    if (event.type === "action_scored") {
      plans += 1;
      if (plans === 1) return null;
      text = "The agent planned again.";
    } else if (event.type === "payment_received") {
      text = `${money(event.data.recovered_amount || item.recovered_amount, item.currency, 2)} paid.`;
      if (event.data.original_payment) text += " The original payment went through after all.";
    } else if (event.type === "action_executed") {
      const action = item.actions.find((one) => one.id === event.data.action_id);
      text = text.replace(/^(.*): done\.$/, "Done: $1.");
      if (action && action.message) {
        extra = [h("blockquote", {}, action.message),
          action.customer_notified ? null : h("p", { class: "muted" }, "Prepared, not sent. Customer messages are off.")];
      }
    }
    return h("li", { class: event.type }, h("time", { datetime: event.at }, when(event.at)), h("div", {}, text, extra));
  }).filter(Boolean);
  if (["action_executed", "waiting_customer"].includes(item.status)) {
    steps.push(h("li", { class: "now" }, h("span", {}, "Now"), h("div", {}, "Waiting for the customer to pay.")));
  }
  return steps;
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
      h("th", { class: "num" }, "Cost"), h("th", { class: "num" }, event.data.plan ? "Value of plan" : "Expected value"))),
    h("tbody", {}, rows)));
}

function renderDetail(item) {
  const all = (type) => item.audit.filter((event) => event.type === type);
  const diagnosed = all("case_diagnosed")[0];
  const checked = all("policy_checked").filter((event) => event.data.checks).at(-1);
  const plans = all("action_scored");
  const pending = item.actions.find((action) => action.status === "requires_approval");
  const parts = [
    h("div", { class: "head" },
      h("h3", {}, money(item.amount_at_risk, item.currency, 2)), badge(item.status)),
    h("p", { class: "muted" }, [
      words(item.case_type),
      item.payment_method && item.payment_method !== "unknown" ? words(item.payment_method) : null,
      item.customer && item.customer.phone ? item.customer.phone : null,
    ].filter(Boolean).join(", ")),
  ];

  if (item.status === "waiting_approval" && pending) {
    const decide = (verb) => (event) => run(async () => {
      await api(`/cases/${item.id}/${verb}`, { method: "POST", body: JSON.stringify({ approver: "Dashboard user" }) });
      await load();
      await open(item.id);
      notify(verb === "approve" ? "Approved. The agent has taken the next step." : "Rejected. Recovery has stopped.", true);
    }, event.currentTarget);
    parts.push(h("div", { class: "approval" },
      h("p", {}, h("strong", {}, "The agent needs your approval. "), `It wants to: ${words(pending.action_type).toLowerCase()}.`),
      h("div", { class: "buttons" },
        h("button", { type: "button", class: "primary", onclick: decide("approve") }, "Approve"),
        h("button", { type: "button", onclick: decide("reject") }, "Reject and stop"))));
  }

  parts.push(h("h4", {}, "What went wrong"),
    h("p", { class: "summary" }, h("strong", {}, `${words(item.failure_class)}. `), diagnosed ? diagnosed.message : ""));

  if (checked) {
    const blocked = checked.data.blocked || [];
    parts.push(h("h4", {}, "Rules checked"), ruleList([...checked.data.checks, ...originalPayment(item.audit)], item.currency),
      blocked.length ? h("p", { class: "muted" },
        `Not allowed: ${blocked.map((rule) => words(rule.action).toLowerCase()).join(", ")}.`) : null);
  }

  plans.forEach((event, index) => {
    const steps = event.data.plan || [];
    const table = decisionTable(event, item.currency);
    const title = plans.length === 1 ? "The plan" : index === 0 ? "The first plan" : "The new plan";
    parts.push(h("h4", {}, title, plans.length > 1 ? h("small", {}, when(event.at)) : null));
    if (steps.length) {
      parts.push(planSteps(steps), h("details", {}, h("summary", {}, "Compare every option"), table));
    } else parts.push(table);
  });

  const steps = timeline(item);
  if (steps.length) parts.push(h("h4", {}, "What happened"), h("ol", { class: "steps" }, steps));

  parts.push(h("details", {}, h("summary", {}, "Show full history"), h("ol", { class: "trail" }, item.audit.map((event) =>
    h("li", {}, h("time", { datetime: event.at }, when(event.at)),
      h("span", { class: "who" }, WHO[event.actor] || words(event.actor)), h("span", {}, event.message))))));
  $("detail").replaceChildren(...parts.filter(Boolean));
}

async function open(id, focus = false) {
  state.selected = id;
  document.querySelectorAll(".row").forEach((row) =>
    row.dataset.id === id ? row.setAttribute("aria-current", "") : row.removeAttribute("aria-current"));
  const row = document.querySelector(".row[aria-current]");
  if (row) { // Scroll the list only, never the page.
    const list = $("rows"), gap = row.getBoundingClientRect().top - list.getBoundingClientRect().top;
    if (gap < 0 || gap + row.offsetHeight > list.clientHeight) list.scrollTop += gap - row.offsetHeight;
  }
  renderDetail(await api(`/cases/${id}`));
  if (focus && window.innerWidth <= 1180) $("detail").scrollIntoView({ behavior: "smooth" });
}

async function load() {
  const [summary, cases] = await Promise.all([
    api("/summary"), api(`/cases?limit=500${state.status ? `&status=${state.status}` : ""}`),
  ]);
  state.cases = cases;
  showWaiting(summary);
  renderFilters();
  if (!state.selected || !cases.some((item) => item.id === state.selected && matches(item))) {
    const found = cases.filter(matches);
    const first = found.find((item) => item.status === "waiting_approval") || found[0];
    state.selected = first ? first.id : null;
  }
  renderRows();
  if (state.selected) await open(state.selected);
  else $("detail").replaceChildren(h("p", { class: "empty" }, summary.cases
    ? "Choose another status or search to see its cases." : "No cases yet. They appear when Razorpay reports a failed payment."));
}

/* ---------- Results ---------- */

const CUSTOMERS = {
  steady: "Steady customers never tire of messages.",
  typical: "Typical customers tire of messages, and some opt out.",
  harsh: "Harsh customers pay slowly, tire quickly and opt out more often.",
};

function comparison(decisions) {
  const chart = h("div", { class: "versus tall", "aria-live": "polite" });
  const about = h("p", {});
  const choices = h("div", { class: "buttons", role: "group", "aria-label": "Kind of customer" });
  const pick = (kind) => {
    const tested = decisions.results[kind];
    const best = tested.planner.money_recovered;
    const others = Object.keys(METHODS).filter((name) => name !== "planner")
      .map((name) => tested[name].money_recovered);
    about.textContent = `${CUSTOMERS[kind] || ""} The planner recovered ${percent(best)} of the money. The next best method recovered ${percent(Math.max(...others))}.`;
    chart.replaceChildren(...Object.entries(METHODS)
      .sort(([a], [b]) => tested[b].money_recovered - tested[a].money_recovered).map(([name, label]) =>
      h("div", { class: name === "planner" && "best" }, h("span", {}, label),
        h("strong", {}, percent(tested[name].money_recovered)), bar(tested[name].money_recovered))));
    for (const button of choices.children) button.setAttribute("aria-pressed", String(button.dataset.kind === kind));
  };
  const kinds = Object.keys(decisions.results);
  choices.append(...kinds.map((kind) =>
    h("button", { type: "button", "data-kind": kind, onclick: () => pick(kind) }, words(kind))));
  pick(kinds.includes("typical") ? "typical" : kinds[0]);
  return h("section", { class: "card" },
    h("h3", {}, "Planning ahead recovers more money"), about, choices, chart,
    h("p", { class: "muted" }, `Every method met the same ${decisions.results[kinds[0]].planner.cases} simulated cases for each kind of customer. Approvals were given automatically.`));
}

async function loadResults() {
  const { agent, policies, decisions } = await api("/results");
  const parts = [];
  const more = [];
  if (decisions) parts.push(comparison(decisions));
  if (agent) {
    const totals = agent.runs.reduce((sum, item) => ({
      cases: sum.cases + item.cases, risk: sum.risk + Number(item.amount_at_risk),
      got: sum.got + Number(item.recovered_amount), none: sum.none + Number(item.do_nothing_expected),
    }), { cases: 0, risk: 0, got: 0, none: 0 });
    more.push(h("section", { class: "card" },
      h("h3", {}, "The whole agent, start to finish"),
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
    const names = { rules_first: "Fixed rules", recoverai_catboost_erv: "CatBoost", logistic_erv: "Logistic regression" };
    more.push(h("section", { class: "card" },
      h("h3", {}, "Choosing the first step"),
      h("p", {}, `${policies.evaluated_case_count} new simulated cases, ${policies.rollouts_per_case} tries each. Each method picks one action per case, without planning ahead.`),
      h("div", { class: "scroll" }, h("table", {},
        h("thead", {}, h("tr", {}, h("th", {}, "Method"), h("th", {}, "Money recovered"))),
        h("tbody", {}, Object.entries(names).filter(([key]) => policies.summaries[key]).map(([key, label]) =>
          h("tr", {}, h("td", {}, label),
            h("td", {}, h("div", { class: "chance" }, h("div", { class: "bar" },
              h("i", { width: percent(policies.summaries[key].recovered_amount_rate) })),
            percent(policies.summaries[key].recovered_amount_rate))))))))));
  }
  if (more.length) parts.push(h("details", { class: "more" }, h("summary", {}, "More tests"), more));
  parts.push(h("p", { class: "muted" }, "Every result here comes from simulated customers, not real payments."));
  $("results-view").replaceChildren(...parts);
}

/* ---------- Start ---------- */

function showClock(clock) {
  if (!clock) return;
  $("now").textContent = `Day ${clock.day + 1}\n${when(clock.now)}`;
}

function show(view) {
  const [title, id] = VIEWS[view];
  state.view = view;
  $("title").textContent = title;
  document.querySelectorAll("nav button").forEach((button) =>
    button.dataset.view === view ? button.setAttribute("aria-current", "page") : button.removeAttribute("aria-current"));
  $("keyform").hidden = true;
  for (const [, other] of Object.values(VIEWS)) $(other).hidden = other !== id;
  return { overview: loadOverview, results: loadResults }[view]?.() ?? load();
}

document.querySelectorAll("nav button").forEach((button) =>
  button.addEventListener("click", () => run(() => { notify(""); return show(button.dataset.view); })));
$("query").addEventListener("input", (event) => {
  state.query = event.target.value.trim();
  if (VIEWS[state.view][1] === "cases-view") renderRows();
});
$("search").addEventListener("submit", (event) => {
  event.preventDefault();
  state.status = ""; state.selected = null;
  run(() => show("cases"));
});
$("advance").addEventListener("click", (event) => run(async () => {
  showClock(await api("/demo/advance?hours=24", { method: "POST" }));
  notify("");
  await show(state.view);
}, event.currentTarget));
$("reset").addEventListener("click", (event) => run(async () => {
  showClock(await api("/demo/reset", { method: "POST" }));
  state.selected = null; state.status = "";
  notify("");
  await show(state.view);
}, event.currentTarget));
$("keyform").addEventListener("submit", (event) => {
  event.preventDefault();
  state.key = $("key").value.trim();
  run(() => { notify(""); return show(state.view); });
});

run(async () => {
  const status = await api("/status");
  $("clock").hidden = !status.demo;
  state.stories = status.stories || {};
  showClock(status.clock);
  await show("overview");
});
