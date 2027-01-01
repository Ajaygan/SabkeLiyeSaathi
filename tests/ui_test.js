const { JSDOM, VirtualConsole } = require("jsdom");
const BASE = process.env.SLS_BASE_URL || "http://127.0.0.1:5000";
let errors = 0, passes = 0, fails = 0;
function ok(name, cond) { if (cond) { passes++; console.log("PASS", name); } else { fails++; console.log("FAIL", name); } }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, ms = 4000) {
  const start = Date.now();
  while (Date.now() - start < ms) { if (fn()) return true; await sleep(50); }
  return false;
}

(async () => {
  const vc = new VirtualConsole();
  vc.on("jsdomError", (e) => { if (!/Could not load/.test(String(e))) { errors++; console.log("JSDOM ERROR", String(e).slice(0, 250)); } });
  vc.on("error", (...a) => { errors++; console.log("CONSOLE ERROR", a.join(" ").slice(0, 250)); });
  const dom = await JSDOM.fromURL(BASE + "/", {
    runScripts: "dangerously", resources: "usable", pretendToBeVisual: true,
    virtualConsole: vc,
    beforeParse(window) {
      window.localStorage.setItem("sls-settings-v2", JSON.stringify({ onboarded: true, language: "en", text_scale: "normal" }));
      window.fetch = (path, opts) => fetch(new URL(path, BASE), opts);
      window.speechSynthesis = { speaking: false, speak() { this.speaking = true; }, cancel() { this.speaking = false; } };
      window.SpeechSynthesisUtterance = class { constructor(text) { this.text = text; } };
      const ctx = new Proxy({}, { get(t, p) { return p in t ? t[p] : () => {}; }, set(t, p, v) { t[p] = v; return true; } });
      window.HTMLCanvasElement.prototype.getContext = () => ctx;
      window.HTMLCanvasElement.prototype.toDataURL = () => "data:image/png;base64,";
    },
  });
  const { window } = dom;
  const d = window.document;
  const $ = (s) => d.querySelector(s);
  const $$ = (s) => Array.from(d.querySelectorAll(s));
  await waitFor(() => window.SLSI18n && $("#decodeBtn") && $("#languageSelect").options.length === 13);
  await sleep(400);
  ok("13 languages in picker", $("#languageSelect").options.length === 13);
  ok("onboarding stays closed", $("#onboarding").hidden);
  ok("skip link present", !!$(".skip-link"));
  ok("text size control present", !!$("#settingsTextScale"));
  ok("why panel initially hidden", $("#whyPanel").hidden);

  // Decode exact seed phrase
  $("#phraseInput").value = "Fan off, spider coming";
  $("#decodeBtn").click();
  await waitFor(() => !$("#decodeResults").hidden && $("#confidenceValue").textContent !== "0%");
  const score = $("#confidenceValue").textContent;
  ok("confidence meter renders (" + score + ")", /^\d+%$/.test(score) && parseInt(score, 10) >= 60);
  ok("source badge shows seed", /seed/i.test($("#confidenceSource").textContent));
  ok("calm response shown", $("#resCalmResponse").textContent.length > 20);
  ok("read aloud available", !$("#readAloudBtn").hidden);

  // Transparency disclosure
  $("#whyBtn").click();
  ok("why panel opens", !$("#whyPanel").hidden && $("#whyBtn").getAttribute("aria-expanded") === "true");
  ok("why panel lists ranked matches", $$("#whyList .why-row").length > 0);
  ok("why panel shows similarity", /Similarity/.test($("#whyList").textContent));
  $("#whyBtn").click();
  ok("why panel closes", $("#whyPanel").hidden);

  // Read aloud button toggles without throwing
  $("#readAloudBtn").click();
  ok("read aloud starts", window.speechSynthesis.speaking === true);
  $("#readAloudBtn").click();
  ok("read aloud stops", window.speechSynthesis.speaking === false);

  // Low confidence -> auto feedback sheet. A unique phrase keeps the test
  // repeatable against a store that already has caregiver-verified records.
  const unknownPhrase = "zzq purple triangle " + Date.now().toString(36);
  $("#phraseInput").value = unknownPhrase;
  $("#decodeBtn").click();
  await waitFor(() => !$("#refineModal").hidden);
  ok("low confidence auto-opens verify sheet", !$("#refineModal").hidden);
  ok("confidence hint visible", !$("#confidenceHint").hidden);
  $("#refineForm").elements.calm_response.value = "I hear you. Let us look together slowly.";
  $("#refineForm").dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
  await waitFor(() => $("#refineModal").hidden && $("#confidenceValue").textContent === "100%", 6000);
  ok("verified correction re-decodes at 100%", $("#confidenceValue").textContent === "100%");
  ok("verified source badge", /caregiver/i.test($("#confidenceSource").textContent));
  ok("caregiver words returned", /Let us look together/.test($("#resCalmResponse").textContent));

  // Accessibility preference
  $("#settingsTextScale").value = "larger";
  $("#settingsTextScale").dispatchEvent(new window.Event("change", { bubbles: true }));
  ok("text scale applies", d.documentElement.getAttribute("data-scale") === "larger");

  // Notebook search filters rows
  $$(".rail-tab").find((t) => t.dataset.workspace === "profile").click();
  await waitFor(() => $$("#dictionaryList .notebook-row").length > 0);
  const rows = $$("#dictionaryList .notebook-row");
  $("#dictionarySearch").value = "Amma bus";
  $("#dictionarySearch").dispatchEvent(new window.Event("input", { bubbles: true }));
  ok("dictionary search filters rows", $$("#dictionaryList .notebook-row").filter((r) => !r.hidden).length < rows.length);
  $("#dictionarySearch").value = "";
  $("#dictionarySearch").dispatchEvent(new window.Event("input", { bubbles: true }));
  ok("dictionary search resets", $$("#dictionaryList .notebook-row").filter((r) => !r.hidden).length === rows.length);

  // Language switch (Tamil) relocalises and re-decodes
  $("#languageSelect").value = "ta";
  $("#languageSelect").dispatchEvent(new window.Event("change", { bubbles: true }));
  await waitFor(() => $("#decodeBtn span").textContent !== "Decode with Local AI", 6000);
  ok("Tamil relocalises button", $("#decodeBtn span").textContent !== "Decode with Local AI");

  console.log(`\n${passes} passed, ${fails} failed, errors=${errors}`);
  dom.window.close();
  process.exit(fails || errors ? 1 : 0);
})().catch((e) => { console.error("FATAL", e); process.exit(1); });
