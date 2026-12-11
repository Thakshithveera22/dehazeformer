const $ = (s) => document.querySelector(s);
let tab = "sample";

document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  tab = b.dataset.tab;
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  $("#tab-sample").classList.toggle("hidden", tab !== "sample");
  $("#tab-upload").classList.toggle("hidden", tab !== "upload");
}));

fetch("/samples").then((r) => r.json()).then((list) => {
  const sel = $("#sampleSel");
  list.forEach((s) => { const o = document.createElement("option"); o.value = s.id; o.textContent = s.label; sel.appendChild(o); });
  const pick = list.find((s) => s.id === "ohaze/17_outdoor") || list[0];
  if (pick) sel.value = pick.id;
  if (!list.length) { sel.innerHTML = "<option value=''>No sample photos found, use Upload</option>"; }
});

function resetCards() {
  document.querySelectorAll(".card .imgwrap").forEach((w) => { w.innerHTML = '<div class="ph">waiting</div>'; });
  $("#c-gt .imgwrap").innerHTML = '<div class="ph">not provided</div>';
  $("#c-wb .info").textContent = "";
  $("#c-hazemap .rval").textContent = "?";
  $("#scoreBox").classList.add("hidden");
  $("#scoreTable tbody").innerHTML = "";
  $("#chips").classList.add("hidden");
}

function setImage(id, url) {
  const w = $("#c-" + id + " .imgwrap");
  if (!w) return;
  w.innerHTML = "";
  const img = document.createElement("img");
  img.src = url; img.alt = id;
  img.addEventListener("click", () => { $("#lightbox img").src = url; $("#lightbox").classList.remove("hidden"); });
  w.appendChild(img);
}
$("#lightbox").addEventListener("click", () => $("#lightbox").classList.add("hidden"));

function showScores(rows) {
  const body = $("#scoreTable tbody");
  const bestP = Math.max(...rows.map((r) => r.psnr));
  rows.forEach((r) => {
    const tr = document.createElement("tr");
    if (r.psnr === bestP) tr.className = "best";
    tr.innerHTML = `<td>${r.name}</td><td>${r.psnr.toFixed(2)}</td><td>${r.ssim.toFixed(3)}</td><td>${r.ciede2000.toFixed(2)}</td>`;
    body.appendChild(tr);
  });
  $("#scoreBox").classList.remove("hidden");
  const f = rows[rows.length - 1], h0 = rows[0];
  const chip = (label, val, note) => `<div class="chip"><span>${label}</span><b>${val}</b><small>${note}</small></div>`;
  const dp = f.psnr - h0.psnr, ds = f.ssim - h0.ssim, dc = f.ciede2000 - h0.ciede2000;
  const sg = (v, d) => (v >= 0 ? "+" : "") + v.toFixed(d);
  $("#chips").innerHTML =
    chip("PSNR", f.psnr.toFixed(2) + " dB", sg(dp, 2) + " dB vs hazy") +
    chip("SSIM", f.ssim.toFixed(3), sg(ds, 3) + " vs hazy") +
    chip("CIEDE2000", f.ciede2000.toFixed(2), sg(dc, 2) + " vs hazy");
  $("#chips").classList.remove("hidden");
}

$("#runBtn").addEventListener("click", async () => {
  const fd = new FormData();
  if (tab === "sample") {
    const sid = $("#sampleSel").value;
    if (!sid) { return setStatus("Choose a sample first.", true); }
    fd.append("sample", sid);
  } else {
    const f = $("#hazyFile").files[0];
    if (!f) { return setStatus("Choose a hazy image first.", true); }
    fd.append("hazy", f);
    const g = $("#gtFile").files[0];
    if (g) fd.append("gt", g);
  }
  $("#results").classList.remove("hidden");
  resetCards();
  $("#runBtn").disabled = true;
  setStatus("Working. The first run also loads the network, so it takes a little longer.");
  try {
    const resp = await fetch("/run", { method: "POST", body: fd });
    if (!resp.ok) { const j = await resp.json().catch(() => ({})); throw new Error(j.error || "Request failed"); }
    const reader = resp.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
        if (line) handle(JSON.parse(line));
      }
    }
    setStatus("Done. Click any image to enlarge it.");
  } catch (e) {
    setStatus("Error: " + e.message, true);
  } finally {
    $("#runBtn").disabled = false;
  }
});

function handle(m) {
  if (m.kind === "image") {
    setImage(m.id, m.img);
    if (m.id === "wb" && m.info) $("#c-wb .info").textContent = "Colour gains R, G, B: " + m.info.gains.join(", ") + ".";
    if (m.id === "hazemap" && m.info) $("#c-hazemap .rval").textContent = m.info.r;
    const names = { input: "Step 1 running: white balance", wb: "Step 2 running: DehazeFormer (the slow step)", network: "Step 3 and 4 running", final: "Finishing" };
    if (names[m.id]) setStatus(names[m.id] + " ...");
  } else if (m.kind === "scores") {
    showScores(m.rows);
  } else if (m.kind === "error") {
    setStatus("Error: " + m.message, true);
  }
}

function setStatus(t, err) { const s = $("#status"); s.textContent = t; s.className = err ? "err" : ""; }
