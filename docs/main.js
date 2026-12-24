"use strict";

/*
 * Board demo. The numbers are real: position "opening_16" of LucidTree's MCTS golden master
 * (tests/golden/golden.npz), searched by the v1 model with 2,048 simulations.
 * network = the policy prior (%), search = the share of root visits (%).
 */
const COLUMNS = "ABCDEFGHJKLMNOPQRST";
const MOVES =
  "D4 Q16 Q4 D16 F3 R6 F17 C14 K10 K4 D10 K16 Q10 C6 O3 O17".split(" ");
const CANDIDATES = [
  { point: "C17", network: 3.0, search: 45.7 },
  { point: "D18", network: 22.6, search: 8.3 },
  { point: "C5", network: 11.9, search: 3.9 },
  { point: "R5", network: 11.4, search: 4.4 },
  { point: "R8", network: 7.8, search: 1.7 },
  { point: "D17", network: 4.4, search: 6.5 },
  { point: "R14", network: 2.7, search: 0.8 },
  { point: "S4", network: 2.6, search: 1.2 },
  { point: "C4", network: 2.6, search: 1.4 },
  { point: "M3", network: 2.3, search: 0.9 },
  { point: "C8", network: 2.0, search: 0.6 },
];
const LABEL_FROM = 8; // percent; smaller circles have no room for a number
const MAX_RADIUS = 0.98; // in board squares, for the largest share

const SVG = "http://www.w3.org/2000/svg";

function svgElement(name, attributes, parent) {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) {
    element.setAttribute(key, value);
  }
  parent.append(element);
  return element;
}

/** "C17" -> x/y in board squares from the top-left corner. */
function toXY(point) {
  return {
    x: COLUMNS.indexOf(point[0]),
    y: 19 - Number(point.slice(1)),
  };
}

function drawBoard(container) {
  const svg = svgElement(
    "svg",
    {
      viewBox: "-1.2 -1.2 20.4 20.4",
      role: "img",
      "aria-label":
        "Go board with 16 stones. Green circles mark the moves LucidTree is considering; larger circles mean a larger share.",
    },
    container
  );

  let path = "";
  for (let i = 0; i < 19; i++) {
    path += `M0 ${i}H18M${i} 0V18`;
  }
  svgElement("path", { d: path, class: "grid", "stroke-width": 0.045 }, svg);
  for (const x of [3, 9, 15]) {
    for (const y of [3, 9, 15]) {
      svgElement("circle", { cx: x, cy: y, r: 0.12, class: "star" }, svg);
    }
  }

  MOVES.forEach((point, i) => {
    const { x, y } = toXY(point);
    const stone = i % 2 === 0 ? "stone-b" : "stone-w";
    svgElement("circle", { cx: x, cy: y, r: 0.46, class: stone }, svg);
  });

  return CANDIDATES.map((candidate) => {
    const { x, y } = toXY(candidate.point);
    const group = svgElement("g", { class: "candidate" }, svg);
    const circle = svgElement("circle", { cx: x, cy: y, r: MAX_RADIUS }, group);
    const label = svgElement("text", { x, y: y + 0.18 }, group);
    return { ...candidate, circle, label };
  });
}

function setUpDemo() {
  const container = document.getElementById("board");
  const marks = drawBoard(container);
  const buttons = document.querySelectorAll("[data-view]");
  const readouts = document.querySelectorAll("[data-readout]");
  const largest = Math.max(...CANDIDATES.flatMap((c) => [c.network, c.search]));

  function show(view) {
    for (const mark of marks) {
      const share = mark[view];
      // Area, not radius, is proportional to the share.
      mark.circle.style.transform = `scale(${Math.sqrt(share / largest)})`;
      mark.label.textContent = `${Math.round(share)}%`;
      mark.label.style.opacity = share >= LABEL_FROM ? 1 : 0;
    }
    for (const button of buttons) {
      button.setAttribute("aria-pressed", String(button.dataset.view === view));
    }
    for (const readout of readouts) {
      readout.hidden = readout.dataset.readout !== view;
    }
  }

  for (const button of buttons) {
    button.addEventListener("click", () => show(button.dataset.view));
  }
  show("network");
}

function setUpStones() {
  for (const row of document.querySelectorAll(".stones")) {
    for (const [color, count] of [
      ["black", Number(row.dataset.pro)],
      ["white", Number(row.dataset.kata)],
    ]) {
      for (let i = 0; i < count; i++) {
        const stone = document.createElement("i");
        stone.className = `stone ${color}`;
        row.append(stone);
      }
    }
    row.setAttribute("aria-hidden", "true"); // the text next to it gives the numbers
  }
}

function setUpCopy() {
  const button = document.getElementById("copy");
  if (!navigator.clipboard) return;
  button.hidden = false;
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(document.getElementById("setup").textContent);
      button.textContent = "Copied";
    } catch {
      button.textContent = "Failed";
    }
    setTimeout(() => (button.textContent = "Copy"), 2000);
  });
}

setUpDemo();
setUpStones();
setUpCopy();
