import { MLP, measure, update } from "./nn.js";
import { shapes } from "./shapes.js";

const SIZES = [2, 8, 8, 1];
const LEARNING_RATE = 0.3; // how big a step each number takes
const ROUND_PAUSE = 30; // milliseconds, slow enough to watch
const EDGE = 1.5; // the map goes from -EDGE to EDGE in both directions
const CELLS = 40; // the map is colored in CELLS x CELLS spots
const MAX_DOTS = 300; // more dots make every round slower
const DOT_GAP = 0.12; // space between dots while drawing

const $ = (id) => document.getElementById(id);
const map = $("map");

let network, dots, score, round;
let timer = null; // set while training runs
let selected = { layer: 2, index: 0 }; // the neuron shown in the table
let drawing = false;

// ---------- Colors ----------

const BLUE = [36, 89, 196];
const ORANGE = [217, 102, 31];
const PAPER = [245, 245, 243];

// -1 is orange, 0 is paper, 1 is blue
function paint(pixels, cell, guess) {
  const color = guess > 0 ? BLUE : ORANGE;
  const strength = Math.abs(guess) * 0.75; // softer than the dots, so they stay visible
  for (let i = 0; i < 3; i++) pixels[cell * 4 + i] = PAPER[i] + (color[i] - PAPER[i]) * strength;
  pixels[cell * 4 + 3] = 255;
}

// ---------- The network picture ----------

function makeCanvas() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = CELLS;
  return canvas;
}

function nameOf(layer, index) {
  return layer === SIZES.length - 2 ? "Output neuron" : `Layer ${layer + 1}, neuron ${index + 1}`;
}

// One small canvas per neuron, in the same shape as network.layers
const pictures = SIZES.slice(1).map((count) => Array.from({ length: count }, makeCanvas));

function buildNetwork() {
  const inputs = document.createElement("div");
  inputs.className = "layer";
  inputs.innerHTML = "<span>x</span><span>y</span>";
  $("network").append(inputs);

  pictures.forEach((layer, l) => {
    const column = document.createElement("div");
    column.className = "layer";
    layer.forEach((canvas, i) => {
      const button = document.createElement("button");
      button.className = "neuron";
      button.ariaLabel = nameOf(l, i);
      button.append(canvas);
      button.onclick = () => {
        selected = { layer: l, index: i };
        draw();
      };
      column.append(button);
    });
    $("network").append(column);
  });
}

// One line per weight: thicker means stronger, blue is positive, orange is negative
function drawLines() {
  const box = $("network").getBoundingClientRect();
  const columns = [...document.querySelectorAll(".layer")].map((column) =>
    [...column.children].map((node) => {
      const r = node.getBoundingClientRect();
      return { left: r.left - box.left, right: r.right - box.left, y: r.top + r.height / 2 - box.top };
    }),
  );

  $("lines").innerHTML = network.layers
    .flatMap((layer, l) =>
      layer.flatMap((neuron, i) =>
        neuron.weights.map((weight, from) => {
          const a = columns[l][from];
          const b = columns[l + 1][i];
          const middle = (a.right + b.left) / 2;
          const isSelected = l === selected.layer && i === selected.index;
          return `<path d="M${a.right} ${a.y}C${middle} ${a.y} ${middle} ${b.y} ${b.left} ${b.y}" fill="none"
            stroke="var(${weight.data > 0 ? "--blue" : "--orange"})"
            stroke-width="${Math.min(5, 0.3 + Math.abs(weight.data) * 1.5)}"
            opacity="${isSelected ? 0.9 : 0.25}" />`;
        }),
      ),
    )
    .join("");
}

// ---------- The maps ----------

// Ask the network about every spot and color the picture of every neuron
function drawPictures() {
  const images = pictures.map((layer) => layer.map(() => new ImageData(CELLS, CELLS)));
  for (let cell = 0; cell < CELLS * CELLS; cell++) {
    const x = (((cell % CELLS) + 0.5) / CELLS) * 2 * EDGE - EDGE;
    const y = EDGE - ((Math.floor(cell / CELLS) + 0.5) / CELLS) * 2 * EDGE;
    network.outputs([x, y]).forEach((layer, l) =>
      layer.forEach((value, i) => paint(images[l][i].data, cell, value.data)),
    );
  }
  pictures.forEach((layer, l) =>
    layer.forEach((canvas, i) => canvas.getContext("2d").putImageData(images[l][i], 0, 0)),
  );
}

function drawMap() {
  const size = map.clientWidth * devicePixelRatio;
  map.width = map.height = size;
  const pen = map.getContext("2d");
  pen.drawImage(pictures.at(-1)[0], 0, 0, size, size);

  const r = 5 * devicePixelRatio;
  pen.strokeStyle = "white";
  pen.lineWidth = 1.5 * devicePixelRatio;
  for (const { x, y, group } of dots) {
    const px = ((x + EDGE) / (2 * EDGE)) * size;
    const py = ((EDGE - y) / (2 * EDGE)) * size;
    pen.beginPath();
    if (group > 0) {
      pen.arc(px, py, r, 0, 2 * Math.PI);
    } else {
      pen.moveTo(px, py - r * 1.25);
      pen.lineTo(px + r * 1.25, py);
      pen.lineTo(px, py + r * 1.25);
      pen.lineTo(px - r * 1.25, py);
      pen.closePath();
    }
    pen.fillStyle = `rgb(${group > 0 ? BLUE : ORANGE})`;
    pen.fill();
    pen.stroke();
  }
}

// ---------- The numbers ----------

function drawNumbers() {
  $("round").textContent = round;
  $("error").textContent = dots.length ? score.error.toFixed(3) : "–";
  $("correct").textContent = dots.length ? `${score.correct} of ${dots.length}` : "–";
  $("train").textContent = timer ? "Pause" : "Train";
  $("train").disabled = $("step").disabled = dots.length === 0;

  const { layer, index } = selected;
  const neuron = network.layers[layer][index];
  const show = (n) => n.toFixed(3).replace(/^-(0\.000)$/, "$1");
  const row = (name, p) =>
    `<tr><th scope="row">${name}</th><td>${show(p.data)}</td><td>${show(p.grad)}</td><td>${show(-LEARNING_RATE * p.grad)}</td></tr>`;

  $("neuron-name").textContent = nameOf(layer, index);
  $("numbers").innerHTML =
    neuron.weights.map((w, i) => row(layer === 0 ? "xy"[i] : `Neuron ${i + 1}`, w)).join("") + row("Bias", neuron.bias);
  document.querySelectorAll(".neuron").forEach((button) => {
    button.ariaPressed = button.ariaLabel === nameOf(layer, index);
  });
}

function draw() {
  drawPictures();
  drawMap();
  drawLines();
  drawNumbers();
}

// ---------- Training ----------

function setTraining(on) {
  clearInterval(timer);
  timer = on ? setInterval(trainOneRound, ROUND_PAUSE) : null;
}

// The gradients are always ready, because every change ends with measure()
function trainOneRound() {
  update(network, LEARNING_RATE);
  score = measure(network, dots);
  round += 1;
  draw();
}

function setDots(newDots) {
  dots = newDots;
  if (dots.length === 0) setTraining(false);
  score = measure(network, dots);
  draw();
}

function startOver(newDots) {
  setTraining(false);
  network = new MLP(SIZES);
  round = 0;
  setDots(newDots);
}

// ---------- Drawing dots ----------

function addDot(event) {
  const box = map.getBoundingClientRect();
  const x = ((event.clientX - box.left) / box.width) * 2 * EDGE - EDGE;
  const y = EDGE - ((event.clientY - box.top) / box.height) * 2 * EDGE;
  const last = dots.at(-1);
  const tooClose = event.type === "pointermove" && last && Math.hypot(x - last.x, y - last.y) < DOT_GAP;
  if (tooClose || dots.length >= MAX_DOTS || Math.abs(x) > EDGE || Math.abs(y) > EDGE) return;
  const group = Number(document.querySelector("[name=group]:checked").value);
  setDots([...dots, { x, y, group }]);
}

map.onpointerdown = (event) => {
  map.setPointerCapture(event.pointerId);
  drawing = true;
  addDot(event);
};
map.onpointermove = (event) => drawing && addDot(event);
map.onpointerup = map.onpointercancel = () => (drawing = false);

// ---------- Buttons ----------

$("train").onclick = () => {
  setTraining(!timer);
  drawNumbers();
};
$("step").onclick = () => {
  setTraining(false);
  trainOneRound();
};
$("reset").onclick = () => startOver(dots);
$("clear").onclick = () => setDots([]);
document.querySelectorAll("[data-shape]").forEach((button) => {
  button.onclick = () => startOver(shapes[button.dataset.shape]());
});

buildNetwork();
startOver(shapes.moons());
new ResizeObserver(draw).observe($("network"));
