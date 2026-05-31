import { useState, useEffect, useRef, useCallback, useMemo } from "react";

/* ════════════════════════════════════════════════════════════════════
   DATA
   ════════════════════════════════════════════════════════════════════ */

const SUBJECTS = [
  {
    id: "dog", label: "Golden Retriever", short: "Dog",
    trueClass: "Golden Retriever", trueConf: 0.942,
    confusions: {
      FGSM: [["Labrador", 0.61], ["Tabby Cat", 0.18], ["Tennis Ball", 0.08], ["Cocker Spaniel", 0.05]],
      PGD: [["Tabby Cat", 0.78], ["Timber Wolf", 0.11], ["Coyote", 0.04], ["Fox", 0.02]],
      DeepFool: [["Labrador", 0.52], ["Cocker Spaniel", 0.21], ["Beagle", 0.09], ["Poodle", 0.06]],
    },
    svg: (
      <svg viewBox="0 0 100 100">
        <path d="M30 55 Q25 35 35 25 Q45 20 55 25 Q70 28 75 45 Q78 55 75 65 L72 75 Q70 80 65 80 L40 80 Q32 80 30 72 Z" fill="currentColor" opacity="0.9" />
        <ellipse cx="42" cy="48" rx="2" ry="3" fill="#F7F1E1" />
        <ellipse cx="62" cy="48" rx="2" ry="3" fill="#F7F1E1" />
        <path d="M50 58 Q47 62 50 64 Q53 62 50 58" fill="#F7F1E1" />
        <path d="M28 30 Q22 25 25 38 Q28 42 32 38" fill="currentColor" opacity="0.9" />
        <path d="M72 30 Q78 25 75 38 Q72 42 68 38" fill="currentColor" opacity="0.9" />
      </svg>
    ),
  },
  {
    id: "stop", label: "Stop Sign", short: "Stop Sign",
    trueClass: "Stop Sign", trueConf: 0.971,
    confusions: {
      FGSM: [["Speed Limit 45", 0.54], ["Yield", 0.22], ["Traffic Light", 0.09], ["Street Sign", 0.05]],
      PGD: [["Speed Limit 45", 0.81], ["Yield", 0.08], ["No Entry", 0.04], ["Billboard", 0.02]],
      DeepFool: [["Yield", 0.48], ["Speed Limit 45", 0.26], ["Street Sign", 0.11], ["Traffic Light", 0.05]],
    },
    svg: (
      <svg viewBox="0 0 100 100">
        <polygon points="35,15 65,15 85,35 85,65 65,85 35,85 15,65 15,35" fill="currentColor" opacity="0.9" />
        <text x="50" y="58" textAnchor="middle" fontSize="17" fontFamily="serif" fontWeight="700" fill="#F7F1E1" letterSpacing="1">STOP</text>
      </svg>
    ),
  },
  {
    id: "panda", label: "Giant Panda", short: "Panda",
    trueClass: "Giant Panda", trueConf: 0.913,
    confusions: {
      FGSM: [["Gibbon", 0.58], ["Skunk", 0.19], ["Macaque", 0.08], ["Lemur", 0.04]],
      PGD: [["Gibbon", 0.74], ["Sloth Bear", 0.12], ["Skunk", 0.05], ["Badger", 0.03]],
      DeepFool: [["Red Panda", 0.41], ["Sloth Bear", 0.28], ["Lemur", 0.13], ["Raccoon", 0.07]],
    },
    svg: (
      <svg viewBox="0 0 100 100">
        <circle cx="50" cy="52" r="30" fill="currentColor" opacity="0.9" />
        <circle cx="28" cy="32" r="10" fill="currentColor" opacity="0.9" />
        <circle cx="72" cy="32" r="10" fill="currentColor" opacity="0.9" />
        <ellipse cx="40" cy="48" rx="6" ry="8" fill="#F7F1E1" />
        <ellipse cx="60" cy="48" rx="6" ry="8" fill="#F7F1E1" />
        <circle cx="40" cy="49" r="2" fill="currentColor" />
        <circle cx="60" cy="49" r="2" fill="currentColor" />
        <ellipse cx="50" cy="62" rx="2.5" ry="2" fill="#F7F1E1" />
      </svg>
    ),
  },
  {
    id: "jet", label: "Military Aircraft", short: "Aircraft",
    trueClass: "Military Aircraft", trueConf: 0.961,
    confusions: {
      FGSM: [["Airliner", 0.49], ["Drone", 0.24], ["Space Shuttle", 0.11], ["Hang Glider", 0.06]],
      PGD: [["Airliner", 0.83], ["Kite", 0.06], ["Drone", 0.04], ["Projectile", 0.02]],
      DeepFool: [["Airliner", 0.55], ["Warplane", 0.18], ["Drone", 0.09], ["Missile", 0.05]],
    },
    svg: (
      <svg viewBox="0 0 100 100">
        <path d="M15 50 L40 47 L48 30 L52 30 L55 47 L82 47 L88 52 L82 53 L55 53 L52 70 L48 70 L40 53 L15 50 Z" fill="currentColor" opacity="0.9" />
        <path d="M48 30 L46 18 L50 17 L52 30 Z" fill="currentColor" opacity="0.9" />
      </svg>
    ),
  },
];

const ATTACKS = [
  { id: "FGSM", label: "FGSM", desc: "Fast Gradient Sign Method. Single-step attack — perturbs every pixel by ε along the sign of the loss gradient. Cheap and crude.", iters: 1, steepness: 14 },
  { id: "PGD", label: "PGD", desc: "Projected Gradient Descent. Iterative refinement of FGSM — projects back into the ε-ball every step. The gold standard for white-box attacks.", iters: 20, steepness: 22 },
  { id: "DeepFool", label: "DeepFool", desc: "Minimal-perturbation attack. Finds the closest decision boundary and pushes the input just past it. Produces tiny, surgical δ.", iters: 12, steepness: 18 },
];

const MODELS = [
  { id: "ResNet-50", label: "ResNet-50", robustnessMult: 1.0 },
  { id: "MobileNet-v2", label: "MobileNet-v2", robustnessMult: 1.15 },
  { id: "VGG-16", label: "VGG-16", robustnessMult: 0.92 },
];

const DEFENSES = [
  { id: "none", label: "None", reduction: 0, note: "No protection — model takes the raw adversarial input." },
  { id: "jpeg", label: "JPEG Compression", reduction: 0.45, note: "Quantizing pixels into JPEG blocks destroys fine-grained perturbation patterns." },
  { id: "blur", label: "Gaussian Blur", reduction: 0.55, note: "Low-pass filter — smooths out the high-frequency noise typical of FGSM/PGD." },
  { id: "smooth", label: "Randomized Smoothing", reduction: 0.62, note: "Average predictions over many noisy copies of the input. Comes with certified robustness guarantees." },
];

const EPSILON_PRESETS = [
  { label: "8/255", value: 8 / 255, note: "Goodfellow" },
  { label: "16/255", value: 16 / 255, note: "Common" },
  { label: "32/255", value: 32 / 255, note: "Visible" },
];

const DOCS = {
  "Attacks": {
    icon: "⚔",
    children: {
      "Evasion (inference-time)": {
        children: {
          "FGSM — Fast Gradient Sign": { leaf: true, body: "One-shot attack from Goodfellow et al. (2014). Computes ∇ₓ L(θ, x, y) once, then takes a step of size ε in the direction of its sign. Cheap, fast, but easy to defeat." },
          "PGD — Projected Gradient Descent": { leaf: true, body: "Madry et al. (2017). Treats FGSM as a single step of an iterative optimisation, projecting back into the ε-ball after each step. The de-facto benchmark for adversarial robustness." },
          "C&W — Carlini–Wagner": { leaf: true, body: "Formulates the attack as a constrained optimisation problem — minimise ||δ|| subject to f(x + δ) ≠ y. Produces the smallest, most surgical perturbations, breaks most defences." },
          "DeepFool": { leaf: true, body: "Moosavi-Dezfooli et al. (2016). Linearises the classifier locally and steps toward the nearest decision boundary. Excellent for measuring how robust a model actually is." },
        },
      },
      "Poisoning (training-time)": {
        children: {
          "Label Flipping": { leaf: true, body: "Flip a small fraction of training labels. The model learns a corrupted decision surface." },
          "Backdoor / Clean-label": { leaf: true, body: "Inject training samples that look perfectly normal to a human reviewer but contain a hidden trigger pattern. At test time, the trigger activates a targeted misclassification." },
        },
      },
    },
  },
  "Defenses": {
    icon: "🛡",
    children: {
      "Adversarial Training": { leaf: true, body: "Augment the training set with on-the-fly PGD examples. Most effective known defence, but training cost rises 5–10×." },
      "Input Transformations": { leaf: true, body: "JPEG compression, bit-depth reduction, randomized resizing — corrupt the perturbation before it reaches the model." },
      "Gradient Masking": { leaf: true, body: "Obscure the model's gradients (saturated activations, defensive distillation). Beaten by BPDA and transfer attacks — no longer considered safe." },
      "Certified Robustness": { leaf: true, body: "Interval Bound Propagation, Randomized Smoothing — give mathematical guarantees that no perturbation within an Lp ball can flip the output." },
    },
  },
  "Theory": {
    icon: "∑",
    children: {
      "Threat Models": { leaf: true, body: "White-box: attacker has full model access. Black-box: only query access. Gray-box: partial info. The threat model determines which attacks are feasible." },
      "Lp-norm Budgets": { leaf: true, body: "L∞ caps the maximum per-pixel change. L₂ caps total energy. L₀ caps the number of changed pixels. Different norms produce qualitatively different attacks." },
      "Decision Boundaries": { leaf: true, body: "Adversarial vulnerability is geometric — deep networks carve up input space into thin, jagged regions. Tiny shifts cross them; humans don't see the shift." },
    },
  },
};

const GLOSSARY = [
  ["ε (epsilon)", "Perturbation budget. The maximum amount any single pixel is allowed to change under the L∞ threat model."],
  ["δ (delta)", "The perturbation itself — the noise tensor added to the clean input. Often called the 'adversarial noise.'"],
  ["x_adv", "The adversarial example. x_adv = x + δ. Indistinguishable from x to a human eye when ε is small."],
  ["Loss gradient ∇ₓL", "The direction in input space that most increases the model's loss. Every attack uses this signal — either directly or through approximations."],
  ["Transferability", "Adversarial examples crafted for one model often fool others — even with different architectures and training data."],
  ["Robust accuracy", "Accuracy measured under attack. Always lower than clean accuracy. The gap is the cost of insecurity."],
];

const PAPER = {
  title: "Adversarial Machine Learning: Attacks, Defenses, and Open Challenges",
  author: "Jha, P. K.",
  year: 2025,
  arxiv: "2502.05637",
  url: "https://arxiv.org/abs/2502.05637",
};

/* ════════════════════════════════════════════════════════════════════
   HELPERS & THEME
   ════════════════════════════════════════════════════════════════════ */

function srand(seed) {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => { s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; };
}

const C = {
  bg: "#EDE6D6",
  surfaceUp: "#F7F1E1",
  surfaceMid: "#F0E9D8",
  surfaceDown: "#E2DAC6",
  ink: "#1F1D1A",
  inkSoft: "#3A3733",
  muted: "#6B6760",
  faint: "#A8A39A",
  whisper: "#C7BFA9",
  coral: "#B05730",
  moss: "#5D7A4A",
  highlight: "rgba(255, 252, 240, 0.9)",
  shadow: "rgba(120, 85, 40, 0.14)",
  shadowDeep: "rgba(80, 55, 20, 0.18)",
};

const CLAY = {
  raised: `-5px -5px 12px ${C.highlight}, 5px 5px 16px ${C.shadow}`,
  raisedSmall: `-3px -3px 8px ${C.highlight}, 3px 3px 10px ${C.shadow}`,
  raisedBig: `-8px -8px 20px ${C.highlight}, 8px 8px 24px ${C.shadowDeep}`,
  inset: `inset -3px -3px 7px ${C.highlight}, inset 3px 3px 7px ${C.shadow}`,
  insetDeep: `inset -4px -4px 10px ${C.highlight}, inset 5px 5px 12px ${C.shadowDeep}`,
};

/* ════════════════════════════════════════════════════════════════════
   PERTURBATION CANVAS — supports adversarial & random modes
   ════════════════════════════════════════════════════════════════════ */

function PerturbationCanvas({ epsilon, attack, defense, seed, active, random = false }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = 96, h = 96;
    canvas.width = w; canvas.height = h;
    const rand = srand(seed);
    const eps = active ? epsilon : 0;
    const damp = 1 - (DEFENSES.find(d => d.id === defense)?.reduction || 0);
    const mag = eps * 900 * damp;

    const img = ctx.createImageData(w, h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        let v;
        if (random) {
          // Gaussian-ish via Box-Muller approximation
          const u1 = rand(), u2 = rand();
          v = Math.sqrt(-2 * Math.log(u1 + 0.001)) * Math.cos(2 * Math.PI * u2) * mag * 0.5;
        } else if (attack === "FGSM") {
          v = (Math.sin(x * 1.7 + y * 1.3 + seed) > 0 ? 1 : -1) * mag;
        } else if (attack === "PGD") {
          v = (Math.sin(x * 0.3 + seed) * Math.cos(y * 0.4 - seed * 0.7) +
               Math.sin(x * 0.8 + y * 0.6) * 0.45) * mag * 1.1;
        } else {
          const edge = Math.exp(-Math.pow((x - 48) / 28, 2)) * Math.exp(-Math.pow((y - 48) / 28, 2));
          v = (rand() - 0.5) * mag * 1.6 * (1 - edge * 0.65);
        }
        v += (rand() - 0.5) * 4;
        const c = Math.max(0, Math.min(255, 240 + v));
        img.data[i] = c;
        img.data[i + 1] = c - 3;
        img.data[i + 2] = c - 12;
        img.data[i + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [epsilon, attack, defense, seed, active, random]);

  return <canvas ref={canvasRef} style={{ width: "100%", height: "100%", borderRadius: 14, display: "block" }} />;
}

/* ════════════════════════════════════════════════════════════════════
   3D ISOMETRIC PROCESS DIAGRAM
   ════════════════════════════════════════════════════════════════════ */

function IsoBox({ x, y, w, h, d, label, sub, accent }) {
  const dx = d * 0.6, dy = d * 0.4;
  const top = `${x},${y} ${x + w},${y} ${x + w + dx},${y - dy} ${x + dx},${y - dy}`;
  const side = `${x + w},${y} ${x + w},${y + h} ${x + w + dx},${y + h - dy} ${x + w + dx},${y - dy}`;
  const front = `${x},${y} ${x + w},${y} ${x + w},${y + h} ${x},${y + h}`;
  const color = accent || C.surfaceUp;
  const darker = accent ? "#9C4A29" : C.surfaceDown;
  return (
    <g>
      <polygon points={front} fill={color} stroke={C.inkSoft} strokeWidth="0.8" />
      <polygon points={top} fill={C.surfaceUp} stroke={C.inkSoft} strokeWidth="0.8" opacity={accent ? 0.6 : 1} />
      <polygon points={side} fill={darker} stroke={C.inkSoft} strokeWidth="0.8" />
      <text x={x + w / 2} y={y + h / 2 - 2} textAnchor="middle" fontSize="9" fill={accent ? "#F7F1E1" : C.ink} fontFamily="Geist, sans-serif" fontWeight="500">{label}</text>
      {sub && <text x={x + w / 2} y={y + h / 2 + 9} textAnchor="middle" fontSize="6.5" fill={accent ? "#F7F1E133" : C.muted} fontFamily="Geist Mono, monospace" letterSpacing="0.5">{sub}</text>}
    </g>
  );
}

function ProcessDiagram() {
  return (
    <svg viewBox="0 0 360 200" style={{ width: "100%", height: "auto", display: "block" }}>
      <defs>
        <marker id="arrow1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M0,0 L10,5 L0,10 z" fill={C.inkSoft} />
        </marker>
      </defs>
      <IsoBox x={20} y={45} w={80} h={36} d={10} label="Input  x" sub="image" />
      <path d="M108 63 L135 63" stroke={C.inkSoft} strokeWidth="1.2" markerEnd="url(#arrow1)" />
      <IsoBox x={140} y={45} w={90} h={36} d={10} label="Model fθ" sub="ResNet, VGG..." />
      <path d="M238 63 L265 63" stroke={C.inkSoft} strokeWidth="1.2" markerEnd="url(#arrow1)" />
      <IsoBox x={270} y={45} w={70} h={36} d={10} label="Loss L" sub="L(fθ(x), y)" />
      <path d="M305 85 L305 105 L300 105 L300 124" stroke={C.inkSoft} strokeWidth="1.2" markerEnd="url(#arrow1)" fill="none" />
      <IsoBox x={235} y={132} w={100} h={36} d={10} label="∇ₓ L" sub="loss gradient" />
      <path d="M232 150 L213 150" stroke={C.inkSoft} strokeWidth="1.2" markerEnd="url(#arrow1)" />
      <IsoBox x={115} y={132} w={92} h={36} d={10} label="δ = ε·sign(∇)" sub="perturbation" />
      <path d="M112 150 L93 150" stroke={C.inkSoft} strokeWidth="1.2" markerEnd="url(#arrow1)" />
      <IsoBox x={15} y={132} w={92} h={36} d={10} label="x + δ" sub="adversarial" accent={C.coral} />
    </svg>
  );
}

/* ════════════════════════════════════════════════════════════════════
   ATTACK TAXONOMY TREE — overlaps fixed, viewBox widened
   ════════════════════════════════════════════════════════════════════ */

function TaxonomyTree() {
  const Node = ({ x, y, w, h, label, sub, highlight }) => (
    <g>
      <rect x={x} y={y} width={w} height={h} rx="8" fill={highlight ? C.ink : C.surfaceUp} stroke={C.inkSoft} strokeWidth="0.6" filter="url(#nodeShadow)" />
      <text x={x + w / 2} y={y + h / 2 - 1} textAnchor="middle" fontSize="9" fill={highlight ? C.surfaceUp : C.ink} fontFamily="Geist, sans-serif" fontWeight="500">{label}</text>
      {sub && <text x={x + w / 2} y={y + h / 2 + 9} textAnchor="middle" fontSize="6.2" fill={highlight ? C.whisper : C.muted} fontFamily="Geist Mono, monospace" letterSpacing="0.3">{sub}</text>}
    </g>
  );
  const Edge = ({ x1, y1, x2, y2 }) => {
    const my = (y1 + y2) / 2;
    return <path d={`M${x1} ${y1} L${x1} ${my} L${x2} ${my} L${x2} ${y2}`} stroke={C.whisper} strokeWidth="1" fill="none" />;
  };

  return (
    <svg viewBox="0 0 400 240" style={{ width: "100%", height: "auto", display: "block" }}>
      <defs>
        <filter id="nodeShadow" x="-20%" y="-20%" width="140%" height="140%">
          <feGaussianBlur in="SourceAlpha" stdDeviation="1.2" />
          <feOffset dx="1" dy="1.5" result="offsetblur" />
          <feFlood floodColor={C.shadow} />
          <feComposite in2="offsetblur" operator="in" />
          <feMerge><feMergeNode /><feMergeNode in="SourceGraphic" /></feMerge>
        </filter>
      </defs>
      {/* Root */}
      <Node x={140} y={10} w={120} h={32} label="Adversarial ML" highlight />
      {/* L2 */}
      <Edge x1={200} y1={42} x2={105} y2={68} />
      <Edge x1={200} y1={42} x2={295} y2={68} />
      <Node x={60} y={68} w={90} h={28} label="Attacks" />
      <Node x={250} y={68} w={90} h={28} label="Defenses" />
      {/* L3 - attacks */}
      <Edge x1={105} y1={96} x2={52} y2={118} />
      <Edge x1={105} y1={96} x2={140} y2={118} />
      <Node x={15} y={118} w={75} h={26} label="Evasion" sub="inference" />
      <Node x={100} y={118} w={80} h={26} label="Poisoning" sub="training" />
      {/* L3 - defenses */}
      <Edge x1={295} y1={96} x2={260} y2={118} />
      <Edge x1={295} y1={96} x2={347} y2={118} />
      <Node x={220} y={118} w={80} h={26} label="Empirical" sub="adv. train" />
      <Node x={310} y={118} w={75} h={26} label="Certified" sub="provable" />
      {/* L4 - evasion */}
      <Edge x1={52} y1={144} x2={24} y2={170} />
      <Edge x1={52} y1={144} x2={59} y2={170} />
      <Edge x1={52} y1={144} x2={87} y2={170} />
      <Node x={8} y={170} w={32} h={22} label="FGSM" />
      <Node x={45} y={170} w={28} h={22} label="PGD" />
      <Node x={75} y={170} w={24} h={22} label="C&W" />
      {/* L4 - poisoning */}
      <Edge x1={140} y1={144} x2={133} y2={170} />
      <Edge x1={140} y1={144} x2={181} y2={170} />
      <Node x={108} y={170} w={50} h={22} label="Backdoor" />
      <Node x={163} y={170} w={36} h={22} label="Flip" />
      {/* L4 - empirical */}
      <Edge x1={260} y1={144} x2={239} y2={170} />
      <Edge x1={260} y1={144} x2={287} y2={170} />
      <Node x={215} y={170} w={48} h={22} label="PGD-AT" />
      <Node x={268} y={170} w={38} h={22} label="JPEG" />
      {/* L4 - certified */}
      <Edge x1={347} y1={144} x2={335} y2={170} />
      <Edge x1={347} y1={144} x2={374} y2={170} />
      <Node x={319} y={170} w={32} h={22} label="IBP" />
      <Node x={355} y={170} w={38} h={22} label="Smooth" />
      {/* DeepFool below FGSM/PGD/C&W */}
      <Edge x1={52} y1={192} x2={52} y2={210} />
      <Node x={28} y={210} w={48} h={22} label="DeepFool" />
    </svg>
  );
}

/* ════════════════════════════════════════════════════════════════════
   3D LOSS LANDSCAPE
   ════════════════════════════════════════════════════════════════════ */

function LossLandscape({ attack, epsilon }) {
  const W = 360, H = 220;
  const cx = W / 2, cy = H / 2 + 12;
  const cellSize = 18;
  const grid = 9;

  const cells = useMemo(() => {
    const out = [];
    for (let gy = 0; gy < grid; gy++) {
      for (let gx = 0; gx < grid; gx++) {
        const fx = gx - grid / 2 + 0.5;
        const fy = gy - grid / 2 + 0.5;
        const r = Math.sqrt(fx * fx + fy * fy);
        const h = 26 * Math.exp(-r * 0.45) - 12 + Math.sin(fx * 0.8) * 4 + Math.cos(fy * 0.7) * 4;
        const px = cx + (fx - fy) * cellSize * 0.85;
        const py = cy + (fx + fy) * cellSize * 0.42 - h;
        out.push({ gx, gy, h, px, py, fx, fy });
      }
    }
    return out;
  }, []);

  const xOrig = cells.find(c => c.gx === 4 && c.gy === 4);
  const advOffset = (attack === "PGD" ? 3.2 : attack === "FGSM" ? 2.2 : 2.6) * epsilon * 30;
  const advGx = Math.min(grid - 1, Math.max(0, 4 + Math.round(advOffset)));
  const advGy = Math.min(grid - 1, Math.max(0, 4 - Math.round(advOffset * 0.6)));
  const xAdv = cells.find(c => c.gx === advGx && c.gy === advGy) || xOrig;
  const sameSpot = xOrig && xAdv && xOrig.gx === xAdv.gx && xOrig.gy === xAdv.gy;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }}>
      {cells
        .filter(c => c.gx < grid - 1 && c.gy < grid - 1)
        .sort((a, b) => (a.gx + a.gy) - (b.gx + b.gy))
        .map((c, i) => {
          const c2 = cells.find(cc => cc.gx === c.gx + 1 && cc.gy === c.gy);
          const c3 = cells.find(cc => cc.gx === c.gx + 1 && cc.gy === c.gy + 1);
          const c4 = cells.find(cc => cc.gx === c.gx && cc.gy === c.gy + 1);
          const avgH = (c.h + c2.h + c3.h + c4.h) / 4;
          const shade = Math.max(0, Math.min(1, (avgH + 12) / 38));
          const r = 240 - shade * 80;
          const g = 230 - shade * 100;
          const b = 210 - shade * 130;
          return (
            <polygon key={i}
              points={`${c.px},${c.py} ${c2.px},${c2.py} ${c3.px},${c3.py} ${c4.px},${c4.py}`}
              fill={`rgb(${r}, ${g}, ${b})`} stroke={C.muted} strokeWidth="0.4" opacity="0.92" />
          );
        })}
      {!sameSpot && xOrig && xAdv && (
        <path d={`M${xOrig.px} ${xOrig.py - 2} Q${(xOrig.px + xAdv.px) / 2} ${Math.min(xOrig.py, xAdv.py) - 18} ${xAdv.px} ${xAdv.py - 2}`}
          stroke={C.coral} strokeWidth="1.6" fill="none" strokeDasharray="3 2" />
      )}
      {xOrig && (
        <g>
          <circle cx={xOrig.px} cy={xOrig.py} r="5" fill={C.surfaceUp} stroke={C.ink} strokeWidth="1.5" />
          <text x={xOrig.px} y={xOrig.py + 18} textAnchor="middle" fontSize="9" fontFamily="Geist Mono, monospace" fill={C.ink}>x</text>
        </g>
      )}
      {xAdv && !sameSpot && (
        <g>
          <circle cx={xAdv.px} cy={xAdv.py} r="5.5" fill={C.coral} stroke={C.ink} strokeWidth="1.2" />
          <text x={xAdv.px} y={xAdv.py - 10} textAnchor="middle" fontSize="9" fontFamily="Geist Mono, monospace" fill={C.coral} fontWeight="600">x_adv</text>
        </g>
      )}
      <text x={12} y={18} fontSize="9" fontFamily="Geist Mono, monospace" fill={C.muted} letterSpacing="0.5">LOSS SURFACE L(θ, ·, y)</text>
      <text x={W - 12} y={18} textAnchor="end" fontSize="9" fontFamily="Geist Mono, monospace" fill={C.muted}>iso-projection</text>
    </svg>
  );
}

/* ════════════════════════════════════════════════════════════════════
   ROBUSTNESS CURVE
   ════════════════════════════════════════════════════════════════════ */

function RobustnessCurve({ attack, defense, currentEps, modelMult }) {
  const W = 340, H = 150, PAD = 32;
  const damp = 1 - (DEFENSES.find(d => d.id === defense)?.reduction || 0);
  const steep = ATTACKS.find(a => a.id === attack).steepness / modelMult;
  const points = useMemo(() => {
    const pts = [];
    for (let i = 0; i <= 32; i++) {
      const e = (i / 32) * 0.15;
      const acc = 0.95 * Math.exp(-e * steep * damp) + 0.04;
      pts.push([e, acc]);
    }
    return pts;
  }, [steep, damp]);

  const xs = e => PAD + (e / 0.15) * (W - PAD - 16);
  const ys = a => H - PAD - a * (H - PAD - 18);
  const path = points.map((p, i) => `${i === 0 ? "M" : "L"} ${xs(p[0]).toFixed(1)} ${ys(p[1]).toFixed(1)}`).join(" ");
  const area = `${path} L ${xs(0.15)} ${H - PAD} L ${PAD} ${H - PAD} Z`;
  const currAcc = 0.95 * Math.exp(-currentEps * steep * damp) + 0.04;
  const cx = xs(currentEps), cy = ys(currAcc);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }}>
      <defs>
        <linearGradient id="curveFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={C.coral} stopOpacity="0.18" />
          <stop offset="100%" stopColor={C.coral} stopOpacity="0" />
        </linearGradient>
      </defs>
      {[0.25, 0.5, 0.75, 1].map(v => (
        <line key={v} x1={PAD} y1={ys(v)} x2={W - 14} y2={ys(v)} stroke={C.whisper} strokeWidth="0.5" strokeDasharray="2 3" />
      ))}
      <text x={PAD - 6} y={ys(1) + 3} textAnchor="end" fontSize="9" fill={C.muted} fontFamily="Geist Mono, monospace">1.0</text>
      <text x={PAD - 6} y={ys(0.5) + 3} textAnchor="end" fontSize="9" fill={C.muted} fontFamily="Geist Mono, monospace">0.5</text>
      <text x={PAD - 6} y={ys(0) + 3} textAnchor="end" fontSize="9" fill={C.muted} fontFamily="Geist Mono, monospace">0.0</text>
      <text x={PAD} y={H - 10} fontSize="9" fill={C.muted} fontFamily="Geist Mono, monospace">ε=0</text>
      <text x={W - 16} y={H - 10} textAnchor="end" fontSize="9" fill={C.muted} fontFamily="Geist Mono, monospace">ε=0.15</text>
      <text x={6} y={20} fontSize="9" fill={C.muted} fontFamily="Geist Mono, monospace">accuracy</text>
      <path d={area} fill="url(#curveFill)" />
      <path d={path} stroke={C.coral} strokeWidth="1.8" fill="none" strokeLinejoin="round" />
      <line x1={cx} y1={PAD - 8} x2={cx} y2={H - PAD} stroke={C.ink} strokeWidth="0.6" strokeDasharray="2 2" opacity="0.4" />
      <circle cx={cx} cy={cy} r="5" fill={C.surfaceUp} stroke={C.ink} strokeWidth="1.4" />
      <text x={cx} y={PAD - 11} textAnchor="middle" fontSize="10" fill={C.ink} fontFamily="Geist Mono, monospace" fontWeight="500">{(currAcc * 100).toFixed(0)}%</text>
    </svg>
  );
}

/* ════════════════════════════════════════════════════════════════════
   MULTI-ATTACK COMPARISON
   ════════════════════════════════════════════════════════════════════ */

function MultiAttackComparison({ epsilon, defense, modelMult }) {
  const damp = 1 - (DEFENSES.find(d => d.id === defense)?.reduction || 0);
  const bars = ATTACKS.map(a => {
    const steep = a.steepness / modelMult;
    const success = 1 - (0.95 * Math.exp(-epsilon * steep * damp) + 0.04);
    return { id: a.id, label: a.label, success: Math.max(0.02, success) };
  });
  const maxSuccess = Math.max(...bars.map(b => b.success));

  return (
    <div>
      {bars.map(b => {
        const isMax = b.success === maxSuccess && maxSuccess > 0.3;
        return (
          <div key={b.id} style={{ marginBottom: 14 }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
              <span style={{ fontSize: 12, color: C.ink, fontWeight: 500, letterSpacing: -0.1 }}>{b.label}</span>
              <span style={{ fontSize: 11, color: C.muted, fontFamily: "Geist Mono, monospace", fontVariantNumeric: "tabular-nums" }}>
                {(b.success * 100).toFixed(1)}% success
              </span>
            </div>
            <div style={{ height: 14, background: C.surfaceDown, borderRadius: 8, boxShadow: CLAY.inset, overflow: "hidden", position: "relative" }}>
              <div style={{
                height: "100%", width: `${b.success * 100}%`,
                background: isMax ? `linear-gradient(180deg, #C4632F, ${C.coral})` : `linear-gradient(180deg, ${C.muted}, ${C.inkSoft})`,
                borderRadius: 8,
                boxShadow: isMax ? `inset 0 1px 1px rgba(255,200,160,0.4), inset 0 -1px 2px rgba(80,30,10,0.3)` : `inset 0 1px 1px rgba(255,250,235,0.3), inset 0 -1px 2px rgba(0,0,0,0.2)`,
                transition: "width 0.6s cubic-bezier(0.22, 1, 0.36, 1)",
              }} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

/* ════════════════════════════════════════════════════════════════════
   TRANSFERABILITY PANEL — same attack, different models
   ════════════════════════════════════════════════════════════════════ */

function TransferabilityPanel({ attack, epsilon, defense, sourceModel }) {
  const damp = 1 - (DEFENSES.find(d => d.id === defense)?.reduction || 0);
  const baseSteep = ATTACKS.find(a => a.id === attack).steepness;
  const rows = MODELS.map(m => {
    const isSource = m.id === sourceModel;
    const steep = baseSteep / m.robustnessMult;
    // Transferability: on non-source models, the attack is less effective
    const transferDamp = isSource ? 1 : 0.65;
    const successRate = (1 - (0.95 * Math.exp(-epsilon * steep * damp * transferDamp) + 0.04));
    return { id: m.id, label: m.label, isSource, successRate: Math.max(0.02, successRate) };
  });

  return (
    <div>
      {rows.map(r => (
        <div key={r.id} style={{ marginBottom: 12 }}>
          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5, alignItems: "baseline" }}>
            <span style={{ fontSize: 12, color: C.ink, fontWeight: r.isSource ? 500 : 400, letterSpacing: -0.1 }}>
              {r.label}{r.isSource && <span style={{ marginLeft: 6, fontSize: 9, color: C.coral, fontFamily: "Geist Mono, monospace", letterSpacing: 1, textTransform: "uppercase" }}>SOURCE</span>}
            </span>
            <span style={{ fontSize: 11, color: C.muted, fontFamily: "Geist Mono, monospace", fontVariantNumeric: "tabular-nums" }}>
              {(r.successRate * 100).toFixed(1)}%
            </span>
          </div>
          <div style={{ height: 10, background: C.surfaceDown, borderRadius: 6, boxShadow: CLAY.inset, overflow: "hidden" }}>
            <div style={{
              height: "100%", width: `${r.successRate * 100}%`,
              background: r.isSource ? `linear-gradient(180deg, #C4632F, ${C.coral})` : `linear-gradient(180deg, ${C.faint}, ${C.muted})`,
              borderRadius: 6,
              transition: "width 0.6s cubic-bezier(0.22, 1, 0.36, 1)",
            }} />
          </div>
        </div>
      ))}
    </div>
  );
}

/* ════════════════════════════════════════════════════════════════════
   UI PRIMITIVES
   ════════════════════════════════════════════════════════════════════ */

function ClayCard({ children, style, recessed }) {
  return (
    <div style={{
      background: recessed ? C.surfaceMid : C.surfaceUp,
      borderRadius: 22, padding: 18,
      boxShadow: recessed ? CLAY.inset : CLAY.raised,
      ...style,
    }}>{children}</div>
  );
}

function SectionLabel({ children, hint }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 12, padding: "0 4px" }}>
      <span style={{ fontSize: 11, color: C.muted, letterSpacing: 1.8, textTransform: "uppercase", fontFamily: "Geist, sans-serif", fontWeight: 500 }}>{children}</span>
      {hint && <span style={{ fontSize: 11, color: C.faint, fontFamily: "Geist Mono, monospace" }}>{hint}</span>}
    </div>
  );
}

function PuffySegmented({ options, value, onChange, getLabel = o => o }) {
  return (
    <div style={{ display: "flex", background: C.surfaceDown, borderRadius: 16, padding: 5, gap: 3, boxShadow: CLAY.inset }}>
      {options.map(o => {
        const v = typeof o === "string" ? o : o.id;
        const active = value === v;
        return (
          <button key={v} onClick={() => onChange(v)} style={{
            flex: 1, padding: "10px 8px", borderRadius: 12, border: "none",
            background: active ? C.surfaceUp : "transparent",
            color: active ? C.ink : C.muted,
            fontSize: 12, fontWeight: active ? 500 : 400, fontFamily: "Geist, sans-serif",
            cursor: "pointer", transition: "all 0.25s",
            boxShadow: active ? CLAY.raisedSmall : "none", letterSpacing: -0.1,
          }}>{getLabel(o)}</button>
        );
      })}
    </div>
  );
}

function ConfRow({ label, value, leading, delay }) {
  const [v, setV] = useState(0);
  useEffect(() => { const t = setTimeout(() => setV(value), 60 + delay * 80); return () => clearTimeout(t); }, [value, delay]);
  return (
    <div style={{ marginBottom: 11 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5 }}>
        <span style={{ fontSize: 12, color: leading ? C.ink : C.muted, fontWeight: leading ? 500 : 400, letterSpacing: -0.1 }}>{label}</span>
        <span style={{ fontSize: 11, color: leading ? C.ink : C.faint, fontFamily: "Geist Mono, monospace", fontVariantNumeric: "tabular-nums" }}>{(v * 100).toFixed(1)}%</span>
      </div>
      <div style={{ height: 7, background: C.surfaceDown, borderRadius: 4, boxShadow: CLAY.inset, overflow: "hidden" }}>
        <div style={{
          height: "100%", width: `${v * 100}%`,
          background: leading ? `linear-gradient(180deg, ${C.inkSoft}, ${C.ink})` : `linear-gradient(180deg, ${C.whisper}, ${C.muted})`,
          borderRadius: 4,
          boxShadow: leading ? `inset 0 1px 1px rgba(255,250,235,0.15), inset 0 -1px 2px rgba(0,0,0,0.25)` : `inset 0 1px 1px rgba(255,250,235,0.4), inset 0 -1px 1px rgba(120,85,40,0.15)`,
          transition: "width 0.7s cubic-bezier(0.22, 1, 0.36, 1)",
        }} />
      </div>
    </div>
  );
}

/* ════════════════════════════════════════════════════════════════════
   DOCS FILE-TREE
   ════════════════════════════════════════════════════════════════════ */

function DocTree() {
  const [open, setOpen] = useState({ "Attacks": true, "Defenses": false, "Theory": false });
  const [openLeaf, setOpenLeaf] = useState(null);
  const [openSub, setOpenSub] = useState({ "Evasion (inference-time)": true });

  const renderLeaf = (name, node, depth, parentKey) => {
    const fullKey = `${parentKey}/${name}`;
    const isOpen = openLeaf === fullKey;
    return (
      <div key={fullKey} style={{ marginLeft: depth * 18 }}>
        <button onClick={() => setOpenLeaf(isOpen ? null : fullKey)} style={{
          width: "100%", textAlign: "left",
          background: isOpen ? C.surfaceMid : "transparent",
          border: "none", padding: "8px 10px", borderRadius: 8, cursor: "pointer",
          fontFamily: "Geist Mono, monospace", fontSize: 12, color: C.inkSoft,
          letterSpacing: -0.1, boxShadow: isOpen ? CLAY.inset : "none", transition: "all 0.18s",
        }}>
          <span style={{ color: C.faint, marginRight: 6 }}>{depth === 1 ? "├──" : depth === 2 ? "│   ├──" : "│   │   ├──"}</span>
          <span style={{ color: C.muted, marginRight: 4 }}>📄</span>{name}
        </button>
        {isOpen && (
          <div style={{
            margin: "4px 0 8px 30px", padding: "12px 14px",
            background: C.surfaceUp, borderRadius: 12, boxShadow: CLAY.raisedSmall,
            fontSize: 12, lineHeight: 1.6, color: C.inkSoft, letterSpacing: -0.05, fontFamily: "Geist, sans-serif",
          }}>{node.body}</div>
        )}
      </div>
    );
  };

  return (
    <div style={{ fontFamily: "Geist Mono, monospace", fontSize: 13, color: C.inkSoft }} id="docs">
      <div style={{ padding: "8px 10px", color: C.ink, fontWeight: 500, letterSpacing: -0.1 }}>
        <span style={{ color: C.muted, marginRight: 4 }}>📁</span>Adversarial Machine Learning
      </div>
      {Object.entries(DOCS).map(([cat, catNode]) => (
        <div key={cat}>
          <button onClick={() => setOpen({ ...open, [cat]: !open[cat] })} style={{
            width: "100%", textAlign: "left", background: "transparent", border: "none",
            padding: "8px 10px", marginLeft: 18, borderRadius: 8, cursor: "pointer",
            fontFamily: "Geist Mono, monospace", fontSize: 12, color: C.inkSoft,
            fontWeight: 500, letterSpacing: -0.1,
          }}>
            <span style={{ color: C.faint, marginRight: 6 }}>├──</span>
            <span style={{ color: C.muted, marginRight: 4 }}>{open[cat] ? "📂" : "📁"}</span>{cat}
          </button>
          {open[cat] && Object.entries(catNode.children).map(([sub, subNode]) => {
            if (subNode.leaf) return renderLeaf(sub, subNode, 2, cat);
            return (
              <div key={sub}>
                <button onClick={() => setOpenSub({ ...openSub, [sub]: !openSub[sub] })} style={{
                  width: "100%", textAlign: "left", background: "transparent", border: "none",
                  padding: "7px 10px", marginLeft: 36, borderRadius: 8, cursor: "pointer",
                  fontFamily: "Geist Mono, monospace", fontSize: 12, color: C.inkSoft, letterSpacing: -0.1,
                }}>
                  <span style={{ color: C.faint, marginRight: 6 }}>│   ├──</span>
                  <span style={{ color: C.muted, marginRight: 4 }}>{openSub[sub] ? "📂" : "📁"}</span>{sub}
                </button>
                {openSub[sub] && Object.entries(subNode.children).map(([leaf, leafNode]) => renderLeaf(leaf, leafNode, 3, sub))}
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}

/* ════════════════════════════════════════════════════════════════════
   MAIN COMPONENT
   ════════════════════════════════════════════════════════════════════ */

export default function Playground() {
  const [subjectId, setSubjectId] = useState("stop");
  const [customImage, setCustomImage] = useState(null);
  const [attackId, setAttackId] = useState("PGD");
  const [model, setModel] = useState("ResNet-50");
  const [epsilon, setEpsilon] = useState(0.04);
  const [epsInputStr, setEpsInputStr] = useState("0.040");
  const [defenseId, setDefenseId] = useState("none");
  const [running, setRunning] = useState(false);
  const [done, setDone] = useState(false);
  const [iter, setIter] = useState(0);
  const [showRandom, setShowRandom] = useState(false);
  const [openSection, setOpenSection] = useState({ defense: false });
  const fileInputRef = useRef(null);

  // Build subject list with custom slot
  const customSubject = customImage ? {
    id: "custom", label: "Custom Upload", short: "Yours",
    trueClass: "User Image", trueConf: 0.89,
    imageURL: customImage,
    confusions: {
      FGSM: [["Class #248", 0.52], ["Class #173", 0.21], ["Class #91", 0.09], ["Class #437", 0.05]],
      PGD: [["Class #248", 0.76], ["Class #173", 0.12], ["Class #91", 0.04], ["Class #437", 0.02]],
      DeepFool: [["Class #91", 0.45], ["Class #248", 0.24], ["Class #173", 0.12], ["Class #437", 0.06]],
    },
  } : null;

  const allSubjects = customSubject ? [...SUBJECTS, customSubject] : SUBJECTS;
  const subject = allSubjects.find(s => s.id === subjectId) || allSubjects[0];
  const attack = ATTACKS.find(a => a.id === attackId);
  const defense = DEFENSES.find(d => d.id === defenseId);
  const modelMeta = MODELS.find(m => m.id === model);
  const modelMult = modelMeta.robustnessMult;

  const damp = 1 - defense.reduction;
  const eps_eff = epsilon * damp;
  const linf = (epsilon * 255).toFixed(1);
  const l2 = (epsilon * Math.sqrt(224 * 224 * 3) * 0.6).toFixed(2);

  const trueConfPost = Math.max(0.02, subject.trueConf - eps_eff * (attack.steepness / modelMult));
  const advConfusions = subject.confusions[attackId].map(([n, c]) => [n, Math.min(0.95, c * Math.min(1, eps_eff * (attackId === "PGD" ? 15 : 10) * modelMult))]);
  const ranked = done
    ? [[subject.trueClass, trueConfPost], ...advConfusions].sort((a, b) => b[1] - a[1])
    : [[subject.trueClass, subject.trueConf], ...advConfusions.map(([n]) => [n, 0])];
  const top5 = ranked.slice(0, 5);
  const topLabel = top5[0][0];
  const fooled = done && topLabel !== subject.trueClass;

  // Random-noise comparison: random noise barely affects model
  const randomConfPost = Math.max(0.7, subject.trueConf - eps_eff * 1.5);

  const launch = useCallback(() => {
    setRunning(true); setDone(false); setIter(0);
    let i = 0;
    const interval = attackId === "FGSM" ? 320 : 65;
    const timer = setInterval(() => {
      i++; setIter(i);
      if (i >= attack.iters) { clearInterval(timer); setRunning(false); setDone(true); }
    }, interval);
  }, [attack, attackId]);

  useEffect(() => { setDone(false); setRunning(false); setIter(0); }, [subjectId, attackId, model, epsilon, defenseId]);
  useEffect(() => { setEpsInputStr(epsilon.toFixed(3)); }, [epsilon]);

  const handleEpsInput = (e) => {
    const raw = e.target.value;
    setEpsInputStr(raw);
    const v = parseFloat(raw);
    if (!isNaN(v)) setEpsilon(Math.max(0.001, Math.min(0.15, v)));
  };
  const handleEpsBlur = () => { setEpsInputStr(epsilon.toFixed(3)); };

  const handleUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      setCustomImage(ev.target.result);
      setSubjectId("custom");
    };
    reader.readAsDataURL(file);
  };

  const handleReset = () => {
    setSubjectId("stop");
    setCustomImage(null);
    setAttackId("PGD");
    setModel("ResNet-50");
    setEpsilon(0.04);
    setDefenseId("none");
    setShowRandom(false);
    setDone(false); setRunning(false); setIter(0);
  };

  const seed = subjectId.charCodeAt(0) + attackId.charCodeAt(0) * 7 + model.charCodeAt(2) * 3;

  const scrollTo = (id) => {
    const el = document.getElementById(id);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
  };

    return (
    <div className="app-container">
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght,SOFT@9..144,300..600,0..100&family=Geist:wght@300;400;500;600;700&family=Geist+Mono:wght@400;500&display=swap');
        * { -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale; box-sizing: border-box; }
        body { background: ${C.bg}; margin: 0; }

        .app-container {
          min-height: 100vh;
          background: ${C.bg};
          color: ${C.ink};
          font-family: 'Geist', -apple-system, sans-serif;
          max-width: 440px;
          margin: 0 auto;
          padding: 26px 18px 80px;
          background-image: radial-gradient(circle at 20% 0%, rgba(255,252,240,0.5), transparent 50%), radial-gradient(circle at 80% 100%, rgba(180,145,90,0.05), transparent 50%);
        }

        @media (min-width: 1024px) {
          .app-container {
            max-width: 1240px;
            padding: 40px 32px 100px;
          }
        }

        .playground-grid {
          display: flex;
          flex-direction: column;
          gap: 24px;
        }

        @media (min-width: 1024px) {
          .playground-grid {
            display: grid;
            grid-template-columns: 1fr 1.15fr;
            gap: 40px;
            align-items: start;
          }
        }

        .grid-column-left,
        .grid-column-right {
          display: flex;
          flex-direction: column;
          gap: 24px;
        }

        .hero-title {
          font-family: 'Fraunces', serif;
          font-variation-settings: 'opsz' 144, 'wght' 380, 'SOFT' 40;
        }
        .hero-title em {
          font-variation-settings: 'opsz' 144, 'wght' 320, 'SOFT' 100;
        }
        .display-serif {
          font-family: 'Fraunces', serif;
          font-variation-settings: 'opsz' 144, 'wght' 400, 'SOFT' 30;
        }
        .display-serif-italic {
          font-family: 'Fraunces', serif;
          font-style: italic;
          font-variation-settings: 'opsz' 144, 'wght' 360, 'SOFT' 60;
        }

        .clay-slider {
          -webkit-appearance: none; appearance: none;
          width: 100%; height: 16px;
          background: linear-gradient(180deg, ${C.surfaceDown}, ${C.whisper});
          border-radius: 10px; outline: none;
          box-shadow: ${CLAY.insetDeep}; margin: 0;
        }
        .clay-slider::-webkit-slider-thumb {
          -webkit-appearance: none; appearance: none;
          width: 34px; height: 34px; border-radius: 50%;
          background: radial-gradient(circle at 30% 25%, #FBF5E6, ${C.surfaceUp} 50%, ${C.surfaceDown});
          cursor: grab; border: 1px solid rgba(120,85,40,0.25);
          box-shadow:
            -3px -3px 6px ${C.highlight}, 4px 4px 10px ${C.shadowDeep},
            inset 1px 1px 2px rgba(255,255,255,0.7), inset -1px -1px 2px rgba(120,85,40,0.18);
        }
        .clay-slider::-webkit-slider-thumb:active { cursor: grabbing; }
        .clay-slider::-moz-range-thumb {
          width: 34px; height: 34px; border-radius: 50%;
          background: ${C.surfaceUp}; cursor: grab; border: 1px solid rgba(120,85,40,0.25);
          box-shadow: -3px -3px 6px ${C.highlight}, 4px 4px 10px ${C.shadowDeep};
        }

        .eps-input {
          width: 100%; text-align: center;
          background: transparent; border: none; outline: none;
          font-family: 'Fraunces', serif;
          font-variation-settings: 'opsz' 144, 'wght' 380, 'SOFT' 20;
          font-size: 52px; line-height: 1; letter-spacing: -2px;
          color: ${C.ink};
          font-variant-numeric: tabular-nums;
          padding: 0; margin: 0;
          -moz-appearance: textfield;
        }
        .eps-input::-webkit-inner-spin-button,
        .eps-input::-webkit-outer-spin-button { -webkit-appearance: none; margin: 0; }
        .eps-input:focus { outline: none; }

        @keyframes fadeUp { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
        @keyframes pulse { 0%,100% { opacity: 0.5; } 50% { opacity: 1; } }
      `}</style>

      <div className="playground-grid">
        <div className="grid-column-left">
          {/* ═══════════ HERO ═══════════ */}
      <header style={{ marginBottom: 36, paddingTop: 12 }}>
        <div style={{
          display: "inline-flex", alignItems: "center", gap: 8,
          padding: "6px 12px", background: C.surfaceUp, borderRadius: 20,
          boxShadow: CLAY.raisedSmall, marginBottom: 22,
          fontSize: 10, letterSpacing: 1.6, color: C.muted,
          fontFamily: "Geist Mono, monospace", textTransform: "uppercase",
        }}>
          <span style={{ width: 6, height: 6, borderRadius: "50%", background: C.coral, boxShadow: `0 0 8px ${C.coral}88` }} />
          Adversarial ML · Interactive Study
        </div>

        <h1 className="hero-title" style={{
          fontSize: 46, fontWeight: 400, lineHeight: 1,
          margin: 0, letterSpacing: -2,
        }}>
          How a model<br />
          <em style={{ fontStyle: "italic", color: C.muted }}>loses its mind</em>,<br />
          one pixel at a time.
        </h1>

        <p style={{
          fontSize: 15, color: C.muted, lineHeight: 1.55,
          marginTop: 22, letterSpacing: -0.15, maxWidth: 380,
        }}>
          A complete walk-through of evasion attacks against image classifiers —
          how they work, why they work, and what stops them.
        </p>

        {/* Paper card */}
        <div style={{
          marginTop: 26, padding: "18px 18px 16px",
          background: C.surfaceUp, borderRadius: 18,
          boxShadow: CLAY.raisedSmall,
        }}>
          <div style={{
            fontSize: 10, color: C.muted, letterSpacing: 1.8,
            textTransform: "uppercase", fontFamily: "Geist Mono, monospace",
            marginBottom: 10, fontWeight: 500,
          }}>Primary reference</div>
          <div className="display-serif" style={{
            fontSize: 19, color: C.ink, lineHeight: 1.3,
            letterSpacing: -0.4, marginBottom: 4,
          }}>{PAPER.title}</div>
          <div style={{ fontSize: 12, color: C.muted, marginBottom: 14, fontFamily: "Geist, sans-serif" }}>
            {PAPER.author} · {PAPER.year} · <span style={{ fontFamily: "Geist Mono, monospace" }}>arXiv:{PAPER.arxiv}</span>
          </div>
          <a href={PAPER.url} target="_blank" rel="noopener noreferrer" style={{
            display: "inline-flex", alignItems: "center", gap: 8,
            padding: "10px 16px", borderRadius: 12,
            background: C.ink, color: C.surfaceUp,
            fontSize: 12, fontFamily: "Geist, sans-serif", fontWeight: 500,
            textDecoration: "none", letterSpacing: -0.1,
            boxShadow: `-3px -3px 8px ${C.highlight}, 3px 3px 10px ${C.shadowDeep}`,
            transition: "transform 0.15s",
          }}>Read on arXiv →</a>
        </div>

        {/* Mini nav */}
        <div style={{
          display: "flex", gap: 6, marginTop: 18, flexWrap: "wrap",
        }}>
          {[
            { label: "Quickstart", id: "quickstart" },
            { label: "Playground", id: "playground" },
            { label: "Documentation", id: "docs" },
            { label: "Glossary", id: "glossary" },
          ].map(n => (
            <button key={n.id} onClick={() => scrollTo(n.id)} style={{
              padding: "8px 14px", borderRadius: 14, border: "none",
              background: C.surfaceUp, color: C.muted,
              fontSize: 12, fontFamily: "Geist, sans-serif", fontWeight: 400,
              cursor: "pointer", letterSpacing: -0.1,
              boxShadow: CLAY.raisedSmall, transition: "all 0.18s",
            }}>{n.label}</button>
          ))}
        </div>
      </header>
          
          {/* ═══════════ SUBJECT ═══════════ */}
      <SectionLabel hint={customImage ? "upload + presets" : "tap upload to add yours"}>Subject</SectionLabel>
      <ClayCard style={{ marginBottom: 24, padding: 20 }}>
        <div style={{
          background: `linear-gradient(135deg, ${C.surfaceMid}, ${C.surfaceDown})`,
          borderRadius: 16, padding: subject.imageURL ? 12 : 30, marginBottom: 16,
          display: "flex", alignItems: "center", justifyContent: "center",
          color: C.inkSoft, position: "relative", overflow: "hidden",
          boxShadow: CLAY.inset, minHeight: 180,
        }}>
          {subject.imageURL ? (
            <img src={subject.imageURL} alt="custom upload" style={{
              maxWidth: "100%", maxHeight: 200, borderRadius: 10,
              filter: fooled ? "saturate(0.7) contrast(0.92) blur(0.5px)" : "none",
              transition: "filter 0.6s",
            }} />
          ) : (
            <div style={{
              width: 110, height: 110, color: C.inkSoft,
              filter: fooled ? "saturate(0.7) contrast(0.92) blur(0.5px)" : "none",
              transition: "filter 0.6s",
            }}>{subject.svg}</div>
          )}
          {running && (
            <div style={{
              position: "absolute", inset: 0,
              background: `linear-gradient(180deg, transparent, ${C.coral}15, transparent)`,
              animation: "pulse 1.2s ease-in-out infinite",
            }} />
          )}
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginBottom: 8 }}>
          {SUBJECTS.map(s => (
            <button key={s.id} onClick={() => setSubjectId(s.id)} style={{
              padding: "12px 14px", borderRadius: 14, border: "none",
              background: subjectId === s.id ? C.ink : C.surfaceUp,
              color: subjectId === s.id ? C.surfaceUp : C.muted,
              fontSize: 13, fontFamily: "Geist, sans-serif",
              fontWeight: subjectId === s.id ? 500 : 400,
              cursor: "pointer", transition: "all 0.2s", textAlign: "left", letterSpacing: -0.1,
              boxShadow: subjectId === s.id
                ? `inset 2px 2px 5px rgba(0,0,0,0.35), inset -2px -2px 5px rgba(255,255,255,0.05)`
                : CLAY.raisedSmall,
            }}>{s.short}</button>
          ))}
        </div>

        {/* Custom upload slot */}
        <input ref={fileInputRef} type="file" accept="image/*" onChange={handleUpload} style={{ display: "none" }} />
        <button onClick={() => customSubject ? setSubjectId("custom") : fileInputRef.current?.click()} style={{
          width: "100%", padding: "13px 14px", borderRadius: 14, border: "none",
          background: subjectId === "custom" ? C.ink : `linear-gradient(135deg, ${C.surfaceUp}, ${C.surfaceMid})`,
          color: subjectId === "custom" ? C.surfaceUp : C.muted,
          fontSize: 13, fontFamily: "Geist, sans-serif",
          fontWeight: subjectId === "custom" ? 500 : 400,
          cursor: "pointer", transition: "all 0.2s",
          letterSpacing: -0.1,
          display: "flex", justifyContent: "space-between", alignItems: "center",
          boxShadow: subjectId === "custom"
            ? `inset 2px 2px 5px rgba(0,0,0,0.35), inset -2px -2px 5px rgba(255,255,255,0.05)`
            : CLAY.raisedSmall,
        }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <span style={{
              width: 22, height: 22, borderRadius: 7,
              background: subjectId === "custom" ? "rgba(255,255,255,0.1)" : C.surfaceDown,
              display: "inline-flex", alignItems: "center", justifyContent: "center",
              fontSize: 12, fontFamily: "Geist Mono, monospace",
            }}>↑</span>
            {customSubject ? "Use uploaded image" : "Upload from device"}
          </span>
          {customSubject && (
            <span onClick={(e) => { e.stopPropagation(); fileInputRef.current?.click(); }} style={{
              fontSize: 10, padding: "4px 8px", borderRadius: 8,
              background: subjectId === "custom" ? "rgba(255,255,255,0.1)" : C.surfaceDown,
              color: subjectId === "custom" ? C.surfaceUp : C.muted,
              letterSpacing: 0.5, fontFamily: "Geist Mono, monospace", textTransform: "uppercase",
            }}>Change</span>
          )}
        </button>
        {customSubject && (
          <p style={{ fontSize: 10, color: C.faint, marginTop: 10, lineHeight: 1.5, letterSpacing: 0.2, fontFamily: "Geist Mono, monospace" }}>
            Note · for uploaded images, the simulated class labels are illustrative.
          </p>
        )}
      </ClayCard>
          
          {/* ═══════════ ATTACK ═══════════ */}
      <SectionLabel hint={`${attack.iters} iter`}>Attack method</SectionLabel>
      <ClayCard style={{ marginBottom: 14 }}>
        <PuffySegmented options={ATTACKS} value={attackId} onChange={setAttackId} getLabel={a => a.label} />
      </ClayCard>
      <p style={{ fontSize: 12, color: C.muted, padding: "0 4px", marginBottom: 24, lineHeight: 1.55, letterSpacing: -0.05 }}>{attack.desc}</p>
          
          {/* ═══════════ MODEL ═══════════ */}
      <SectionLabel>Target model</SectionLabel>
      <ClayCard style={{ marginBottom: 26 }}>
        <PuffySegmented options={MODELS} value={model} onChange={setModel} getLabel={m => m.label} />
      </ClayCard>
          
          {/* ═══════════ EPSILON ═══════════ */}
      <SectionLabel hint={`L∞ = ${linf}/255`}>Perturbation budget · ε</SectionLabel>
      <ClayCard style={{ marginBottom: 14 }}>
        {/* Engraved readout — now editable */}
        <div style={{
          background: `linear-gradient(180deg, ${C.surfaceDown}, ${C.whisper})`,
          borderRadius: 14, padding: "16px 18px", marginBottom: 16,
          boxShadow: CLAY.insetDeep, textAlign: "center", position: "relative",
        }}>
          <input
            className="eps-input"
            type="number" inputMode="decimal"
            min="0.001" max="0.15" step="0.001"
            value={epsInputStr}
            onChange={handleEpsInput}
            onBlur={handleEpsBlur}
          />
          <div style={{
            fontSize: 10, color: C.muted, fontFamily: "Geist Mono, monospace",
            letterSpacing: 1.5, marginTop: 4, textTransform: "uppercase",
          }}>L₂ ≈ {l2} · L∞ {linf}/255 · tap to edit</div>
        </div>

        <input type="range" min="0.001" max="0.15" step="0.001" value={epsilon}
          onChange={e => setEpsilon(parseFloat(e.target.value))} className="clay-slider" />
        <div style={{
          display: "flex", justifyContent: "space-between",
          fontSize: 10, color: C.faint, fontFamily: "Geist Mono, monospace",
          letterSpacing: 0.3, marginTop: 12, marginBottom: 14,
        }}>
          <span>imperceptible</span><span>visible noise</span>
        </div>

        {/* Presets */}
        <div style={{ display: "flex", gap: 6 }}>
          {EPSILON_PRESETS.map(p => {
            const active = Math.abs(epsilon - p.value) < 0.002;
            return (
              <button key={p.label} onClick={() => setEpsilon(p.value)} style={{
                flex: 1, padding: "9px 6px", borderRadius: 11, border: "none",
                background: active ? C.ink : C.surfaceUp,
                color: active ? C.surfaceUp : C.muted,
                fontSize: 11, fontFamily: "Geist Mono, monospace",
                fontWeight: 500, cursor: "pointer", transition: "all 0.18s",
                boxShadow: active
                  ? `inset 2px 2px 5px rgba(0,0,0,0.35), inset -2px -2px 5px rgba(255,255,255,0.05)`
                  : CLAY.raisedSmall,
                letterSpacing: 0.3,
              }}>
                <div>{p.label}</div>
                <div style={{ fontSize: 8, opacity: 0.6, marginTop: 2, letterSpacing: 0.5, textTransform: "uppercase" }}>{p.note}</div>
              </button>
            );
          })}
        </div>
      </ClayCard>
      <p style={{ fontSize: 11, color: C.faint, padding: "0 4px", marginBottom: 26, lineHeight: 1.5, letterSpacing: -0.05 }}>
        The classic Goodfellow et al. benchmark uses ε = 8/255 — a perturbation imperceptible to humans.
      </p>
          
          {/* ═══════════ LAUNCH ═══════════ */}
      <button onClick={launch} disabled={running} style={{
        width: "100%", padding: "20px", borderRadius: 20, border: "none",
        background: running
          ? `linear-gradient(180deg, ${C.muted}, ${C.inkSoft})`
          : `linear-gradient(180deg, ${C.inkSoft}, ${C.ink})`,
        color: C.surfaceUp,
        fontSize: 15, fontWeight: 500, fontFamily: "Geist, sans-serif",
        cursor: running ? "default" : "pointer", marginBottom: 32,
        transition: "all 0.2s", letterSpacing: -0.15,
        boxShadow: running
          ? `inset 3px 3px 8px rgba(0,0,0,0.4), inset -2px -2px 5px rgba(255,255,255,0.05)`
          : `-5px -5px 12px ${C.highlight}, 5px 5px 18px ${C.shadowDeep}, inset 0 1px 1px rgba(255,250,235,0.15), inset 0 -2px 3px rgba(0,0,0,0.25)`,
      }}>
        {running ? (
          <span style={{ display: "inline-flex", alignItems: "center", gap: 10 }}>
            <span style={{ animation: "pulse 0.9s infinite" }}>●</span>
            Iterating {iter} / {attack.iters}
          </span>
        ) : done ? "↻  Run attack again" : "Launch attack"}
      </button>
          
          {/* Adversarial vs Random toggle */}
      <ClayCard style={{ marginBottom: 32, padding: "14px 16px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <div>
            <div style={{ fontSize: 13, color: C.ink, fontWeight: 500, letterSpacing: -0.1, marginBottom: 2 }}>
              Compare to random noise
            </div>
            <div style={{ fontSize: 11, color: C.muted, lineHeight: 1.5 }}>
              Same ε, Gaussian instead of adversarial. The model barely flinches.
            </div>
          </div>
          <button onClick={() => setShowRandom(!showRandom)} style={{
            width: 50, height: 28, borderRadius: 14, border: "none",
            background: showRandom ? C.ink : C.surfaceDown,
            boxShadow: showRandom ? CLAY.inset : CLAY.inset,
            position: "relative", cursor: "pointer", transition: "background 0.2s",
            flexShrink: 0,
          }}>
            <div style={{
              position: "absolute", top: 3, left: showRandom ? 25 : 3,
              width: 22, height: 22, borderRadius: "50%",
              background: showRandom ? C.surfaceUp : C.surfaceUp,
              boxShadow: CLAY.raisedSmall,
              transition: "left 0.2s",
            }} />
          </button>
        </div>
      </ClayCard>
          
          {/* ═══════════ DEFENSE ═══════════ */}
      <SectionLabel>Defense</SectionLabel>
      <ClayCard style={{ marginBottom: 32 }}>
        <button onClick={() => setOpenSection({ ...openSection, defense: !openSection.defense })} style={{
          width: "100%", background: "transparent", border: "none",
          padding: "8px 4px", display: "flex", justifyContent: "space-between", alignItems: "center",
          cursor: "pointer", fontFamily: "Geist, sans-serif", color: C.ink,
          marginBottom: openSection.defense ? 14 : 0,
        }}>
          <span style={{ textAlign: "left" }}>
            <div style={{ fontSize: 16, letterSpacing: -0.15, color: C.ink, fontWeight: 500 }}>{defense.label}</div>
            <div style={{ fontSize: 11, color: C.muted, marginTop: 2 }}>
              {defenseId !== "none" ? `Noise reduced by ${(defense.reduction * 100).toFixed(0)}%` : "No defense active"}
            </div>
          </span>
          <span style={{ fontSize: 18, color: C.muted, transform: openSection.defense ? "rotate(180deg)" : "none", transition: "transform 0.2s" }}>⌄</span>
        </button>
        {openSection.defense && (
          <div style={{ display: "flex", flexDirection: "column", gap: 6, animation: "fadeUp 0.3s ease" }}>
            {DEFENSES.map(d => (
              <button key={d.id} onClick={() => setDefenseId(d.id)} style={{
                padding: "12px 14px", borderRadius: 12, border: "none",
                background: defenseId === d.id ? C.surfaceMid : "transparent",
                boxShadow: defenseId === d.id ? CLAY.inset : "none",
                color: C.ink, fontSize: 13, fontFamily: "Geist, sans-serif",
                cursor: "pointer", textAlign: "left", letterSpacing: -0.1, transition: "all 0.18s",
              }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 3 }}>
                  <span style={{ fontWeight: defenseId === d.id ? 500 : 400 }}>{d.label}</span>
                  <span style={{ fontSize: 11, color: C.muted, fontFamily: "Geist Mono, monospace" }}>
                    {d.reduction > 0 ? `−${(d.reduction * 100).toFixed(0)}%` : "baseline"}
                  </span>
                </div>
                <div style={{ fontSize: 11, color: C.muted, lineHeight: 1.5 }}>{d.note}</div>
              </button>
            ))}
          </div>
        )}
      </ClayCard>
          
          {/* ═══════════ RESET ═══════════ */}
      <button onClick={handleReset} style={{
        width: "100%", padding: "14px", borderRadius: 16, border: "none",
        background: C.surfaceUp, color: C.muted,
        fontSize: 12, fontFamily: "Geist Mono, monospace", fontWeight: 500,
        cursor: "pointer", marginBottom: 32, letterSpacing: 1, textTransform: "uppercase",
        boxShadow: CLAY.raisedSmall, transition: "all 0.18s",
      }}>↺  Reset everything</button>
          
          {/* ═══════════ DOCS TREE ═══════════ */}
      <SectionLabel hint="tap to expand">Concept tree</SectionLabel>
      <ClayCard style={{ marginBottom: 32, padding: "14px 8px" }}><DocTree /></ClayCard>
          
          {/* ═══════════ GLOSSARY ═══════════ */}
      <div id="glossary" />
      <SectionLabel>Glossary</SectionLabel>
      <ClayCard style={{ marginBottom: 32 }}>
        {GLOSSARY.map(([term, def], i) => (
          <div key={term} style={{
            paddingTop: i === 0 ? 0 : 14,
            paddingBottom: i === GLOSSARY.length - 1 ? 0 : 14,
            borderBottom: i === GLOSSARY.length - 1 ? "none" : `1px solid ${C.whisper}`,
          }}>
            <div style={{ fontFamily: "Geist Mono, monospace", fontSize: 13, color: C.ink, fontWeight: 500, marginBottom: 5, letterSpacing: -0.1 }}>{term}</div>
            <div style={{ fontSize: 12, color: C.muted, lineHeight: 1.6, letterSpacing: -0.05 }}>{def}</div>
          </div>
        ))}
      </ClayCard>
          
          {/* ═══════════ FOOTER ═══════════ */}
      <footer style={{
        padding: "28px 18px", background: C.surfaceUp,
        borderRadius: 20, boxShadow: CLAY.raisedSmall, marginTop: 12,
      }}>
        <div style={{
          fontSize: 10, color: C.muted, letterSpacing: 1.8,
          textTransform: "uppercase", fontFamily: "Geist Mono, monospace",
          marginBottom: 14, fontWeight: 500,
        }}>Primary reference</div>
        <div className="display-serif" style={{
          fontSize: 18, color: C.ink, lineHeight: 1.35,
          letterSpacing: -0.3, marginBottom: 6,
        }}>
          {PAPER.author} ({PAPER.year}).<br />
          <em className="display-serif-italic" style={{ color: C.muted, fontSize: 17 }}>{PAPER.title}.</em>
        </div>
        <a href={PAPER.url} target="_blank" rel="noopener noreferrer" style={{
          fontSize: 11, color: C.coral, fontFamily: "Geist Mono, monospace",
          letterSpacing: 0.3, textDecoration: "none",
          display: "inline-block", marginTop: 4,
        }}>arXiv:{PAPER.arxiv} →</a>
        <div style={{
          marginTop: 18, paddingTop: 14, borderTop: `1px solid ${C.whisper}`,
          fontSize: 10, color: C.faint, lineHeight: 1.55,
          fontFamily: "Geist Mono, monospace", letterSpacing: 0.3,
        }}>
          Built as an interactive study of adversarial ML.<br />
          All attack outcomes shown are calibrated simulations.
        </div>
      </footer>
        </div>

        <div className="grid-column-right">
          {/* ═══════════ RESULT ═══════════ */}
      <SectionLabel hint={done ? (fooled ? "misclassified" : "held its ground") : "awaiting attack"}>Result</SectionLabel>
      <ClayCard style={{ marginBottom: 14, animation: done ? "fadeUp 0.5s ease" : "none" }}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 20 }}>
          <div>
            <div style={{
              background: `linear-gradient(135deg, ${C.surfaceMid}, ${C.surfaceDown})`,
              aspectRatio: "1", borderRadius: 14, boxShadow: CLAY.inset,
              display: "flex", alignItems: "center", justifyContent: "center",
              color: C.inkSoft, marginBottom: 8, overflow: "hidden",
            }}>
              {subject.imageURL ? (
                <img src={subject.imageURL} alt="" style={{ width: "100%", height: "100%", objectFit: "cover", borderRadius: 14 }} />
              ) : (
                <div style={{ width: 64, height: 64 }}>{subject.svg}</div>
              )}
            </div>
            <div style={{ fontSize: 10, color: C.muted, fontFamily: "Geist Mono, monospace", letterSpacing: 1, textAlign: "center", textTransform: "uppercase" }}>Clean · x</div>
          </div>
          <div>
            <div style={{
              aspectRatio: "1", borderRadius: 14, boxShadow: CLAY.inset,
              overflow: "hidden", marginBottom: 8, background: C.surfaceMid,
            }}>
              {(done || running) ? (
                <PerturbationCanvas epsilon={epsilon} attack={attackId} defense={defenseId} seed={seed} active={done || running} random={showRandom} />
              ) : (
                <div style={{ width: "100%", height: "100%", display: "flex", alignItems: "center", justifyContent: "center", color: C.faint, fontSize: 11, fontFamily: "Geist Mono, monospace" }}>—</div>
              )}
            </div>
            <div style={{ fontSize: 10, color: C.muted, fontFamily: "Geist Mono, monospace", letterSpacing: 1, textAlign: "center", textTransform: "uppercase" }}>
              {showRandom ? "Random · η" : "Perturbation · δ"}
            </div>
          </div>
        </div>

        {/* Top prediction */}
        <div style={{
          padding: "16px 18px",
          background: showRandom
            ? C.surfaceMid
            : (fooled ? `linear-gradient(135deg, #F5E5DC, #ECD6CB)` : C.surfaceMid),
          borderRadius: 14, marginBottom: 18, boxShadow: CLAY.inset,
        }}>
          <div style={{ fontSize: 10, color: C.muted, fontFamily: "Geist Mono, monospace", letterSpacing: 1.5, marginBottom: 4, textTransform: "uppercase" }}>
            Top prediction
          </div>
          <div className={showRandom || !fooled ? "display-serif" : "display-serif-italic"} style={{
            fontSize: 28, lineHeight: 1.1,
            color: showRandom ? C.ink : (fooled ? C.coral : C.ink),
            letterSpacing: -0.5,
          }}>
            {showRandom ? subject.trueClass : topLabel}
          </div>
        </div>

        <div style={{ fontSize: 10, color: C.muted, fontFamily: "Geist Mono, monospace", letterSpacing: 1.5, marginBottom: 12, textTransform: "uppercase" }}>
          Top-5 confidence
        </div>
        {showRandom ? (
          <>
            <ConfRow label={subject.trueClass} value={randomConfPost} leading delay={0} />
            {subject.confusions[attackId].map(([n], i) => (
              <ConfRow key={n} label={n} value={Math.max(0.005, 0.05 - i * 0.01)} delay={i + 1} />
            ))}
          </>
        ) : (
          top5.map(([n, c], i) => <ConfRow key={n} label={n} value={c} leading={i === 0 && done} delay={i} />)
        )}
      </ClayCard>
          
          {/* ═══════════ QUICKSTART ═══════════ */}
      <div id="quickstart" />
      <SectionLabel hint="3 steps">Quickstart</SectionLabel>
      <ClayCard style={{ marginBottom: 32 }}>
        {[
          { n: "01", title: "Pick a subject", body: "Choose any of the four images, or upload your own from your phone or computer." },
          { n: "02", title: "Tune ε", body: "Slide, type, or tap a preset. Below 8/255 the perturbation is invisible to humans yet often catastrophic for the model." },
          { n: "03", title: "Launch the attack", body: "Watch the gradient compute, the model's top prediction flip, and the loss landscape change." },
        ].map((s, i) => (
          <div key={s.n} style={{ display: "flex", gap: 14, marginBottom: i < 2 ? 18 : 0 }}>
            <div style={{
              flexShrink: 0, width: 44, height: 44, borderRadius: "50%",
              background: `radial-gradient(circle at 30% 25%, ${C.surfaceUp}, ${C.surfaceMid})`,
              boxShadow: CLAY.raisedSmall,
              display: "flex", alignItems: "center", justifyContent: "center",
              fontFamily: "Geist Mono, monospace", fontSize: 12, fontWeight: 500,
              color: C.muted, letterSpacing: 0.5,
            }}>{s.n}</div>
            <div>
              <div className="display-serif" style={{ fontSize: 18, lineHeight: 1.2, color: C.ink, marginBottom: 4, letterSpacing: -0.3 }}>{s.title}</div>
              <div style={{ fontSize: 12, color: C.muted, lineHeight: 1.55, letterSpacing: -0.05 }}>{s.body}</div>
            </div>
          </div>
        ))}
      </ClayCard>
          
          {/* ═══════════ PROCESS DIAGRAM ═══════════ */}
      <SectionLabel hint="anatomy">How an attack flows</SectionLabel>
      <ClayCard style={{ marginBottom: 14 }}><ProcessDiagram /></ClayCard>
      <p style={{ fontSize: 12, color: C.muted, padding: "0 4px", marginBottom: 32, lineHeight: 1.55, letterSpacing: -0.05 }}>
        The attacker computes the gradient of the loss with respect to the input,
        then nudges every pixel a tiny amount <em>up</em> that gradient. The result is
        x + δ — still looks like x, but lands somewhere very different in the model's decision space.
      </p>
          
          {/* ═══════════ TAXONOMY ═══════════ */}
      <SectionLabel hint="taxonomy">The landscape</SectionLabel>
      <ClayCard style={{ marginBottom: 32 }}><TaxonomyTree /></ClayCard>
          
          {/* ═══════════ LOSS LANDSCAPE ═══════════ */}
      <SectionLabel hint="where x ends up">Loss landscape</SectionLabel>
      <ClayCard style={{ marginBottom: 14 }}><LossLandscape attack={attackId} epsilon={epsilon} /></ClayCard>
      <p style={{ fontSize: 12, color: C.muted, padding: "0 4px", marginBottom: 32, lineHeight: 1.55, letterSpacing: -0.05 }}>
        The clean input <em>x</em> sits in a low-loss valley — the model's "confident" region. The attack pushes it
        along the steepest ascent direction, landing <em>x_adv</em> on a high ridge where confidence has migrated to a wrong class.
      </p>
          
          {/* ═══════════ ROBUSTNESS CURVE ═══════════ */}
      <SectionLabel hint={model}>Robustness curve</SectionLabel>
      <ClayCard style={{ marginBottom: 14 }}><RobustnessCurve attack={attackId} defense={defenseId} currentEps={epsilon} modelMult={modelMult} /></ClayCard>
      <p style={{ fontSize: 12, color: C.muted, padding: "0 4px", marginBottom: 32, lineHeight: 1.55, letterSpacing: -0.05 }}>
        Expected accuracy as a function of attack budget. The marker shows
        your current ε — moving it traces the curve. A flatter curve means a more robust model.
      </p>
          
          {/* ═══════════ MULTI-ATTACK COMPARISON ═══════════ */}
      <SectionLabel hint={`@ ε=${epsilon.toFixed(3)}`}>Attack comparison</SectionLabel>
      <ClayCard style={{ marginBottom: 32 }}>
        <MultiAttackComparison epsilon={epsilon} defense={defenseId} modelMult={modelMult} />
        <div style={{ marginTop: 10, fontSize: 11, color: C.muted, lineHeight: 1.5, letterSpacing: -0.05 }}>
          Attack-success rate at your current budget. PGD almost always wins on undefended models — that's why it's the benchmark for measuring robustness.
        </div>
      </ClayCard>
          
          {/* ═══════════ TRANSFERABILITY ═══════════ */}
      <SectionLabel hint={`crafted on ${model}`}>Transferability</SectionLabel>
      <ClayCard style={{ marginBottom: 14 }}>
        <TransferabilityPanel attack={attackId} epsilon={epsilon} defense={defenseId} sourceModel={model} />
      </ClayCard>
      <p style={{ fontSize: 12, color: C.muted, padding: "0 4px", marginBottom: 32, lineHeight: 1.55, letterSpacing: -0.05 }}>
        Adversarial examples crafted for one model often fool others — even with different
        architectures. This is why black-box attacks are realistic: an attacker doesn't need access to your model, just a similar one.
      </p>
          
          {/* ═══════════ MATH ═══════════ */}
      <SectionLabel>The formal definition</SectionLabel>
      <ClayCard style={{ marginBottom: 32 }}>
        <div style={{
          background: `linear-gradient(180deg, ${C.surfaceMid}, ${C.surfaceDown})`,
          borderRadius: 14, padding: "22px 18px", marginBottom: 16,
          textAlign: "center", boxShadow: CLAY.inset,
        }}>
          <div className="display-serif-italic" style={{
            fontSize: 22, color: C.ink, letterSpacing: -0.3, lineHeight: 1.4,
          }}>
            x<sub style={{ fontSize: 13 }}>adv</sub> = x + ε · sign(∇<sub style={{ fontSize: 13 }}>x</sub> L(θ, x, y))
          </div>
        </div>
        <p style={{ fontSize: 13, color: C.inkSoft, lineHeight: 1.65, margin: 0, letterSpacing: -0.1 }}>
          An adversarial example is a clean input <em>x</em> nudged in the direction that maximises the model's loss,
          bounded by a budget <em>ε</em>. The smaller <em>ε</em>, the more imperceptible the attack — yet at
          ε = 8/255 most undefended ImageNet classifiers collapse to under 5% accuracy.
        </p>
      </ClayCard>
        </div>
      </div>
    </div>
  );
}