# 🐝 One Physiology Model, Continuously Mugged by Reality

> **Knowledge is knowing how little you know:** Training is a risk–reward balance under unmeasured biological variance. "Good" or "bad" rules are either trivial or wrong.

!!! warning "🚧 Very much under construction"
    Equations are still moving, studies are still being added, and half the pages you'd expect to see here don't exist yet. Poke around, break things, and tell us when something looks off.

Most fitness apps hand you a mysterious "readiness score" cooked up by three moving averages in a trench coat. (Good horsey)

`wob-human-physiology` tries something stubbornly different: one shared set of differential equations describing how your heart, muscles, mitochondria, and energy systems kinda work, continuously thrown into a cage match with real human training studies. Every pass *and* every embarrassing miss gets published right here.

The goal is to find a minimal, readable, approximate representation of human physiology that we can use to do cool stuff with.

[Explore the Evidence Dashboard →](evidence.html){ .md-button .md-button--primary }
[Play with the Model on webofbees.com ↗](https://webofbees.com){ .md-button }

<div id="wob-live-stats" class="wob-stats"></div>

---

## How the model works (no PhD required, though one won't hurt you)

Instead of bolting on separate magic formulas for "Zone 2", "HIIT", "overtraining", and "hypertrophy", training outcomes have to emerge from shared biology. If we tweak an equation to fix one paper and it breaks three others, the test suite yells at us immediately.

### 🫀 Aerobic Engine (VO₂max) <span data-wob-concept="vo2max"></span>
How much oxygen your heart and lungs can shove downstream when you're seeing stars — and how weeks of endurance work expand that ceiling.
[Inspect VO₂max studies →](evidence.html#concept-vo2max)

### ⚡ Cellular Power Plants (Mitochondria) <span data-wob-concept="mitochondria"></span>
Endurance volume and intensity build *more* mitochondria (`Vv_mito`), while excessive reactive oxygen species accelerate oxidative mitophagy (`V_mito` breakdown). Intrinsic efficiency (`Q_mito`) stays fixed at `1.0` in healthy humans and only drops in mitochondrial myopathy cohorts.
[Inspect mitochondrial studies →](evidence.html#concept-mitochondria)

### 🔥 Lactate, Threshold & Pacing <span data-wob-concept="lactate-power"></span>
Plot twist: lactate isn't the villain that makes your legs burn — it's high-octane fuel shuttled between fast and slow fibres. Your threshold is simply the wattage where production finally outruns cleanup.
[Inspect lactate & threshold studies →](evidence.html#concept-lactate-power)

### 💪 Muscle Size & Strength <span data-wob-concept="hypertrophy"></span>
Heavy tension grows bigger fibres and stronger pulls — gated by hepatic IGF-1 so energy or carbohydrate deficits blunt hypertrophy while preserving neural strength gains. Packing on muscle mass also dilutes mitochondrial density unless aerobic volume keeps up.
[Inspect hypertrophy & strength studies →](evidence.html#concept-hypertrophy)

### 🦴 Bone & Tendon Remodeling <span data-wob-concept="bone-tendon"></span>
Cortical bone density (`E ~ BMD³`), cyclic microdamage above `2500` microstrain, tendon stiffness adaptation above `3.65%` strain, and osteoblastic formation (`P1NP`) vs. osteoclastic resorption (`β-CTX`) uncoupling under low energy or carbohydrate availability.
[Inspect bone & tendon studies →](evidence.html#concept-bone-tendon)

### 🔋 Second-by-Second Muscle Energy <span data-wob-concept="acute-bioenergetics"></span>
ATP, phosphocreatine (`PCr`), glycogen, and ion pumps — the acute biochemistry that explains why a 30-second all-out sprint feels nothing like hour two of a steady row.
[Inspect acute bioenergetics studies →](evidence.html#concept-acute-bioenergetics)

### 🧬 Liver Fuel Sensing, Endocrine Hub & Overreaching <span data-wob-concept="sleep-recovery"></span>
No made-up "overtraining score": overreaching emerges from real organ bottlenecks. `liver.ant` tracks hepatic glycogen, IGF-1, T4→T3 thyroid conversion (unifying Pontzer's alimentary ceiling and REDs resting metabolic rate suppression), hepcidin iron gating, and sex-steroid restraint of bone resorption — while `heart.ant` models cardiac β-adrenergic receptor desensitization directly.
[Inspect recovery & overreaching studies →](evidence.html#concept-sleep-recovery)

---

## Model vs. real humans — live spotlights

These numbers are pulled live from the latest model build against published human data — including studies where reality is still winning the argument.

<div id="wob-live-spotlights" class="wob-spotlights"></div>

---

!!! note "Why we put our failures on the front page"
    - No paper-specific duct tape: every study runs through the exact same physiology equations. When a paper breaks the model, it becomes a public Open Target rather than getting quietly swept under the rug.
    - Honest spread, not fake precision: two athletes doing the exact same 8-week plan will not get identical results. Our [Individual Variation (Monte Carlo)](distributional.html) report checks whether our 95% uncertainty bands match real biopsy and VO₂max cohorts — and punishes overly wide "you're still alive" intervals just as hard as overconfident ones.
    - Help us catch our own mistakes: papers marked ⏳ were extracted automatically and could use a skeptical human pair of eyes (cause otherwise SISO). Every row in the [Evidence Dashboard](evidence.html) has a one-click *Misread?* button. Make an issue, complain.

---

## Where to go next

| Surface | What it's for | Link |
| :--- | :--- | :--- |
| 📊 Evidence Dashboard | Filter every quantitative check by system, search any author or paper, and inspect open discrepancies. | [Open Evidence Dashboard →](evidence.html) |
| 🎲 Individual Variation (MC) | Check how well our predicted athlete-to-athlete spread matches real individual responses. | [Open Monte Carlo Report →](distributional.html) |
| 🧪 Interactive Sandbox | Want to simulate your own training block, mess with sliders, and go wild? | [Launch webofbees.com ↗](https://webofbees.com) |
| 💻 Source Code & Papers | Read the Antimony `.ant` equations or propose a new paper to throw at the model. | [Model Repo](https://github.com/CosteaPaul/wob_human_physiology) · [Literature Repo](https://github.com/CosteaPaul/wob_literature) |

<div id="wob-live-provenance" class="wob-provenance"></div>
