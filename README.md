# The Pitch in Context

*Interpretable pitch-by-pitch modeling of the batter, the umpire, and the memory of the at-bat.*

*한국어 버전: [README.kr.md](README.kr.md) · 용어와 개념까지 풀어 쓴 한국어 상세판: [GUIDE.kr.md](GUIDE.kr.md)*

**The question in one sentence:** when you already know everything about the incoming pitch — its location, speed, movement, the count, and who the batter, pitcher and catcher are — **do the pitches that came earlier in the plate appearance tell you anything more about the outcome?** Do baseball's old intuitions about "setting up" a pitch, tunneling, and changing a hitter's eye level actually show up in the data; if so, how large are they, and in whose head do they live — the batter's or the umpire's?

The data is MLB Statcast (Baseball Savant) pitch tracking for 2023–2026, roughly 700,000 pitches per season.

---

## 1. Why this approach

### Starting from a failed attempt
This project's starting point is my own earlier study (a guided independent study at Nagoya University): a deep-learning model (LSTM + player embeddings) fed raw Statcast columns to predict a seven-class pitch outcome. Two things went wrong:

- The variables went in unprocessed, so nobody could explain what the model had learned.
- Rare outcomes like home runs were merged into broad categories, erasing exactly the differences that matter.

This project goes the opposite way: **interpretable statistical models** (whose contributions can be drawn and inspected as surfaces), outcomes **split into stages**, and the sequence reduced to a **fixed set of summary variables**.

### Splitting the outcome into stages
The outcome of one pitch is really a chain of decisions by different actors:

1. **Swing or not?** — the batter's judgment (the brain)
2. If no swing: **ball or strike?** — the umpire's call
3. If a swing: **contact or miss?** — the batter's execution (the body)
4. (planned) If contact: foul or in play, and how hard the ball is hit
5. (planned) Tie everything together as expected runs

Each stage gets its own model, and the stages recombine cleanly into the full picture, so the sequence's role can be isolated stage by stage. This is the single most important design decision in the project: the central finding — that the batter and the umpire use the same sequence in completely different ways — is invisible without the split.

### Fair scoring
- Models are built on 2023 and scored **exactly once** on 2024. The 2024 data is never consulted while choosing models.
- 2025 and 2026 enter only for the ABS natural experiment (section 7). Every specification stays frozen as chosen on 2023, and within each of those seasons the games are split in half — fit on one half, scored on the other — so no season comparison is ever scored on data its model saw.
- "Does the sequence help?" is always measured **on top of the best possible sequence-free model.** A weak baseline inflates sequence effects — which actually happened once (see section 10).

---

## 2. The baseline: predicting as well as possible without the sequence

Measuring a sequence effect requires first predicting swing/call/contact as well as the current pitch alone allows. This produced the project's second key discovery.

**The batter commits a fraction of a second — roughly 0.2 — before the ball arrives.** (That is the first approximation; section 8 sharpens it: the commitment point is really a fixed *distance* in front of the plate, about 28 feet, and batters genuinely differ in it.) So instead of the ball's final location, the model uses **where the ball would have ended up if it kept going the way it looked at decision time** (the projected location) and **how much it actually broke after that** (late break). This split improved prediction substantially. In other words, the swing responds not to where the ball went but to where it *looked like it was going* at the moment of commitment. For one pitch in seven, those two disagree about whether the pitch is in the zone — that gap is the quantitative expression of why breaking balls work.

The rest of the baseline: count, pitch type, velocity, movement, and the individual tendencies of batter, pitcher and catcher. One more lesson: the pitcher's tendencies must enter at the level of **"this pitcher's this pitch type"**, not the pitcher as a whole (the same pitcher's different pitches draw swings at completely different rates).

---

## 3. Turning the sequence into numbers

A plate appearance may last one pitch or more than ten. That variable-length history is reduced to a few fixed summaries:

- **Relation to the previous pitch:** what the previous pitch's result was (ball / called strike / whiff / foul), how similar the current pitch **looked at decision time**, and how far apart the two ended up **at the plate**. These two distances are tunneling, quantified.
- **Memory:** for each class of earlier pitch in the PA — swung at, taken for a ball, taken for a called strike — the distance to the most similar one.
- **Earlier-PA memory:** the same summaries over pitches already seen from this pitcher earlier in the game.
- **Times faced**, plus the pitcher's pitch count in the game (to control for fatigue).
- **Pitch-type surprise (surprisal):** how unlikely this pitcher was to throw this pitch type in this count.
- **The umpire's memory:** calls this umpire has already made in this game on similar locations, including to other batters.

---

## 4. What the swing stage shows

The sequence effect is **small but real, and it replicates.** It is about 1% of what the baseline leaves unexplained — sequencing is not baseball's hidden giant variable, but it is not zero either, and its structure is strikingly consistent.

- **The response flips with the previous pitch's result.** After a whiff or a foul, a nearly identical-looking pitch draws *more* swings (up to +10 points after a foul), while a different-looking one draws fewer. After a taken ball, the same pitch again gets taken again. Average these opposite reactions together and they nearly cancel — my early analysis fell into exactly that trap.
- **The batter's memory is indexed by "did it look similar at decision time."** Where the ball ended up at the plate is secondary.
- **The memory is best summarized by the single most similar pitch, not by an accumulated count of exposures** — though repeated exposure near the same plate location does leave a small extra trace on top.
- **Direction is also perceived direction.** After a ball, a pitch that *looks* like it is coming back toward the zone draws extra swings; whether it actually did barely matters. The swing decision runs entirely on decision-time visual information.
- **In-game learning is real — but it is memory of specific pitches, not familiarity.** The response to individual pitches seen from this pitcher in earlier PAs survives after controlling for past encounters in other games: the batter is learning those pitches live. One exception: the belief "this pitcher's X is a ball" does carry across games.
- **Merely facing the pitcher again, by itself, teaches the swing nothing.** The overall shift in swing rate the second and third time through looked like learning but turned out to be **pitcher fatigue** — it disappears once the pitcher's accumulated pitch count is controlled. In the swing stage, what repetition leaves behind is only the pitch-by-pitch memory above. (Contact is different — see the next section.)

## 5. What the contact (whiff) stage shows

Whether a swing connects follows completely different rules from whether to swing.

- All that remains is the **memory of pitches swung at.** Pitches merely taken contribute nothing to contact. The body learns only from swings.
- **Tunneling is measurable in contact:** a pitch that tracks a remembered swung-at pitch until decision time and then separates at the plate adds a few points of whiff; a pitch identical all the way is hit *better*.
- **Zone direction is irrelevant — but direction itself is not.** Contact never asks whether the ball is coming toward the zone: every zone-radial direction variable makes the model worse. But encode the difference from the remembered pitch as a signed 2-D vector — inside/outside and up/down, mirrored for batter handedness — and contact prediction clearly improves. The body distinguishes a pitch that drops below the remembered one from one that runs away off it, even though the strike zone plays no part; the signal lives mostly in the at-the-plate vector, consistent with contact having no early decision point.
- **Facing the pitcher again improves contact.** This survives the pitch-count control — genuine learning, and the only stage where repetition itself shows up as learning.

## 6. What the umpire stage shows

- The count changes the **size** of the zone, not its shape. The zone widens in hitter-friendly counts and shrinks in pitcher-friendly ones.
- The best extra predictor of a call is not the batter's own sequence but **the calls this umpire has already made in this game** — including to other batters. "Today's zone" is real, and where it actually changes calls is **on borderline pitches**. That is mostly arithmetic rather than concentration: on the logit scale the whole zone shifts by a similar amount, but only pitches near 50:50 have room for the probability to move.
- Even on top of that, most of the batter-specific sequence effect remains. The umpire's memory is indexed — unlike the batter's — by **actual plate location.** Feeding the umpire model "perceived direction" makes it *worse*. Umpires judge where the ball actually crossed; obvious-sounding, but it lands in the data as a perfect mirror image of the batter.
- The famous **gambler's fallacy** (a called strike making the next borderline call more likely to be a ball) replicates in direction, but contrary to the original paper it is not concentrated on borderline pitches here.

### The three-way dissociation — the project's central result

Three actors use the same sequence in three different ways.

| | Swing (batter's brain) | Contact (batter's body) | Call (umpire) |
|---|---|---|---|
| Memory indexed by | how it looked at decision time | trajectory similarity | actual plate location |
| What is remembered | every pitch seen (swung ≫ called strike ≫ ball) | swung-at pitches only | called pitches (other batters' included) |
| Sensitive to zone direction? | yes (perceived) | no | yes (actual, plus distance) |
| Repeated encounters | fatigue only | genuine learning | fatigue only |

---

## 7. The ABS natural experiment (2026)

> **Correction (2026-12-30).** The take baseline lacked the absolute pitch height. With it (2024 log loss 0.1556 → 0.1437), the umpire's zone-of-the-day effect is about a third of what is reported below, and it does **not** shrink in 2026 (0.00077 in 2025, 0.00083 in 2026). The apparent halving came from the 2026 strike-zone bounds being fixed by batter height, which made the old baseline's gap smaller in that season only. The take-stage claims in this section are withdrawn; the swing-stage claim is being rechecked.

In 2026 MLB introduced the ABS challenge system (appealing a call to the robot zone). Effects that come from the umpire should shrink; effects that live in the batter's own memory should stay — a chance to test the whole account at once.

- **The "today's zone" effect halved.** Strikingly, it halved even in the umpire's *original* calls, before any challenge — consistent with umpires anchoring less on their own previous calls merely because they can be challenged.
- **The contact stage did not move at all.** The umpire plays no part there, so this null is the experiment's control group.
- **The surprise: the batter's swing-sequence effect shrank too.** Tracing it down, the drop comes precisely from **responses to a previous pitch that was a call** (ball or called strike) — in 2026 those responses essentially vanish, while the response to a previous foul, where no call is involved, did not move. Interpretation: the batter had been learning "today's zone" from the calls in their own plate appearance, and ABS cut that channel. Batters, too, were consumers of umpire information.
- Along the way, a result claiming "the sequence effect disappears entirely in post-challenge final calls" turned out to be one model term overfitting; corrected, the effect is **reduced but still there.**

---

## 8. When does the batter decide?

- Pinning the decision point at "X seconds before arrival" versus "X feet in front of the plate": **distance wins.** The decision is anchored to the ball's position — roughly 28 feet in front of the plate — not to a clock.
- The finding was then carried through the whole model: a fully consistent stack that measures the baseline *and* every memory coordinate on the same 28.75 ft plane beats the original time-coordinate stack end to end on held-out data — despite every modeling choice having been made in time coordinates. The distance stack is now the standard. (Swapping just one layer at a time had *lost*; the coordinate only pays when changed consistently everywhere.)
- Slow pitches are still watched **longer by either measure** before the commitment. A rule letting the decision distance vary with pitch speed was tried and **never beat the fixed distance** — the slow-pitch pattern looks like a difference between slow and fast pitches as populations, not a missing speed term in the rule.
- **Contact has no decision point.** The same grid applied to the whiff stage falls monotonically all the way to zero on both criteria: for predicting contact, the ball's actual arrival location is everything (an earlier cutoff of 0.15 s turned out to be the edge of the old search grid, not a bottom). The swing decision closes about 28 feet out; the body tracks the ball to the plate.
- **Batters genuinely differ in their decision point, and the trait is stable across four seasons** (and unmoved by the 2026 ABS rule change, as a batter trait should be). Pooling the seasons made the bat-tracking correlations real — and they tell the opposite story from my prior guess: faster bats and longer swings commit **earlier**, not later, presumably because a bigger swing takes longer to execute. The strongest correlate of an early decision point is how much the batter varies the contact depth (letting the ball travel vs meeting it out front) — which reads as *compensation for* committing early, not a license to wait.

---

## 9. Players as individuals

Three follow-ups sharpened how individual players enter the models.

- **Low-sample players can borrow from their own past.** A player the model has barely seen gets pulled toward the league average. Centering that pull on his *previous-season* tendencies instead (chase rate, in-zone swing rate) improves prediction exactly where it should — rookies and sparsely seen batters, three times the average gain — and nowhere else. The same trick on the pitcher side adds **nothing**: once the ball's physics and "this pitcher's this pitch type" are in the model, a pitcher's previous-season results carry no further information. Pitcher differences really do reduce to the physics of the ball; batter differences do not.
- **Batters have genuine pitch-type weaknesses that the baseline lacked.** The baseline knew each batter's overall aggressiveness but not "struggles against sliders." Adding the batter × pitch-type interaction matters — in the contact stage it is *larger than the entire sequence effect there*. Its strongest single axis is the most familiar one in baseball: fastball hitters vs breaking-ball-and-offspeed hitters. But a few style axes are not the whole story — the unstructured version (this batter against this pitch type, cell by cell) beats the low-rank embedding.
- **The sequence effects were not matchup in disguise.** The matchup layer was folded into the baselines and the whole sequence analysis re-estimated on top of it. The worry was self-inflicted confounding: a batter weak against sliders keeps *seeing* sliders, so part of what looked like "memory of a similar pitch" could have been static matchup in disguise. Result: the swing sequence effect got marginally *larger*, and the contact one shrank by only 1.6%. Every sequence conclusion survived the control, and later analyses now run on the new baseline.
- **Sequencing works on some batters and not others — and it is a real trait.** A per-batter multiplier on the population sequence effect (s_i) agrees with itself across seasons (2023 vs 2024 r 0.23, permutation p < 0.0001). The axis is not decision timing but discrimination: chasers are insensitive, selective-but-aggressive batters are sensitive — much of the sequence effect is about *refraining*, which takes the ability to refrain. And pitchers already act on it: susceptible batters get a more heavily tunneled diet, driven by batter-specific targeting rather than by which pitchers they happen to face.
- **Memory resolution.** Splitting the taken-ball memory by how ball-ish the ball was helps a little on a game-level interval but not once batters and pitchers are resampled too, so it is not in the frozen model (−0.000027; borderline balls are twice as informative per pitch, but unlike umpires, batters clearly remember obvious balls too — ball memory is pitch recognition, not zone calibration). Splitting the swung memory into in-zone swings vs chases helps solidly (−0.00012, the largest single spec gain since perceived direction): *being fooled is remembered differently*. Memory classes go from three to four. A design audit also fixed three spec details (foul tips reclassified as whiffs, bunt attempts removed from memory, PAs with a mid-PA pitching change dropped).

---

## 10. Hypotheses and assumptions I discarded

Everything the data rejected along the way, kept so the same road is not walked twice.

**Modeling choices**
1. The LSTM / deep-learning approach — abandoned for lack of interpretability; the project's starting point.
2. A baseline that adds location and movement separately — lets a big breaking ball get the same movement credit outside the zone. Replaced by projected location + late break.
3. Patching with statistical interactions — expressing the same information in physical coordinates always won.
4. A pitcher-only random effect — once "pitcher × pitch type" enters, the pitcher effect is zero.
5. Choosing the decision time with the final model — the full model is flexible enough to absorb a wrong decision time. It must be identified with a simpler model.
6. Summarizing the sequence with more lags (1, 2, 3 pitches back…) — the "closest pitch per outcome class" summary does better with fewer variables.
7. Leaving extreme values in — a few bounced breaking balls stretched entire curves. They must be clipped.

**Interpreting the sequence**
8. "Pitch-type surprise (surprisal) is the heart of the sequence effect" — a mirage inflated by a weak baseline; nearly zero on a proper one.
9. Averaging the previous-pitch response without splitting by its result — four opposite reactions cancel and the effect looks three times smaller.
10. "Fewer swings after a whiff just means the pitcher deliberately wastes one" — the pattern survives on pitches that looked like strikes; rejected.
11. "Within-game memory is really just prior matchup familiarity" — 84% survives controlling for past encounters (ball-recognition being the one exception).
12. "Batters learn to judge swings over repeated times facing a pitcher" — it was pitcher fatigue. Learning shows up only in contact.
13. "Contact should respond to zone direction too" — it does not, at all. Trajectory similarity only.
14. "The swing responds to where the pitch actually went" — perceived direction at decision time is five times stronger.

**About umpires**
15. "The call-stage sequence effect is all just the umpire's zone of the day" — most of it survives that control. (I got this backwards in one early comparison and corrected it.)
16. "Batters read the umpire's zone of the day and adjust their swings" — calls made to *other* batters have zero effect on swings. Batters respond only to calls they received themselves. (Though section 7 shows the value of those own calls depended on the umpiring regime.)
17. "The umpire-memory effect is an artifact of obvious pitches" — no: its practical effect on calls is on borderline pitches (though the logit-scale shift is not larger there; the earlier "30× per pitch" figure was mostly p(1−p) arithmetic).
18. "The count changes the shape of the zone" — only its size.
19. "The gambler's fallacy is strongest on borderline pitches" (original paper) — not in this data.
20. "The odd post-whiff pattern in 2026 final calls reflects challenge behavior" — challenge rates were ordinary. It was overfitting.
21. "ABS won't affect the swing stage" (my pre-registered guess) — wrong. Batters were learning from calls too.

**Data traps**
22. "Drop pitches with missing physics" — dropping them breaks the PA sequence. This was a bug in my earlier study; now they are flagged and kept.
23. "Savant's recorded call = the umpire's call" — from 2026 it is the *post-challenge final* call. The umpire's original call must be reconstructed by undoing overturns.
24. "The ABS zone is judged by the center of the ball" — it is the edge of the ball.
25. "Location coordinates mean the same thing every season" — 2026 measures at the middle of the plate, earlier seasons at the front edge. Unnoticed, this silently corrupts every cross-season comparison.
26. "Extreme patterns in surface corners are real effects" — artifacts of a plotting bug plus tiny cells; they vanish under a minimum-sample rule per cell.
27. "Baserunning events (steals etc.) distort results and must be excluded" — behavior does differ sharply, but the overall conclusions move 1–2%; blanket exclusion creates its own selection bias.
28. "Speed this up with a GPU or more threads" — the models used here support neither on this machine. Solved with four-way parallelism over handedness groups.
29. "Refresh player covariates to the evaluation season" — the individual effects already encode how the player moved since training, so swapping in newer stats counts the same information twice. The damage is worst for the best-known players — that signature is how the bug was caught. Player covariates must stay frozen as defined at training time.

---

## 11. Next steps

- Feeding each batter's own decision point back into the baseline
- Individual differences in sequence susceptibility — which batters get set up, and which pitchers do the setting
- Susceptibility by component: a scalar multiplier can only measure *how much* a batter responds, not *in which way*. A batter who commits early might swing at front-door pitches and spare back-door ones — errors that cancel in a single multiplier. The proper test (seen-direction component vs memory component, correlated with the decision point) has not been run yet.
- Release-point information in the sequence: whether two pitches already looked different out of the hand (release separation as a third timepoint alongside decision point and plate), and whether pitchers whose release scatters across pitch types get sequenced against differently
- The post-contact stages: foul vs in play, exit velocity and launch angle — including how pitch speed and late break translate into contact quality, and what separates batters who still produce good contact from a late decision point (a contact-quality map over decision point × swing speed)
- Tying all stages into expected runs — "the value of this pitch in this situation"
- Then auditing baseball's received wisdom with those run values: the setup pitch, the 0-2 waste pitch, the high fastball that works even when everyone knows it is coming, shortening up with two strikes

## 12. Repository layout and running

- `R/` shared functions; `scripts/` numbered in research order (01 data prep → 02 swing baseline → 03 swing sequence → 04 whiff → 05 calls → 06 ABS & direction → 07+ follow-ups)
- Run with `./run_all.sh <script prefix>` — logs in `output/logs/`, tables in `output/tables/`, figures in `output/figures/`
- Detailed numbers and model specifications live in the headers of each script and in `output/tables/`
