# Pitch Sequence Research

*한국어 버전: [README.ko.md](README.ko.md)*

**The question in one sentence:** when you already know everything about the incoming pitch — its location, speed, movement, the count, and who the batter, pitcher and catcher are — **do the pitches that came earlier in the plate appearance tell you anything more about the outcome?** Do baseball's old intuitions about "setting up" a pitch, tunneling, and changing a hitter's eye level actually show up in the data; if so, how large are they, and in whose head do they live — the batter's or the umpire's?

The data is MLB Statcast (Baseball Savant) pitch tracking for 2023–2026, roughly 700,000 pitches per season.

---

## 1. Why this approach

### Starting from a failed attempt
This project's starting point is the author's own earlier study (a guided independent study at Nagoya University): a deep-learning model (LSTM + player embeddings) fed raw Statcast columns to predict a seven-class pitch outcome. Two things went wrong:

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
- "Does the sequence help?" is always measured **on top of the best possible sequence-free model.** A weak baseline inflates sequence effects — which actually happened once (see section 9).

---

## 2. The baseline: predicting as well as possible without the sequence

Measuring a sequence effect requires first predicting swing/call/contact as well as the current pitch alone allows. This produced the project's second key discovery.

**The batter decides about 0.2 seconds before the ball arrives.** So instead of the ball's final location, the model uses **where the ball would have ended up if it kept going the way it looked at decision time** (the projected location) and **how much it actually broke after that** (late break). This split improved prediction substantially. In other words, the swing responds not to where the ball went but to where it *looked like it was going* at the moment of commitment. For one pitch in seven, those two disagree about whether the pitch is in the zone — that gap is the quantitative expression of why breaking balls work.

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

- **The response flips with the previous pitch's result.** After a whiff or a foul, a nearly identical-looking pitch draws *more* swings (up to +10 points after a foul), while a different-looking one draws fewer. After a taken ball, the same pitch again gets taken again. Average these opposite reactions together and they nearly cancel — an early version of the analysis fell into exactly that trap.
- **The batter's memory is indexed by "did it look similar at decision time."** Where the ball ended up at the plate is secondary.
- **Direction is also perceived direction.** After a ball, a pitch that *looks* like it is coming back toward the zone draws extra swings; whether it actually did barely matters. The swing decision runs entirely on decision-time visual information.
- **In-game learning is real.** The effect of pitches seen in earlier PAs survives after controlling for past encounters in other games — it is learning within the game, not prior familiarity. One exception: the belief "this pitcher's X is a ball" does carry across games.
- **The swing changes across repeated times facing a pitcher turned out to be pitcher fatigue,** not batter learning: it disappears once the pitcher's pitch count is controlled.

## 5. What the contact (whiff) stage shows

Whether a swing connects follows completely different rules from whether to swing.

- All that remains is the **memory of pitches swung at.** Pitches merely taken contribute nothing to contact. The body learns only from swings.
- **Tunneling is measurable in contact:** a pitch that tracks a remembered swung-at pitch until decision time and then separates at the plate adds a few points of whiff; a pitch identical all the way is hit *better*.
- **Zone direction is completely irrelevant.** The swing decision cares whether the ball is coming toward the zone; contact cares only about trajectory similarity. (At one point this was understood backwards and later corrected.)
- **Facing the pitcher again improves contact.** This survives the pitch-count control — genuine learning, and the only stage where repetition itself shows up as learning.

## 6. What the umpire stage shows

- The count changes the **size** of the zone, not its shape. The zone widens in hitter-friendly counts and shrinks in pitcher-friendly ones.
- The best extra predictor of a call is not the batter's own sequence but **the calls this umpire has already made in this game** — including to other batters. "Today's zone" is real, and it operates almost entirely **on borderline pitches** (per pitch, about 30× the effect on obvious ones).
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

In 2026 MLB introduced the ABS challenge system (appealing a call to the robot zone). Effects that come from the umpire should shrink; effects that live in the batter's own memory should stay — a chance to test the whole account at once.

- **The "today's zone" effect halved.** Strikingly, it halved even in the umpire's *original* calls, before any challenge — consistent with umpires anchoring less on their own previous calls merely because they can be challenged.
- **The contact stage did not move at all.** The umpire plays no part there, so this null is the experiment's control group.
- **The surprise: the batter's swing-sequence effect shrank too.** Tracing it down, the drop comes precisely from **responses to a previous pitch that was a call** (ball or called strike) — in 2026 those responses essentially vanish, while the response to a previous foul, where no call is involved, did not move. Interpretation: the batter had been learning "today's zone" from the calls in their own plate appearance, and ABS cut that channel. Batters, too, were consumers of umpire information.
- Along the way, a result claiming "the sequence effect disappears entirely in post-challenge final calls" turned out to be one model term overfitting; corrected, the effect is **reduced but still there.**

---

## 8. When does the batter decide? (ongoing)

- Pinning the decision point at "X seconds before arrival" versus "X feet in front of the plate": **distance wins.** The decision is anchored to the ball's position, not to a clock.
- But slow pitches are watched **longer by either measure** before the commitment — neither fixed rule is complete. A rule where the decision distance varies with pitch speed is being tested now.
- **Batters genuinely differ in their decision point** (one season's estimate holds up the next season). So far it is nearly unrelated to bat speed — the prior guess "fast bat = can wait longer" is not supported. Its relation to the ability to move the contact point (inside-out / pull adjustments) is being tested.

---

## 9. Hypotheses and assumptions we discarded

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
15. "The call-stage sequence effect is all just the umpire's zone of the day" — most of it survives that control. (One early comparison got this backwards and was corrected.)
16. "Batters read the umpire's zone of the day and adjust their swings" — calls made to *other* batters have zero effect on swings. Batters respond only to calls they received themselves. (Though section 7 shows the value of those own calls depended on the umpiring regime.)
17. "The umpire-memory effect is an artifact of obvious pitches" — the opposite: it is concentrated on borderline pitches.
18. "The count changes the shape of the zone" — only its size.
19. "The gambler's fallacy is strongest on borderline pitches" (original paper) — not in this data.
20. "The odd post-whiff pattern in 2026 final calls reflects challenge behavior" — challenge rates were ordinary. It was overfitting.
21. "ABS won't affect the swing stage" (our pre-registered guess) — wrong. Batters were learning from calls too.

**Data traps**
22. "Drop pitches with missing physics" — dropping them breaks the PA sequence. This was a bug in the earlier study; we flag and keep them.
23. "Savant's recorded call = the umpire's call" — from 2026 it is the *post-challenge final* call. The umpire's original call must be reconstructed by undoing overturns.
24. "The ABS zone is judged by the center of the ball" — it is the edge of the ball.
25. "Location coordinates mean the same thing every season" — 2026 measures at the middle of the plate, earlier seasons at the front edge. Unnoticed, this silently corrupts every cross-season comparison.
26. "Extreme patterns in surface corners are real effects" — artifacts of a plotting bug plus tiny cells; they vanish under a minimum-sample rule per cell.
27. "Baserunning events (steals etc.) distort results and must be excluded" — behavior does differ sharply, but the overall conclusions move 1–2%; blanket exclusion creates its own selection bias.
28. "Speed this up with a GPU or more threads" — the models used here support neither on this machine. Solved with four-way parallelism over handedness groups.

---

## 10. Next steps

- The speed-dependent decision rule and its relation to contact-depth adjustment (running)
- Is memory "the single most similar pitch" or "an accumulated count of exposures"? (running)
- Strengthening individual effects for rookies / low-sample players with prior-season covariates
- The post-contact stages: foul vs in play, exit velocity and launch angle
- Tying all stages into expected runs — "the value of this pitch in this situation"

## 11. Repository layout and running

- `R/` shared functions; `scripts/` numbered in research order (01 data prep → 02 swing baseline → 03 swing sequence → 04 whiff → 05 calls → 06 ABS & direction → 07+ follow-ups)
- Run with `./run_all.sh <script prefix>` — logs in `output/logs/`, tables in `output/tables/`, figures in `output/figures/`
- Detailed numbers and model specifications live in the headers of each script and in `output/tables/`
