# Motivation Chain

## Working Hypothesis *(draft — updated after Q1)*
Extra senses experienced alongside speech—beyond plain text or passive 1-fps video—do not create grammar on their own, **but** can speed up early word learning, help filter messy real-world experience, unlock non-visual physical concepts, and leave behind stronger representations in the remaining senses once removed (if the learning objective avoids cross-modal interference).

> **Three lenses to balance as we go:** Developmental grounding · ML architecture & experiments · Interpretability

---

## Q1 · Senses *(answered)*
> **Are extra senses even needed for language, which ones exist beyond text + passive video, and what do they actually add?**

### What we found

#### 1. Are extra senses strictly needed?
- **No.** Children born blind, severely paralyzed, or without arms still reach fluent grammar and rich meaning (and touch alone can carry full grammar in ProTactile).
- **What *is* strictly needed:** early accessible language (missing it breaks grammar even with 100% intact vision and bodies) + human grammatical biases (fully embodied dogs and apes cap out at concrete nouns / 2-year-old commands).

#### 2. Which senses get dropped by `text + 1-fps video`?
14 distinct biological channels get left out:
- **Vision & attention:** stereo 3D depth, continuous motion, blurry-to-sharp visual growth, lens focus, surprise/arousal gating
- **Audio & speech:** physical impact sounds, 3D two-ear spatial audio, varied infant-directed speech melody, sub-second babble turn-taking
- **Body & internal state:** 4 types of skin touch, joint/weight proprioception, inner-ear gravity, active motor commands (*I moved* vs. *the world moved*), and **interoception** (internal feelings like heartbeat/comfort/distress—dominating ~9% of English words and most emotion words)

*(Dataset reality check: no 2026 dataset captures all of these alongside real infant speech.)*

#### 3. What do extra senses actually add?
- **Early speed:** Missing vision slows early vocabulary by ~7.5 months even when parents talk just as much.
- **Active filtering in 0–21 mo (not passive side-channels):** Short arms isolate one held toy; watching hands beats gaze-following for attention; consistent 3D space anchors word binding; aligned touch, sound-motion synchrony, and varied voice melody help slice words out of speech; pre-label pointing/initiation pulls timely labels. Most scaffolds then fade around age 2 as syntax and overhearing take over.
- **Non-deducible physical facts:** Arbitrary surface facts (like exact animal colors) and non-visual properties (hardness, friction, elasticity, unspoken pain).
- **What they *don't* solve alone:** Verbs, mental states (*think/know*), and abstract words (9/10 muted natural baby-video moments are unguessable; 0% of clear moments are verbs).
- **In ML, *how* you use them flips the result:** Standard VLMs on static 1-fps images fail on real baby video and often *hurt* grammar. Cross-modal prediction beyond static frames (continuous video motion, `MJEPA` audio↔video, raw speech+vision, tactile video) genuinely strengthens representations—even after the extra sense is unplugged at test time.

### Bottom line
Extra senses aren't required for language or grammar, **but** they speed up early acquisition, actively clean up messy scenes and speech before syntax kicks in, unlock non-visual physical concepts, and—when used via cross-modal prediction rather than naive captioning—strengthen the remaining senses even after they're removed.

### Key insights

1. **Where the real gain actually lives**
   - Human deprivation evidence and multimodal ML both push against extra senses raising adult grammar or overall language ceilings.
   - The defensible upside is narrower and sharper: **early learning slope**, **filtering messy continuous streams**, **non-visual physical concepts**, and **cue-removed transfer** (stronger remaining senses after unplugging the extra one).

2. **Traps, shortcuts, and myths to avoid**
   - Treating extra senses as clean passive labels bolted onto 1-fps images fails or cheats (`BabyLM`, `EgoBabyVLM`).
   - Several "embodied" datasets leak the answer (`Nymeria` text was written by annotators reading 3D skeletons; `TVL`/`Touch100k` text came from GPT-4V looking at RGB photos).
   - Two popular developmental assumptions are false: babies do **not** do sub-50 ms audiovisual binding (actual window: ~350–666 ms) and do **not** do textbook Bayes fusion before age 8–10.

3. **The open ML gap**
   - **Standard baby VLMs** (`EgoBabyVLM`, `BabyView` scaling, `BabyLM`) use 1-fps frames + flat transcripts, struggle near chance, and hurt representations when cues are removed (modality laziness / interference).
   - **Cross-modal self-supervised prediction** (`MJEPA` audio↔video, continuous video motion) *does* yield cue-removed gains—and rich signals like **continuous motion, head IMU, impact sounds, and prosody** are already sitting unused inside real infant data (`BabyView`), never yet connected to language acquisition.

4. **Language abilities can move in opposite directions**
   - Because extra senses can *help* early vocabulary speed and physical meaning while *hurting* grammar, collapsing language acquisition into a single blended score can hide what is actually happening.

---

## Q2 · Measurement *(answered)*
> **How is language acquisition measured in babies, adults, and different ML models/architectures—and what does each test capture or miss?**

### What we found

#### 1. How humans are measured (babies → kids → adults)
You can never inspect a person's language knowledge directly—you always measure a noisy behavior filtered through whatever else their body and brain can do at that age.

- **Pre-verbal babies (0–18 mo):** Since babies can't follow instructions or talk, researchers measure involuntary reactions: pacifier sucking changes (speech-sound discrimination), head turns toward a speaker (`HPP` / `CHT`), looking longer when a word–object pairing breaks (`Switch task`), millisecond eye shifts between two pictures when hearing a word (`Looking-While-Listening` / `LWL`), pupil dilation (surprise/effort), and passive brain signals (`EEG` mismatch/semantic `N400` responses, cortical tracking of speech rhythm, `fNIRS`).
- **Toddlers & home life (8–36 mo):** Measurement splits into three tools that often disagree:
  1. **Parent checklists (`MacArthur-Bates CDI` / `Wordbank`):** Great for capturing broad home vocabulary over months, but parents struggle to judge what babies *understand* (often reporting zero words even when eye-tracking catches 6-to-9-month-olds looking at named objects), hit ceilings around 30 months, and flag many "late talkers" who catch up on their own.
  2. **Clinician lab tests (`PPVT`, `Bayley`, `Mullen`, `PLS`):** Hard for under-2s to even complete, miss over half of early delays (`Bayley-III`), and carry strong cultural/SES norming bias (`PPVT`).
  3. **Natural home transcripts & wearable audio (`CHILDES`, `MLU`, `LENA`):** Show real everyday usage, but `LENA` automated counts poorly detect actual back-and-forth conversational turns and tell you nothing about vocabulary or grammar richness.
- **Preschoolers to school-age (2–10+ yr):** Tests shift to productive rules and meaning: inventing plurals for made-up words (`Wug test`), figuring out novel verb roles from sentence structure (*syntactic bootstrapping*), acting out sentences with toys, judging whether a puppet described a scene truthfully (`Truth-Value Judgment`), mental-state verbs (*think/know*), and pragmatic implicatures (*"some"* vs. *"all"*).
- **Adults & L2 learners (and why measuring babies is fundamentally different):** Adults can give explicit grammar ratings, answer prompts, repeat sentences, and do speeded reading or eye-tracking (`Visual World`). Even in adults, untimed explicit grammar tests tap conscious school-rule knowledge differently from fast, timed reactions. With babies, you can't ask explicit questions—you have to read subtle, low-demand signals across **trajectories over time** (velocity and acceleration), because two toddlers with the exact same vocabulary at age 2.5 can diverge dramatically by kindergarten depending on how fast they are accelerating.

**Four surprises from human measurement**
- **Group signal ≠ individual reliability:** Classic infant looking paradigms reliably detect an average effect across a group of babies, yet when you retest the *same* babies days later, individual scores barely correlate—and roughly 4 out of 10 babies flip their preference direction completely.
- **Looking at the right picture can still be a shortcut:** In `LWL`, babies can look at the *bunny* when hearing *"bunny"* simply because they know the *other* picture (*sock*) is **not** a bunny (mutual exclusivity). Neither parent reports nor lab eye-tracking is a clean "ground truth."
- **Apparent "failures" are often just test-format load:** 14-month-olds can hear the difference between *bih* and *dih*, yet fail to distinguish them when also trying to bind them to new objects; 9-month-olds show a semantic brain response (`N400`) when their *mother* names an object live, but nothing with a stranger; 5-year-olds who look like they fail *"some vs. all"* on a harsh right/wrong test match adults once given a 3-point reward scale (they were just being polite/tolerant!).
- **One score hides separate skills:** By early school age, phonology, vocabulary, grammar, pragmatics, and grounded meaning split apart cleanly—clinical consensus (`CATALISE`) explicitly warns against collapsing language into one number.

#### 2. How ML models are measured—and why architecture complicates everything

**A. Text & speech models**
- **Text (`BabyLM` 2023–2026, `BLiMP`, `Zorro`, `SyntaxGym`, `EWoK`, `COMPS`, `Entity Tracking`):**
  - **Surface grammar is cheap:** Child-scale text models (`10M–100M` words) pick up most minimal-pair grammar (`BLiMP`, `Zorro`) fast, approaching huge-LLM ceilings.
  - **Grounded physical/spatial world knowledge & state tracking stay hard:** Those same models hover near random chance on `EWoK` (physical/spatial/material relations) and collapse on `COMPS` when distractors sit closer to the property, or on `Entity Tracking` once trivial unchanged-state shortcuts are stripped out.
  - **Accuracy ≠ human-likeness:** In `BabyLM 2026`, standard NLP accuracy and human/cognitive alignment scores (reading times, `AoA` word-learning curves, `Brain-Score`) were **statistically uncorrelated**—forcing organizers to stop using human-likeness to decide leaderboard winners. And `AoA` curves show a stark gap: text-only LMs learn high-frequency function words (*the, of, to*) first, while children learn concrete social/object words (*mommy, ball, dog*) first.
- **Speech (`ZeroSpeech`, `SALMon`, `Spoken StoryCloze`, `VG-HuBERT`):**
  - Evaluates a clean ladder from phonetics (`ABX`) → words (`sWUGGY`) → syntax (`sBLIMP`) → lexical similarity (`sSIMI`) → causal story coherence (`S-StoryCloze`) → non-verbal acoustic grounding (`SALMon`, e.g., matching a doorbell sound to *"who's at the door?"*).
  - Even huge discrete-unit speech LMs stall near chance on acoustic-semantic alignment (`SALMon`) and causal story endings because quantizing speech throws away prosody and world grounding—whereas pairing raw speech with vision (`VG-HuBERT`) causes word boundaries to emerge inside attention heads that speech-only models never find.

**B. VLMs, baby-video, and embodied/tactile models**
- **Developmental VLMs (`DevBench`, `BabyLM Multimodal`, `CVCL`, `EgoBabyVLM` / `Machine-DevBench`, `BabyVLM` / `DevCV Toolbox`):**
  - `DevBench` compares model response patterns directly against child and adult distributions, but has small trial counts and heavy out-of-vocabulary mismatch for baby corpora.
  - `EgoBabyVLM` fixes that with corpus-matched `Machine-DevBench`, exposing the real wall: in natural infant video (`BabyView`), only about 1 in 8 utterances strongly aligns with what's on screen, so standard contrastive (`CLIP+`) and generative (`LLaVA`) VLMs collapse near 50% chance.
- **Compositionality, relations, video/verbs, and physical/tactile meaning:**
  - `Winoground`, `SugarCrepe`, `What'sUp` (spatial prepositions), `MMVP`, and `BlindTest` show modern VLMs are strongly object-centric and bad at word order, spatial relations, and translating visual geometry into text.
  - `ActionBench` (reversing video or swapping antonym verbs like *picking up* vs. *putting down*), `EgoSchema` (long-horizon egocentric video), and `PhysBench` (everyday physics) leave frontier VLMs near chance or far below humans.
  - In touch/material learning, `Octopi` (telling visually identical avocados apart by squeezing) and `VTV-LLM` (dynamic hardness/friction/elasticity from tactile video) expose true non-visual physical semantics where frontier vision models collapse.
- **Cue-removed transfer (unplugging the extra sense at test time):**
  - Across `BabyLM`, `EgoBabyVLM`, and `Zhuang et al.`, standard multimodal training almost never improves—and frequently *degrades*—unimodal text grammar and vision.

**C. Why comparing different architectures fairly is a minefield**
- **Causal LMs vs. Masked LMs (`BERT`/`RoBERTa`):** Causal LMs give exact left-to-right sentence probabilities. Masked LMs don't—scoring them by masking one token at a time (`PLL-original`) leaks the rest of a split rare word, inflating OOV scores (a bug that even `BabyLM 2025`'s rewritten pipeline accidentally reintroduced after fixing it in 2024!). Even subword tokenization splits bias minimal-pair scores, and standard length normalizations don't cleanly fix it.
- **Prompting vs. direct probability ("auxiliary task demands"):** Asking a small or early-stage model to answer a prompt or generate text tests *two* things at once (language knowledge + formatting/instruction following). Direct probability comparisons (`Hu & Levy`, `Hu & Frank`) reveal real competence much earlier in training and at smaller scales, avoiding fake "sudden emergence" cliffs.
- **Embedding-only / contrastive / JEPA models (no language head):** You can't run text-only grammar benchmarks on them directly. If you attach a frozen linear probe, it can wildly underestimate non-linear/unnormalized encoders (`V-JEPA` jumps massively just by switching from average-pool linear probing to an attentive probe); if you attach a trained language decoder, you can no longer tell whether the multimodal backbone or the newly trained decoder learned the skill unless you control against matched unimodal/random backbones.
- **Discrete speech units:** Token perplexity is strictly incomparable across different frame rates or unit tokenizers.
- **Tiny implementation bugs flip rankings:** `BabyLM 2024` had a default tie-breaking bug that inflated masked LMs on `EWoK` by ~10 points; `DevBench` has a task (`WAT`) that outputs the exact same score for every model and an infant task (`VOC`) where a *randomly initialized* `OpenCLIP` beats trained `CLIP` and `CVCL`.

#### 3. Six ways benchmarks secretly cheat, break, or fool us
1. **Blind unimodal shortcuts:** Text-only commonsense/grammar models beat 17 top `CLIP` models on 9 of 10 classic compositionality tests (`ARO`, `CREPE`, `VL-CheckList`) just by spotting ungrammatical foils (*"the grass is eating the horse"*), until `SugarCrepe` debiased them; on `BabyLM` VQA, removing the image barely lowered scores.
2. **Single-frame & RGB visual shortcuts:** A probe looking at just **one single frame** (`ATP`, `Singularity`) beats multi-frame temporal models on classic video benchmarks (`MSR-VTT`, `How2QA`). Similarly, in tactile benchmarks (`TVL`, `Touch100k`), ~90% of touch labels were generated by GPT-4V looking at *RGB photos*, letting vision-only models guess texture from sight instead of truly requiring touch.
3. **Task-template overfitting & judge circularity:** Instruction-tuning a compact baby model (`BabyVLM-V2`) makes it beat GPT-4o on object counting, yet it collapses to near-chance on structurally similar held-out tasks (`LWL`, `Subitizing`). Using an LLM/VLM both to generate/filter eval items and to judge answers introduces circular self-preference bias.
4. **Endpoint & S-curve mirages:** Comparing only final checkpoints hides sample efficiency (slope), early acquisition order (`AoA`), and forgetting. Worse, counting discrete mastery thresholds creates fake "vocabulary spurts" or "sudden stage jumps" even when underlying continuous learning is smoothly slowing down (proven mathematically by `McMurray`, seen in `Evanson et al.`, and reproduced in Nursery's own `U6` audit).
5. **Online readout masquerading as learned grounding:** Scoring higher while an extra sense is *plugged in* at test time doesn't prove the sense helped the model acquire language—the model may just be reading the live cue directly. Separating the two requires a **2×2 training-cue × test-cue-withdrawal** design plus time-shifted cue controls (and auditing per-modality overfitting).
6. **What almost every ML benchmark completely leaves out:** Nearly all ML tests are **passive, static, English-only multiple choice**. They miss **interactive communication** (conversational repair happens roughly every 1.4 minutes across 12 human languages), **active pointing/questioning**, **delayed retention vs. instant fast-mapping** (24-month-olds fast-map easily yet forget 5 minutes later without ostensive reinforcement), **bilingual conceptual vs. total vocabulary**, and **signed languages** (where deaf toddlers shift gaze ~16×/min rather than staring at the object while being named).

*(Quick reality check on what **Nursery** currently measures vs. misses: Phase 2 `U1–U6` already avoids many of these traps—disaggregated clip-count learning curves, hard minimal-pair foils, straddling-noun non-visual mass tests, exact-chance bag-of-words negation, shuffled-body controls, `Nursery-BLiMP`, cue-removed checks, and an explicit S-curve artifact audit—but it is still confined to a small synthetic 630-clip domain [76 nouns, 5 actions, 2 mass words] with low statistical power on `Wordbank`/`VP-Swap`, no spatial relations or raw speech/interaction, and body cues currently acting only as an online readout rather than shaping visual representations.)*

### Bottom line
There is no single "ground truth" test of language acquisition—in babies or in machines. Every test only sees one slice of language through the bottleneck of its task format, architecture readout, and shortcuts; real measurement requires **separating distinct language skills**, **tracking continuous learning trajectories over matched experience** (not just final snapshots), **checking what survives when extra senses are unplugged**, and **proving blind or single-frame shortcuts can't solve the test**.

### Key insights

1. **No single score can capture "language acquisition"**
   - Human clinical science and ML benchmarks agree: phonetics, vocabulary, grounded physical/spatial meaning, syntax, pragmatics, and human-likeness diverge sharply (and in `BabyLM 2026`, NLP accuracy and cognitive alignment don't even correlate).
2. **Test format and architecture readout can fabricate—or erase—competence**
   - High-demand tasks (prompting, open generation, harsh binary judgments) systematically hide early competence in both babies and small models; meanwhile, scoring bugs (`PLL-original`, tie-breaking, weak linear probes vs. attentive probes, or decoder leakage) can flip cross-architecture rankings completely.
3. **Trajectories (slope, `AoA`, retention, and stability) measure something endpoints cannot**
   - Final accuracy can't tell you how efficiently a model learned, which words it learned first, whether it forgot them, or whether an apparent "spurt" is just a threshold artifact. And clustered test items (multiple trials per video/episode/word) make naive error bars dangerously overconfident.
4. **Shortcuts are the default unless explicitly engineered out**
   - Unimodal text priors, single-frame appearance bias, RGB-derived touch labels, mutual-exclusivity distractors, and live test-time cue readouts routinely fake "grounded language understanding"—making blind baselines, single-frame/shuffled controls, non-visual minimal pairs, and **2×2 cue-withdrawal** tests non-negotiable.
5. **Passive English benchmarks are only one corner of acquisition**
   - Almost all current ML evaluations measure static offline recognition in English, leaving out interactive turn-taking, repair, delayed retention, cross-linguistic morphology, and non-spoken modalities—a clear boundary to stay honest about.

---

## Q3 · Input & Architecture *(answered)*
> **When you have extra senses (sight, sound, touch, gaze, body movement), how should they actually enter a brain or an AI model? Do you keep each sense in its own separate pipe, dump them all into one shared model, or do something in between? Why do most existing multimodal models break—and what can you expect to emerge on its own versus what has to be built in?**

### What we found

#### 1. How the human brain actually handles multiple senses
The brain rejects *both* extremes that AI papers usually argue about—it neither mashes raw senses into one soup at the start, nor locks them in separate rooms until the very end.

- **Each sense keeps its own home base, while other senses gently nudge it.**
  Your seeing area stays focused on seeing, and your hearing area stays focused on hearing—they don't blur into one generic layer. Early cross-sense links act more like a **nudge or volume knob** than a merger: for example, a light touch on your skin can tap your hearing area into a sharper rhythm so you catch a faint sound better (without turning your hearing area into a touch map), and a sound off to your left can tap the outer edge of your visual area to pull your eyes over.
- **Meaning lives in both the senses *and* a shared meeting place.**
  If you only grouped things by how they look, you'd get fooled—a *pear* looks more like a *light bulb* than like a *pineapple*, and you never witness all the facts about a *bird* (flying, singing, laying eggs) at the exact same second. So the brain links its separate sensory areas to a shared conceptual hub, paired with a control system that pulls up whichever detail fits the moment (like finger movements when *playing* a piano vs. heavy weight when *moving* it).
- **Wiring comes early, but actual blending has to be learned.**
  Coarse long-range wiring is laid down first—at age 5, before a child can read, the wiring connecting their visual area to their language areas already predicts where their reading spot will form by age 8. **Yet being wired together at birth doesn't mean the brain blends senses yet.** Newborn kittens and newborn monkeys already have sight and sound landing on the exact same brain cells, but *none* of those cells actually combine them until the animal experiences sights and sounds happening together in the real world.
- **Why kids wait until age 8–12 to blend senses (the growing-body problem).**
  Imagine trying to calibrate two rulers while both rulers are constantly stretching. If you just average their measurements, you blur away the error signal telling you which ruler drifted. Because a child's hands, eyes, and head are constantly growing, kids don't average their senses like adults do. Instead, for each physical job, **one trusted sense acts as the teacher** that keeps another sense calibrated:
  - touch teaches vision how big things really are;
  - vision teaches touch about angles and teaches hearing about where things are in space;
  - hearing teaches vision about timing.
  Even adults don't blindly blend—they first infer whether a sight and sound actually came from the same event, and only combine them if they did.
- **The brain predicts ahead and subtracts its own movement.**
  By 6 months old, hearing a familiar sound already makes a baby's visual cortex expect what's about to appear. Whenever you move your eyes or hand, your motor system sends a quick internal copy of that command to your senses so you don't mistake *your own body moving* for *the room moving*. And instead of converting eye angle, head position, skin touch, and joint angles into one rigid master 3D map, the brain aligns them flexibly on the fly.

#### 2. How AI models take extra senses in (and the tradeoff behind each)
1. **Separate pipes that only meet at the finish line (`CLIP`, `ImageBind`):**
   Each sense gets its own encoder and only compares one final summary at the end. It's fast and modular (you can even align senses like motion and audio through vision without needing paired data for every combination), but the senses never interact in detail before being squished into one summary.
2. **Separate encoders plugged into a language model (`LLaVA`, `Flamingo`, `BLIP-2`):**
   A vision encoder feeds into a text model through a bridge. Controlled tests show that **image sharpness and encoder quality** matter way more than the exact bridge shape—*unless* the bridge compresses the image too aggressively, which wipes out fine spatial layout and small text.
3. **Dumping every sense into one shared model from step one (`Chameleon`, `Unified-IO`, `4M`):**
   Turning pictures, audio, and text into one shared token stream sounds clean, **but sharing all the weights causes training to blow up and hurts text quality**. Why? Text is crisp and sparse, while images and audio are dense and noisy—forcing them through the exact same weights makes them fight each other.
   **The fix that actually works:** let all senses *look at each other* (shared attention), while giving **each sense its own dedicated processing weights** (`MoMa`, `MoT`). Tests show that sharing even a single processing layer hurts.
4. **One sense predicting another in "idea space" (`JEPA`, `AV-HuBERT`):**
   No text-generation head required—one sense simply tries to predict a high-level summary of another sense.
5. **Fast, continuous body sensors (touch, motion, joint angles, head IMU):**
   Chopping smooth physical signals into coarse discrete "words" wrecks physical precision. Robotics and touch models work far better when they keep physical streams continuous and explicitly sync their different frame rates to real clock time.

#### 3. Why standard multimodal models break—and why cross-modal prediction works instead
Suppose you build a model that takes *both* video and body sensors, merges them, and tries to predict a spoken word. Why does it usually fail—especially when you unplug the extra sense at test time?

- **Problem 1: The lazy-learner trap.**
  Imagine two students turning in one shared homework sheet for one grade. As soon as the faster student gets the right answer, the grade is already 100%—so the slower student stops getting feedback and never learns.
  When two senses feed into one combined answer, whichever sense is easier or faster drives the error to zero first and **starves the harder sense of learning signal**. Tiny early leads snowball until the harder sense barely moves from random noise. Unplug the easy sense later, and the remaining sense is hollow.
- **Problem 2: Pulled sideways, overfitting out of sync, and the noisy-sense trap.**
  Even when both senses *do* get updates, the combined error often pulls the slower sense sideways (away from what makes it good on its own), and one sense starts memorizing the training data long before the other finishes learning. Worse, if you blindly crank up the weight on a lagging sense that is genuinely noisy, the model just memorizes noise and drags down the clean sense too.
- **Problem 3: Messy baby video breaks standard alignment and hurts grammar.**
  In real infant head-cam video (`BabyView`), nearly 9 out of 10 things parents say don't neatly match what's on screen at that exact moment. Standard image-text models assume every frame matches its sentence, so they spend most of training forcing unrelated sights and words together—and because pictures contain far more detail than short captions, the model learns to focus mainly on obvious objects (nouns) while ignoring actions and qualities. Worse, forcing a language model to caption noisy visual inputs **wrecks both the vision encoder and the model's text grammar**.
- **Why cross-modal prediction (`MJEPA`, `AV-HuBERT`) and teacher–student training actually survive unplugging:**
  1. **No peeking allowed:** When Sense A has to predict Sense B while Sense B is **hidden from the input** (or senses are randomly blacked out during training), Sense A *cannot* lean on Sense B as a shortcut. The only way to lower the error is for Sense A to genuinely learn every clue inside itself that predicts what Sense B is experiencing.
  2. **Predict high-level meaning, not raw pixels or sound waves:** Forcing one sense to reconstruct every raw pixel or sound wave of another wastes capacity on unpredictable background fuzz (and actually makes single-sense performance *worse*). Predicting a **high-level summary** ignores the fuzz, builds stronger representations that survive when you unplug the extra sense, and leaves language grammar untouched.
  3. **One big catch:** Even after strong pretraining, if you later fine-tune a combined answer head *without* randomly dropping senses out, the lazy-learner habit comes right back and cue-removed accuracy drops again.

#### 4. What emerges on its own vs. what hits a wall (and how our own Nursery model proves it)
- **Emerges naturally without hand-wiring:** Finding objects in a scene (`DINO`), tracking motion (`VideoMAE`, `V-JEPA`), and discovering spoken word boundaries inside raw audio when paired with vision (`VG-HuBERT`) all pop out from clean self-supervised objectives. *(Side note: the big claim that all vision and language models converge to one identical global geometry mostly shrinks down to matching close neighbors once you control for model size.)*
- **Hits a wall without built-in structure:** Tracking *which* quality belongs to *which* object (binding), telling forward actions from reversed ones (*picking up* vs. *putting down*) if you only look at jumbled frames, keeping multi-sense routers from collapsing onto one sense, ignoring messy room clutter without gaze or hand focus, and learning non-visual physical properties (weight, softness, friction).
- **Our own Nursery Phase 2 model is a live proof of this exact mechanism:**
  - *What we built in:* Separate vision, motion, and body pipes; a gaze close-up crop; soft routing; and a small language model.
  - *What emerged:* Words sorted themselves cleanly by sense (object names leaned on vision; actions and weight leaned on body), word-order negation worked, and **vision got much better at recognizing brand-new objects even after gaze was turned off**.
  - *Why turning off gaze kept the gain, while turning off body erased it:* The gaze close-up **shared the exact same projection weights** as the wide-angle camera—so gaze quietly acted as a *teacher* shaping the vision pipe! Meanwhile, the body pipe had completely separate weights and won action/weight questions by taking over the final combined answer (the exact lazy-learner trap). When we unplugged body, vision had never been taught anything by it.
  - *One physical limit to keep in mind:* An extra sense can only teach vision things that **actually leave a visible clue**. No model can stare at a motionless opaque cup and tell if it's heavy or light. What touch and wrist load *can* teach vision is how to read **visible motion clues** in silent video—like a heavy object lagging when lifted, accelerating slower, or making fingers press harder.

### Bottom line
Neither brains nor strong AI models smash raw senses through one shared pipe—nor lock them completely apart until the very end. What works in both is **keeping each sense's own weights separate**, letting one sense **teach or nudge another without letting it act as a test-time shortcut**, predicting high-level meaning instead of raw noise, and only expecting a sense to carry over what is actually observable once the extra cue is unplugged.

### Key insights

1. **Separate sense weights + cross-sense teaching beats flat merging.**
   - Both brains (separate sensory areas + childhood one-sense-calibrates-another) and AI (`MoT`/`MoMa`, `MJEPA`, `AV-HuBERT`) avoid interference and grammar damage by keeping each sense's processing weights separate while letting senses teach or nudge one another.
2. **Merging two senses into one answer creates a lazy learner.**
   - Whenever two senses feed a single combined prediction directly, the easier sense solves the problem first and starves the harder sense—leaving it empty when unplugged. Hiding the teacher sense from the input (or randomly dropping senses during training) is what forces real transfer.
3. **Predict high-level summaries, not raw pixels or captions, on messy data.**
   - On noisy baby video (~1 in 8 utterances aligned), standard captioning and 1-to-1 matching corrupt vision and grammar, while raw reconstruction wastes capacity on background fuzz. Predicting abstract summaries + flexible multi-moment alignment filters noise and transfers structure.
4. **Emergence isn't magic—it needs a few right-placed scaffolds.**
   - Object boundaries, motion, and spoken words emerge cleanly; binding, directional actions, cluttered-scene filtering, and stable routing stall without minimal built-in structure.
5. **Respect what's actually visible after unplugging.**
   - Touch and wrist load can teach vision to spot *lift-lag* or *grip-squeeze* in silent video, not the hidden weight of a motionless opaque cup.

---

## Q4 · Experiments *(answered)*
> **How do we prove a real sensory stream isn't leaking a hidden shortcut, and ensure every experiment tests a clear subproblem?**

### What we found

#### 1. How to prove a sensory stream is real—and not leaking a shortcut (The 5-Gate Proof)
One subtle trap surfaced across the whole literature: **statistical signal metrics alone cannot catch leakage.** Both information decomposition (`PID`) and cross-modal alignment (`JSD`) measure pure statistical dependence—so a leaked stream (like `Nymeria` narrations written by annotators viewing 3D skeletons, or `TVL`/`Touch100k` touch labels generated by GPT-4V looking at RGB photos) scores *higher* on them than real sensors.

Proving an extra sensory stream is genuinely informative requires clearing **five gates in order**:

1. **Data & label lineage audit:** Verify no train+test preprocessing leak (e.g., normalizers fit across the whole dataset), no target labels synthesized from another modality, and no episode, room, camera, or participant overlap across splits.
2. **Drift-safe temporal synchrony proof:** Do **not** use naive random frame shuffling (it destroys natural time smoothness and manufactures fake significance). Even **circular time-shifting fails** when two streams drift slowly over a recording (`Harris 2021`), because wrapping the end to the start creates an artificial cliff. Use **non-wrapping linear time shifts** (showing signal peaks cleanly at zero lag and decays at shifted lags) and **cross-session / cross-clip permutations**.
3. **Data-level information decomposition (`PID`):** Decompose what the extra sense contributes into **Redundancy** (shared with vision), **Uniqueness** (present *only* in the extra sense), and **Synergy** (unlocked only by combining both)—always *after* Gate 1 confirms the data isn't leaked.
4. **Model-level interaction tests (`EMAP`) + retrained ablations:** `EMAP` mathematically checks whether a multimodal model actually learned cross-modal *interactions* vs. simply adding two independent unimodal guesses. Because perturbing inputs to a *fixed* model creates physically impossible combinations when senses are coupled (`Hooker et al.`), always pair fixed-model attribution with **retrained ablations**.
5. **Prior-inverted & unseen-entity stress tests:** Break the background correlation at test time (unseen rooms, actors, families, or visually identical objects with different physical properties) so shortcut models collapse while genuine grounded learners survive.

#### 2. The control battery that stops you from fooling yourself
Classic ML postmortems show how easily strong teams fool themselves: **unfair hyperparameter tuning** erased famous architecture breakthroughs (`Melis et al.`); **unmatched backbones and augmentations** created 15 years of illusory metric-learning progress (`Musgrave et al.`); **seed and data-order variance** fabricated SOTA wins (`Bouthillier et al.`); and **even completely meaningless extra tokens** (ViT register tokens `Darcet et al.`, LM `<pause>` tokens `Goyal et al.`) boost accuracy purely by giving a Transformer extra scratchpad compute or regularization noise.

Six controls close those loopholes:

1. **Matched-marginal / yoked broken-alignment controls:** Keep the exact same sensor statistics, dimensionality, and compute while breaking true cross-modal timing—the ML equivalent of developmental psychology's **yoked controls** (where two babies receive identical sensory stimulation, only one contingently linked to their actions; `Held & Hein`, `Goldstein`, `Roseberry`).
2. **Placebo / noise-stream control:** Feed content-free noise or dummy tokens through the exact same extra-modality slot and prefix budget to prove gains come from real sensory information, not extra parameters or scratchpad compute. *(Pair this with per-stream monitoring so modality competition doesn't cause false negatives in the other direction.)*
3. **2×2 Training-Cue × Test-Cue-Withdrawal factorial:** Separates "the extra sense acted as a live test-time crutch" from "the extra sense durably shaped representations in the remaining sense."
4. **Blind unimodal, single-frame (`ATP`), and word-order controls:** Proves neither text-only priors nor single static frames can solve the task.
5. **Symmetric backbones, tuning, exposure clock, and full factorial cells:** Identical visual backbone, identical splits/seeds, symmetric dev-only hyperparameter search, curves plotted against **unique recorded experience** (not repeated epochs), and testing every subset (`V`, `V+G`, `V+B`, `V+G+B`) instead of ablating components one-by-one after tuning only the full model.
6. **Entity-, room-, and family-disjoint splits + locked protocols:** Splitting by clips instead of subjects or rooms cuts error rates artificially (`Saeb et al.`, `EPIC-KITCHENS` seen vs. unseen kitchens).

#### 3. Breaking a big hypothesis into clean, falsifiable subproblems (and honest stats)
Because complex ML systems bundle many moving parts at once (the **Duhem–Quine** trap—when a full system fails, you don't know *which* part broke), strong inference (`Platt`) requires climbing a **5-rung modular ladder** where each rung falsifies one clear sub-question:

1. **Stream reality:** Does the extra sense pass lineage, lag-curve, and non-redundant information checks?
2. **Clean-regime mechanism:** Does it produce a clean double dissociation in a controlled sandbox (helping the right words/properties, leaving unrelated ones alone)?
3. **Controlled degradation bridge (0% → 100%):** How does it behave as you smoothly dial up alignment shuffling, sensor noise, or timing jitter (like `EgoBabyVLM`'s 0–100% shuffle sweep)? This bridges clean synthetic worlds to messy real video and pinpoints the exact failure threshold.
4. **Naturalistic unseen-entity transfer:** Does it hold on real noisy recordings across unseen rooms, objects, speakers, and families?
5. **Cue-removed shaping & grammar safety:** Does the gain survive unplugging the extra sense—without degrading unimodal vision or language grammar?

**Four statistical guardrails so you know if a rung truly passed or failed:**
- **Check power (`MDE`) upfront:** Most small benchmarks can't even detect realistic gains (`Card et al.`); know your minimum detectable effect *before* interpreting small-split results.
- **Pair items & adjust for clustering:** Multiple trials from the same clip, object, or family are correlated—naive error bars can be up to 3× too narrow (`Miller 2024`). Combine paired cluster-adjusted intervals with **stratified bootstrap / IQM** across seeds (`Agarwal et al.`).
- **Separate exploratory from locked confirmatory runs:** Use multiple-comparison correction and lock pass/fail criteria before touching the held-out split to avoid the *Garden of Forking Paths* (`Simmons et al.`, `Gelman & Loken`).
- **Don't confuse "not significant" with "no effect":** On null controls (shuffled-body, placebo, or grammar preservation), use **equivalence testing (`TOST`)** paired with **Bayes Factors** (`Lakens`, `Dienes`) to distinguish genuine *evidence of absence* from underpowered noise.

#### 4. Real infant-video traps—and three big catches inside Nursery's own Phase 2 audit

**Traps specific to real infant egocentric video (`BabyView`, `SAYCam`, `Yu & Smith`):**
- **Backward reactive-gaze leakage:** When a parent says *"look at the ball!"*, the baby shifts gaze *after* the word starts (~300–1,800 ms later). Any bidirectional or centered time window around an utterance lets the model read **post-word reactive gaze**—leaking the target word backward in time. Real streams require **strictly causal pre-onset encoders** plus lag-direction checks.
- **ASR silence hallucinations & crop clipping:** Whisper hallucinates plausible phrases on silent or babble audio (`Careless Whisper` found ~1.4% hallucinated transcriptions even on clean adult speech, and babble rates are far higher), while standard square center-cropping clips away toys held at the bottom of a baby's head-cam frame (`Tan et al.`).

**Three concrete vulnerabilities our Q4 audit uncovered inside Nursery Phase 2:**
Nursery's existing fairness harness already does a lot right (identical splits/seeds/backbones, zero-web-data `babyview-dino-vitb16`, straddling-noun mass tests, exact-chance BoW negation, shuffled-body controls, MDE & S-curve audits). However, direct code and parquet inspection surfaced three genuine holes to close before making a watertight claim:
1. **Privileged-pixel optical-zoom confound in gaze close-ups:** Nursery's main camera is a wide-angle `320×240` (`100°` FOV) image center-cropped to `210×210`, whereas the gaze close-up was **re-rendered in Blender with a `24°` optical telephoto zoom at `224×224`**. That means gaze didn't just tell the model *where* to look—it handed the model sharper telephoto pixels that `V` never received. *(A fair gaze test needs matched-resolution crops taken from the exact same wide-angle pixels, or a non-gaze zoom baseline.)*
2. **Non-causal 11-second bidirectional encoders (`BiGRU` spanning `-5s` to `+5s`):** Safe enough on synthetic clips, but an immediate **reactive-gaze leak** if carried over to real infant video.
3. **Split overlap & missing control cells:** In Phase 2's parquets, all **7/7 rooms** are shared across train/dev/test, **661/749 train videos** share clips with test (with only 1 held-out actor `s8`, and U1 nouns evaluated on the shared-video test split), and Phase 2 hasn't yet run the **`V+B` cell**, a **placebo noise stream**, a **0–100% alignment-corruption sweep**, or formal `EMAP`/`PID` checks.

### Bottom line
Proving an extra sense truly helps language acquisition—without fooling yourself—means proving **lineage and causal timing first** (before trusting alignment stats), running **matched yoked, placebo, blind, and 2×2 cue-withdrawal controls** on **entity-disjoint splits**, climbing a **falsifiable subproblem ladder** through controlled noise sweeps, and checking **power, clustered uncertainty, and equivalence tests** so neither a real gain nor a null control is an illusion.

### Key insights

1. **Alignment stats (`PID`, `JSD`) can't tell real signal from leaked shortcuts**
   - Data lineage, entity-disjoint splits, and strictly causal pre-onset timing must be verified *first*, and temporal synchrony must be tested with **non-wrapping linear shifts or cross-session permutations** (not i.i.d. shuffling or naive circular shifts under drift).
2. **Extra tokens alone can boost scores—and joint losses alone can hide real gains**
   - Dummy/noise tokens can inflate accuracy via extra Transformer compute (`registers`/`<pause>`), while modality competition can suppress genuine cues—so you need *both* a **placebo stream** (blocking false positives) and **per-stream monitoring / `V+B` factorial cells** (blocking false negatives).
3. **Controlled degradation sweeps are the real bridge from synthetic sandboxes to wild infant video**
   - Instead of jumping straight from clean synthetic clips to ~12%-aligned `BabyView` and wondering what broke, smoothly dialing alignment shuffling and sensor noise from 0% to 100% isolates the exact failure threshold.
4. **Statistical rigor means clustered error bars, pre-checked power, and proving nulls properly**
   - Correlated clips/objects/families widen true uncertainty dramatically, small held-out splits have steep MDE floors, and proving a null control actually held requires equivalence testing (`TOST`) + Bayes Factors rather than `p > .05`.
5. **The Q4 audit caught real, fixable confounds inside Nursery Phase 2 right now**
   - The `24°` Blender optical-zoom gaze re-render (privileged pixels over `V`), non-causal `[-5s, +5s]` BiGRUs, shared rooms/videos across train/test splits, and missing `V+B`/placebo controls are concrete, surgical things we now know to watch out for instead of discovering them at paper review.

---

## Q5 · Mechanism *(answered)*
> ***Why* did it work (or fail)? If a model learns faster or transfers better, how do we verify what internal mechanism actually caused it?**

### What we found

#### 1. Why simply "looking inside" lies to you
When people want to know what a neural network is doing, they usually try four intuitive things—and every single one has a sneaky way of fooling you:
- **Highlight what the model is "looking at" (attention maps & heatmaps):** Even a completely untrained, random-weight network can produce heatmaps that look like they're neatly outlining the object. And in vision-language models, huge attention scores sitting on boring background patches often aren't "focus" at all—they're just trash cans ("attention sinks") where the model dumps leftover weight. You can often delete the highest attention weights and the model's answer doesn't even budge.
- **Check if a concept is readable inside the hidden layers ("probing"):** Suppose you train a tiny classifier on top of the vision encoder's internal numbers to see if it can tell *heavy* from *light*. Even if it gets 95%, that only proves the clue is *sitting in there somewhere*—not that the model actually *used* it to predict the word. (A security camera records a license plate even if the guard never looked at it.)
- **Measure how "similar" two models' internal representations are (`CKA` / geometry scores):** Standard similarity scores are surprisingly brittle—a single weird clip can collapse them. Worse, when your model has lots of internal dimensions (like 512) compared to a small set of test clips (63–630), global similarity scores hallucinate structure that vanishes the second you compare against a random shuffle. Checking *local neighborhoods* (do the two models put the same few clips closest to each other?) is much safer.
- **Auto-discover hidden "concept switches" (`Sparse Autoencoders` / `Crosscoders`):** These try to unpack messy internal numbers into clean, human-readable features. They're handy when you have *no idea* what to look for and just want to explore. **But** when you already have a concrete hypothesis to test (like "did gaze change how it represents cups?"), simpler targeted directions beat them decisively—and naïve versions of model-diffing tools accidentally invent fake "model-specific" features out of math artifacts.

#### 2. Poking the model causally at test time (and two opposite traps)
To prove cause instead of correlation, you intervene: change one piece and see if the outcome changes. Even here, neural networks can fool you in **two opposite ways**:
- **Trap A — Breaking the model by shock (False Positive):** Zeroing out a layer or injecting random noise crashes accuracy not necessarily because that piece held the answer, but because downstream layers have never seen all-zeros or static before. *Fix:* Swap in internal activations from a **real, matched alternative clip** (e.g., features from a *light* cup clip into a *heavy* cup clip) so everything stays natural.
- **Trap B — Backup pathways hiding the damage (False Negative):** Turning off a piece cleanly can leave accuracy untouched even when it did real work, because neural networks—especially ones trained with dropout—grow **backup pathways** that quietly kick in and self-repair. *Fix:* Never test only *removing* a piece (necessity); also test *injecting* it into a clip that didn't have it (sufficiency).

Once you intervene cleanly, you can answer three sharp questions about what a finished model does **at test time**:
- **Does it truly rely on a concept?** Surgically erase *only* that concept direction (comparing against erasing a random direction as a control) and see if decisions actually break. *(How you frame the concept matters: in a board-game model, board state looked nonlinear until checked as "my piece vs. your piece" instead of "black vs. white," where a simple linear edit cleanly controlled moves.)*
- **Are two senses actually *combining*, or just voting separately?** A model with video + body can score high simply by letting video guess the object, body guess the action, and adding their votes—zero real interaction (`EMAP` found ~zero real cross-modal interaction on 6 of 7 classic benchmarks). Information-splitting tools (`PID`) separate any multimodal gain into **Redundancy** (both senses already knew it), **Uniqueness** (only one sense knew it), and **Synergy** (only appears when both combine).
- **Did the extra sense reshape the remaining sense, or just help at the end?** Unplug the extra sense and test the remaining encoder directly (e.g., in audio-visual speech models, training with images caused word boundaries to form inside the audio encoder's own layers and persist after images were turned off).

#### 3. The biggest blind spot: test-time behavior doesn't prove *why it learned faster*
Knowing how a finished model makes predictions at test time does **not** tell you what made it learn faster or transfer better during training. A sense (like wrist load) can dominate predictions at test time while making the vision encoder lazier during training—or a sense (like gaze) can be missing at test time yet have been the crucial teacher during early training. Proving *training-time* causes requires four dynamic tools:
- **Swap parts between the two models ("Model Stitching"):** Plug `V+G+B`'s vision encoder directly into `V`'s language head via a tiny linear bridge (and run the reverse + a random-encoder sanity check). If `V+G+B`'s vision encoder immediately makes `V`'s language head smarter, you have direct causal proof that the gain lives *inside the visual representation*, not in the language head.
- **Watch internal changes *before* accuracy jumps (Checkpoints & Progress Measures):** Accuracy often stays flat and then jumps suddenly, hiding what was quietly forming underneath. Saving checkpoints throughout training and tracking internal structure (whether representations stay rich instead of collapsing, when attention circuits snap into place, or how the loss landscape shifts) shows *which* internal change formed earlier to drive a steeper learning curve.
- **Compare two matched models directly ("Model Diffing"):** Compare `V+G+B` and `V` side by side—checking permutation-calibrated nearest neighbors or fixed feature-diffing tools (`BatchTopK` crosscoders)—to see what genuinely new features the extra sense created.
- **Trace gains back to specific training clips (Data Attribution):** Classic math shortcuts ("influence functions") are fragile in deep nets, so the reliable approach estimates which clips mattered most (`TRAK`) and **actually verifies it** by dropping those top clips, retraining, and checking that the gain disappears.

#### 4. The final bar: how do you know you aren't just telling a nice story?
Neuroscientists learned a famous lesson in *"Could a Neuroscientist Understand a Microprocessor?"*: running standard brain-analysis tools on a real chip running Donkey Kong produced convincing-looking charts that completely failed to explain how the chip worked.
- **Faithfulness ≠ plausibility:** An explanation that *sounds* intuitive isn't verified until it makes a **risky prediction about a new experiment before you run it** (a brand-new failure case, transfer result, or edit outcome) and gets it right.
- **Concrete reality check on our own Nursery code:** Phase 2 already includes strong checks (gaze-mechanism ablations, unplugging extra senses at test time, shuffled controls), but checking `model.py` line-by-line surfaced two sneaky couplings that could confuse our own causal story if uncontrolled:
  - The gaze close-up crop doesn't *only* feed the static vision stream—it also gets mixed halfway into the temporal video stream.
  - Going from 2 streams (`V+G`) to 3 streams (`V+G+B`) slightly shrinks an auxiliary loss weight per stream (and we haven't run `V+B` without gaze).
  - Routing weights were logged only on *matching* clips—we haven't yet tested whether they causally drive *right-vs-wrong* margins or stitched `V+G`'s vision encoder into `V`'s language head.

### Bottom line
Peeking inside a model (heatmaps, probes, raw similarity scores) only shows correlation, and dissecting a finished model at test time still can't prove what made it *learn faster*. Real causal proof means **intervening cleanly with real counterfactual clips**, **separating separate-vote addition from true cross-modal synergy**, **swapping parts between models and watching checkpoints over training**, and **testing risky predictions that can actually fail**.

### Key insights

1. **Test-time use ≠ training-time teaching**
   - A sense can dominate at test time while making vision lazier—or be gone at test time after teaching vision during training. You have to test both separately.
2. **Swap encoders ("model stitching") instead of trusting raw similarity scores**
   - Plugging `V+G+B`'s vision encoder directly into `V`'s language head is a direct, hard-to-fake proof of where a transfer gain actually lives.
3. **Keep interventions simple for known hypotheses**
   - When you already know what you're testing, real counterfactual swaps and surgical concept erasure are cleaner and stronger than big unsupervised feature-discovery tools.
4. **Watch both ablation traps**
   - Zero/noise ablation fakes importance via shock; backup circuits and dropout hide real importance via self-repair. Always test both removing *and* injecting.
5. **You can't explain learning speed from one final checkpoint**
   - Proving *why* a learning curve got steeper requires saved training checkpoints (to see internal structure forming early) plus dropping top-attributed training clips to prove they drove the gain.
