# How could richer sensory experience change language acquisition?

Working synthesis of the Nursery discussions. Keep this note open to competing explanations. [PLAN](../../PLAN.md) remains the active protocol. No modality, architecture, or experiment is selected here.

The question is whether additional experience beyond video and the same linguistic input changes how quickly or how well a learner acquires language. A useful way to separate possible answers is to ask **when the extra information needs to be available**. It might help long before a word is spoken, during naming, or when an utterance calls back to an earlier experience. Several effects could coexist.

## Three hypotheses and the evidence behind them

### 1. Better supervision during naming

A child's gaze and hands might help identify which of several objects a speaker means, or which moments deserve more weight during learning. Those are different jobs. A signal could indicate that this is a good learning moment without specifying the referent.

[Schroer & Yu](https://pubmed.ncbi.nlm.nih.gov/35617054/) found that coordinated looking and holding around naming predicted subsequent word learning. Looking alone did not explain the result. The child may have been especially engaged, or the caregiver may have responded to the child's interest. Replaying a sensor trace to a model need not reproduce either process.

**What would distinguish it?** Look for an advantage concentrated in ambiguous naming episodes when the extra stream is available around naming. Separate pre-word cues from reactions to a word the child already knows. Preserve the same video and speech, since even the video-only learner inherits the views and speech elicited by the child's actions.

### 2. Better representations before naming

Picking up a cup changes the image, hand position, pressure and sound together. A persistent cup could help a learner explain all four streams. If so, later learning the word might require fewer examples even if the extra sensors are gone by the first naming.

- [Kucker & Samuelson](https://pubmed.ncbi.nlm.nih.gov/22661907/) familiarized 24-month-olds with novel objects or novel word forms. The object-familiarized group retained the mapping after a delay, while the word-form group did not. This separates preparation from naming. It leaves open which sensory experiences matter.
- [Ke et al.](https://openaccess.thecvf.com/content/CVPR2025/papers/Ke_Discovering_Hidden_Visual_Concepts_Beyond_Linguistic_Input_in_Infant_Learning_CVPR_2025_paper.pdf) identified visual responses to concepts outside an infant-trained model's speech vocabulary. Detecting a concept in a network leaves open whether the learner uses it to acquire words faster.

**What would distinguish it?** Give extra streams only during earlier unlabeled experience. Then give both learners identical video and language, including identical first naming events. Test delayed retention and generalization to new instances. Compare against equally long video pretraining and check whether any advantage is specific to previously experienced concepts.

### 3. Grounding speech about things outside the current view

An utterance can lack a visible match yet refer precisely to an earlier event. “Where did your cup go?” could depend on the last location of a particular cup. A different case is learning a *new* word for something currently absent.

[Akhtar & Tomasello](https://scholars.duke.edu/publication/1457974) established play routines before introducing novel words. Two-year-olds learned object and action words even when the expected object or action never appeared after the announcement. The routine and the speaker's intention provided strong clues. This is evidence for learning across a gap, with no comparison of sensor sets.

[Samuelson et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0028095) make the interpretation harder. Spatial history supported naming at an empty location. In experiment 4, conflicting location history disrupted learning even when the adult pointed to the visible object. A dynamic neural field model captured key patterns. Simple spatial associations are a serious rival to an account based on rich event memory.

**What would distinguish it?** Hold the current scene and utterance fixed and vary which earlier event makes the utterance intelligible. Balance location, recency and routine. Compare equally long video histories with and without earlier sensory evidence. Test the newly learned word later in a fresh context. A longer video window alone might suffice. Success on delayed reference alone would establish neither a sensory advantage nor a higher learning ceiling.

## How the architecture discussion connects

The main idea worth preserving is to ask whether a general objective can induce useful computations without assigning a job to each sensor. [DenseAV](https://arxiv.org/abs/2406.05629) shows that audio–visual matching can yield distinct associations for words and sounds. [Predictive learning](jepa_anticollapse_crossmodal.md) and [learned chunking](hnet_dynamic_chunking.md) offer ways to study what a learner retains across time. None of these observations guarantees that the retained information supports language.

The central tension is between **discarding a misleading match and retrieving a useful past experience**. Methods for [noisy video correspondence](https://arxiv.org/abs/2401.16702) motivate allowing a local match to fail. We should distinguish three cases before treating a local failure as noise.

- The relevant evidence is present now.
- The relevant evidence is elsewhere in the learner's history.
- The recorded experience provides insufficient evidence.

The proportion in each category depends on the task and available history. A low rate of visible naming cannot by itself tell us how much speech is groundable. A physical event boundary also cannot tell us what a speaker means.

An internal feature that tracks contact or attention is a clue. Intervening on it **during learning** and testing later with the intervention removed would address acquisition. Disrupting it only at test addresses use. Compare with matched unrelated interventions and check for general performance damage.

## What Nursery already tells us

In [U4](../unified/step_u4_generative_and_grammar.md), removing body input while keeping gaze reduced property–object accuracy from 86.1% to 66.4%. With all extras removed, action accuracy was 65.5% against 66.1% for video training, while noun accuracy was 65.1% against 56.7%. These descriptive differences vary by task. Removal can also put the model outside its training distribution. U4 cannot isolate what the learner acquired before naming.

## Questions to keep open

- Can a learner discover useful entities or events from shared sensory structure when the easiest prediction is background, routine or camera motion?
- Could history make some apparently unaligned speech informative? How much of that benefit survives a strong video memory baseline?
- Does a sensor change the amount of experience needed, performance at the largest observed budget, or both? Neither alone establishes an asymptotic ceiling.
- Which prediction could travel across datasets? A shared architecture helps comparison. A shared prediction can also connect different experiments. Partial datasets cannot establish interactions between streams never observed together.

Keep the evidence tied to the claim. Natural recordings can establish what information is available. Controlled changes can distinguish explanations, provided the generator does not give the answer away. A simulator with no language can test a perceptual prerequisite only. Update this note when evidence changes an interpretation or suggests a better alternative.
