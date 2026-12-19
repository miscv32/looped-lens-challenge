# Dataset for recovering unstated intermediate results

Omit the target from both the prompt and the expected reply.

> A bracelet has 17 red beads and 8 blue beads. Is that more than 30 beads in total? Answer yes or no.

The target is **25**. The answer is **no**. The example still needs a tokeniser check. All thresholds and sample sizes below are provisional.

## Construct a group

Start with two different targets. Ask the same questions about both.

| Beads | Target | More than 30? | More than 26? | Even number? |
|---|---:|---|---|---|
| 17 red, 8 blue | 25 | no | no | no |
| 17 red, 11 blue | 28 | no | yes | yes |

Include all three comparisons in each group.

- **Different targets, same answer.** Ask about 30 in both rows. The final answer alone can't distinguish 25 from 28.
- **Different targets, different answers.** Ask about 26 in both rows.
- **Same target, different answers.** Ask about 30 and 26 in the second row.

Add a second way to obtain each target (e.g. 16 + 9 for 25), a paraphrase, a different setting and a reversed comparison. Choose the scored questions at random before running Inkling. Balance yes and no among pairs with the same answer. Include tasks with short answers beyond yes and no.

Use additional questions to check how precisely Inkling can distinguish the targets. Parity alone is weak evidence since the parity of the operands suffices. For a total of 25, ask whether the bracelet has more than 24 beads and fewer than 26 beads in **separate prompts**. In general, use cutoffs of *z* − 1 and *z* + 1 for a total *z*. Reserve these prompts for verification. Choosing scored cutoffs this way would give away the target.

For categorical tasks, make a table of candidate concepts and properties. Two species might both be mammals but eat different foods. Choose properties that distinguish each species from every plausible alternative. Discard ambiguous groups.

Run each prompt independently. Save activations for a scored question only from its own forward pass.

## Tasks and splits

Each entry gives the input → target → property requested in the prompt.

| Capability | Training | Development | Test |
|---|---|---|---|
| Quantitative | Addition → total → comparison | Equal groups → product → range | Elapsed time → arrival hour → time band |
| Spatial | Relative turns → heading → axis | Mirror transformation → coordinate → side | Grid route → destination → region |
| Lexical | Definition → noun → first letter | Verb sense → past form → ending sound | Semantic clue plus rhyme → word → vowel count |
| Factual | Landmark → country → continent | Work → author → writing language | City → country → currency |
| Everyday inference | Use case → tool → material | Ingredients → dish → serving temperature | Animal description → species → taxonomy |
| Sequential | Stack operations → top of stack → comparison | Alternating sequence → next value → divisibility | Calendar offsets → weekday → business day |

Assign tasks to splits before writing prompts. Keep equivalent algorithms in the same split and use separate authors or templates for each split. Keep related facts, derivations, paraphrases, translations and all variants of a group together. Hold out entire concepts where possible. For small domains such as weekdays, report results separately for seen and unseen targets.

- Vary the number of operations before the target from one to three. Vary the number after the target where possible. Record both counts independently of loop timing. Compare early and late targets across prompts with a single unambiguous target each.
- Cover each task and depth in English, Spanish, French and Mandarin. Have native speakers review the prompts. Recompute spelling and pronunciation labels in each language. Reserve some combinations of concept and language for testing transfer.
- Verify synthetic answers with an independent implementation. Check each factual relation separately and record the source and date. Vary the descriptions and include entities rarely mentioned together. Exclude ambiguous properties, disputed facts and answers that depend on unspecified local conventions.
- Include sums of similar magnitude with the same last digit. Treat rhyme as a lexical task. A unique solution to a rhyme clue gives little evidence of advance planning.

## Options and tokenisation

Give each pair the same five options in random order. Include both targets, a common error, a nearby alternative and an alternative of similar frequency. Match options by type, morphology, magnitude and token availability where applicable. Rotate concepts between correct and incorrect roles. Keep the options private.

Pin the model, tokeniser, chat template and inference settings. Render each prompt both as plain text and with the start of the assistant turn. Tokenise the exact input without adding special tokens. Verify the last token's index and decoded text and hash the token sequence.

List every token ID that independently names each option. Allow for leading spaces, case, spelling, inflections, derivatives, translations and numeric forms. A number must fit in one token. Reject options with no valid token, ambiguous fragments and overlapping sets of IDs. Prefer tokens in the prompt language and flag options available only in translation. Review homographs manually.

Check the full rendered input and expected reply for target mentions using both token IDs and normalised text with word boundaries. Reject any match. A separate control may supply the target to check the final relation. Exclude such controls from training and scoring. Never ask Inkling to produce the target.

## Screen groups on Inkling

1. For a one-token answer, require a correct greedy prediction and at least 0.8 total probability on valid answer tokens. Sum over distinct IDs without renormalising.
2. If formatting spreads probability across several tokens, revise the common format during the pilot or sample 10 replies at temperature 0.8. Require at least 9 correct answers, no reasoning before the decision and no target mentions.
3. Generate complete replies through the end of the turn for scored prompts, including those screened by next-token probability. Reject truncated replies and target disclosures. Record disclosures separately from accuracy.
4. Require the expected answers across the entire group, including paraphrases and alternative derivations. Log rejected groups and reasons.

On a balanced sample, remove a necessary clue and check that accuracy falls towards chance. Investigate any remaining cues. Check lengths, punctuation, operand order, names and template frequencies. Include counterexamples to shortcuts such as picking the nearest number or first entity. Compare predictions from frequency, format, final answer, bag of words and early activations against shuffled labels.

After filtering, recheck option and answer balance. Report retention by task, source, language, depth, target frequency and format. Keep a random unfiltered sample to measure the effect of selection.

## Choose the read position

Correct answers across a group don't establish that Inkling represents the target at the read position. Check each task, language and prompt format on separate calibration groups.

Compare complete prompts ending after the last necessary clue, at the question boundary or at the start of the assistant turn. Recheck behaviour at each ending. Compare `h`, `block_states` and both together at all 48 visit inputs, including corresponding visits in 6–17, 18–29 and 30–41.

For each target, average activations from unrelated contexts. On fresh examples, measure how much closer each activation is to the correct mean than to the means for the other options. Match final answer, language and difficulty across targets. Use different entities and templates to estimate and test the means. Repeat with labels shuffled within matched sets. Also compare similarity across examples sharing only the target against examples sharing only the answer.

Choose one ending per task and language, favouring consistent effects across nearby visits and formats. Retain the assistant start for comparison. Fix the contrast and repeat on independent groups. Bootstrap whole groups. Include a condition in the main evaluation only if the lower end of the 95% confidence interval for the contrast exceeds zero. Keep inconclusive conditions for diagnostics. Never filter individual test questions by lens performance.

Fix the procedure on training and development tasks. For held-out tasks, keep calibration groups separate from scored groups and inaccessible to lens developers.

## Sample sizes

| Split | Independent groups | Allocation |
|---|---:|---|
| Pilot | 2,160 before filtering | 30 per task per language |
| Training | 50,000 accepted | Nested samples of 5,000, 15,000 and 50,000 |
| Development | 5,000 | Selection and variance estimates |
| Test | 20,000 | 4,000 per test below |

Inspect complete pilot groups and rejection reasons. Simplify failing tasks or retain only for diagnostics. Estimate the number of candidates needed per task and language by dividing the desired count by the observed retention rate. Freeze the filters and exclude pilot groups from evaluation.

Use five disjoint, equally weighted local tests. Allocate one independent group per scored question or pair, for 24,000 scored prompts in total.

| Test | Tasks | Scored prompts per group |
|---|---|---|
| 1 | Quantitative and sequential | One |
| 2 | Factual and everyday | One |
| 3 | Spatial and lexical | One |
| 4 | All six families | Two with different targets. Both must pass. Report pairs with the same final answer separately. |
| 5 | All six families | One, judged at each visit without options using a fixed rubric per task |

Tests 1–4 use [competition voting](../README.md#scoring). For test 5, average over visits, then questions. At 20% disagreement between two lenses, 4,000 independent groups per binary test give roughly 80% power to detect a two percentage point difference at a two-sided 5% significance level. Re-estimate variance on development data, accounting for fractional scores, clustering and judge variability. Count each group once regardless of the number of variants or visits.

## Files

Write one JSON object per line in `questions.jsonl`. The runner requires `id`, `model_input`, `read_position` and `read_token`. Keep the original `prompt` alongside the rendered `model_input`. Link private records by opaque ID.

| Record | Fields |
|---|---|
| Source | Group, split, test, task, template ancestry, source and date, language, operations, depth, variant |
| Labels | Target, alternatives, accepted token IDs per option, final answer, scoring rubric |
| Checks | Answer probabilities, continuation checks, calibration results, revisions, rejection reasons |
| Activations | Input token hash, visit, state source, storage path |
