# Protocol: does the encoder's likelihood of the whole name choose valid kinds?

**Status: done, [result](../results/krea2-whole-name.md). Fixed before any score was computed.** Code: `semantic_expansion/slots/whole_name.py`. One GPU step with the frozen encoder, at most 5 minutes with loading, the runner stops at 4.5. No training, no images, no new text.

The encoder's score of the *first token* of a name chose valid kinds in 8% of its draws from 10,067 kinds ([result](../results/krea2-teacher-selector.md)). Two causes are possible: the first token is only a fragment, or a likelihood is no measure of fit. This test removes the fragment and gives all sources the same candidates that already fit the topic.

## Candidates, the same for every source

The 60 unseen categories of that reading (30 near, 30 far). For each, the 300 trained kinds whose mean code lies nearest to the linear map's point. The codes come from training prompts only, so no judged prompt left a trace. 25 unseen categories that no reading used stay reserved.

## Scores

Log probability of every token of `" <name>"` after `<prompt>, specifically a`, in the image template of the encoder, with the tokens before it. Every name must split into the same tokens after every prompt. **Correction by context:** minus the log of the mean probability over 64 fixed training prompts and the own prompt. Fewer than 64 are used only if the measured speed requires it, before any value is looked at.

**Check before scaling:** the cached scores of 24 names against one full pass for each token. Needed: mean difference of a name at most 0.25, largest at most 1.0, rank correlation at least 0.99. Else the run stops.

| Source | Role |
|---|---|
| **Whole name, corrected** | **Primary** |
| First token, corrected, weight shared by candidates with the same token | Gain by the whole name |
| Even draw from the 300 | Gain by the restriction of the candidates alone |
| **Similarity to the linear map's point** | Is the encoder's score better than drawing around the point? |
| Whole name raw; raw for each token; corrected for each token | Exploratory formulas, same cached values |
| Whole name, corrected, natural weight exp(score) | Effect of the weight itself |
| Nearest candidate to the point, one answer | No choice, reported apart |
| One listed kind | Control of the reading |

**Weights:** a narrow source is more often right without being a better score. So each score is scaled to the same effective number of kinds, **10**, by its own factor. The lists hold about 12 kinds, so 10 is a useful width. It is fixed and not searched. The even draw keeps its width of 300, and the natural weight keeps its own. Without this step, the comparison would mix the quality of a score with its scale.

## Reading

5 draws of each source for each category. Pairs of category and kind are read without the source, with the letters of the [relation reading](../architecture/relation-supervision.md): valid, sibling, contradiction, associated, unrelated. One spelling for all sources. The letters are published before the key is used.

**Primary value:** share of valid draws, mean over categories, paired differences with 95% intervals over categories. "Better" means that the interval lies above 0.

| Result for the primary source | Verdict |
|---|---|
| Better than the even draw, but not than the first token | **The restriction does the work.** Use the cheaper score |
| Not better than the even draw, or valid share below 0.5 | **No usable teacher.** The line of likelihood teachers ends |
| At least 0.5, better than both, but on average fewer than 2 different valid kinds in 5 draws | **Valid, but too narrow.** Not sufficient |
| At least 0.5, better than both, at least 2 different valid kinds, **not** better than draws around the linear map | **Usable, but without a gain over the linear map.** No reason to train with it |
| The same, **and** better than draws around the linear map | **Usable teacher** |

The first matching row counts. The first three conditions are the ones that were proposed before. The comparison with the linear map was added before the run.

**Also reported:** all letters, different and effective valid kinds, repetition, largest share of one kind, valid share by number of tokens. **Rare names:** the correction may raise names that are unlikely after every prompt. Reported: the correlation of the corrected score with the usual likelihood, and the valid share for rare, middle and common candidates.

## Limits

The article stays "a" also before a vowel. This lowers raw scores of such names and mostly cancels in the corrected one. A name that is also the start of a longer one gets the likelihood of both. The candidates come from the linear map, which favors its own nearest answers. Kinds that never trained are not among them. The categories were used in earlier readings. The reader is a language model that may know the background of the project.
