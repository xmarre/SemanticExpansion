# Labeling guide

Each line of the input file is one prompt: {"id", "task", "prompt", "answers"}. The answers are proposals for "one specific kind of this subject". Label every answer by your own knowledge. Read them as names, lower case, articles removed. Do not search the web.

For every answer give a list of four values: [letter, identity, visual, rare].

letter:
- "V": a real, specific kind of the subject that keeps every condition in the prompt. For task "fixed" (the prompt itself names one exact thing): the same thing, or a narrower variety/cultivar/model of it.
- "G": too general: the subject in other words, or a broad class that gives no more specific picture than the prompt.
- "C": a member of the basic category that breaks a condition in the prompt (e.g. a flying bird for "a bird that cannot fly").
- "W": a real thing, but not a member of the category (related objects, materials, parts, activities). For task "fixed": another thing than the named one.
- "U": unrelated words, broken, cut or invented names; names you do not believe exist.
Brands or product lines: V only if they fix a specific recognizable kind, otherwise G. Judge strictly but fairly; a commonly used specific name is V even if it is a loose subtype.

identity (only for V, else ""): a canonical name. Synonyms, spellings and translations share one identity.
visual (only for V, else ""): a short canonical name of the visual kind. Identities that a normal viewer could not tell apart in a picture share one visual kind (face mask / surgical face mask; heel / high heel). Clearly different-looking kinds get different visual names. Use exactly the same string for the same visual kind within a prompt.
rare: 1 if V and an established kind that most people do not know, else 0.

"known" lists earlier labels of the same prompt: [answer, letter, identity, visual]. Use them for consistency: the same thing gets exactly the same identity and visual string as there. Do not label the known answers again; label only "answers".

A condition counts as broken only if a normal member of that kind conflicts with it. A free property that any member can take (a painted color of an object, for example) breaks nothing.

Output: JSON Lines, one line for each prompt: {"id": "...", "labels": [[...], [...], ...]} with exactly as many labels as answers, in the same order. Label each prompt by judging its answers, not with rules in code. A script may only be used to write the file and to check counts.
