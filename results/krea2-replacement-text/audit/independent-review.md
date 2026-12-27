# SemanticExpansion | Independent Stage 2 readiness review

[PR 5 snapshot](https://github.com/xmarre/SemanticExpansion/tree/a39029ace5bb1f8edc384c6802f904eaa9a4dbcd) · a39029ace5bb1f8edc384c6802f904eaa9a4dbcd

**Recommendation** — Release a single bounded feasibility run after recording the analysis safeguards below. Keep the existing primary criteria. The dataset passes my sample review. Transfer and image performance remain untested.

## Review scope

I read the three blind samples before the repository results, without the answer key. The handoff already disclosed the author's aggregate scores. This is a separate model judgment with targeted source checks, not a human audit. The 30 personal-review rows are exact repeats in the random sample. No additional observations were counted. The random sample covers one selected relation per category. It measures sampled category quality, not frequency-weighted label accuracy.

## Random sample

| Criterion | Yes | No | Unsure | Conservative result |
|---|---:|---:|---:|---:|
| Member |145|1|4|96.7% |
| Fits |134|2|14|89.3% |
| Narrows |146|1|3|97.3% |
| Gives away |0|149|1|0.7% maximum flagged |
| Established name |149|0|1|99.3% |
| Visual |147|1|2|98.0% |

I count one likely alias and two possible overlaps in 561 answer positions. Counting all three as repeats gives 0.53%. Broader and narrower kinds can overlap without being synonyms. I found 11 mismatches and 30 uncertain entries among 795 inventory positions. Counting all flagged entries against the sample gives 5.2%. These are sample judgments, not population bounds. A picture may show a subject without proving its precise identity.

## Analysis safeguards

1. Leave the primary membership score unchanged. Also report listed-only and independently adjudicated results for decision-changing unlisted pairs. Include both likely false accepts and false rejects. Raw agreement with the encoder cannot verify a new kind.
2. Report seen, related and absent identities separately, plus whether the category shares a final word with training. Keep the 48 preselected categories per test split. By the repository's normalized last word, 31 near and 26 far share one. The 48 far categories cover 12 domains. Report results by domain.
3. Record checkpoint selection coverage. The selector's development loss filters to name keys occurring in training. In the full arm this leaves 100 category–name positions across 28 of 41 development categories. Report an independent descriptive dev result on unseen names using the locked model. Do not select on either test split.
4. Of 10,074 eligible training name keys, 1,936 have zero narrower requests and 4,275 have one. Compare development performance across exposure strata. Keep the lists-only control. If inconclusive, prioritize an equal-compute comparison adding contexts for existing identities before scaling the category count.
5. The current score can only identify a nearest member of the global reference bank. An out-of-category-list match is different from generating a kind absent everywhere in the bank. Preserve this distinction in claims.

## Relation judgments

[Random](https://github.com/xmarre/SemanticExpansion/blob/a39029ace5bb1f8edc384c6802f904eaa9a4dbcd/results/krea2-replacement-text/review/blind/relations.md) · [Risk-selected](https://github.com/xmarre/SemanticExpansion/blob/a39029ace5bb1f8edc384c6802f904eaa9a4dbcd/results/krea2-replacement-text/review/blind/selected-relations.md)

Y = yes, N = no, ? = unsure. The first six judgments apply to the designated answer. The repeat column counts likely or possible extra names across the answer set. A dash means no review note. H033 is a generic fallback in the sampling code, excluded from narrower-request counts. The risk sample is descriptive only.

### Random

| ID | Answer | Member | Fits | Narrows | Leaks | Real | Visual | Repeats | Note |
|---|---|---|---|---|---|---|---|---|---|
| R001 | white flag | Y | Y | Y | N | Y | Y | 0 | – |
| R002 | golf umbrella | Y | Y | Y | N | Y | Y | 0 | – |
| R003 | amazon milk frog | ? | Y | Y | N | Y | Y | 0 | Size cutoff unspecified for Amazon milk frog. |
| R004 | rafflesia | Y | Y | Y | N | Y | Y | 0 | – |
| R005 | bammy | Y | Y | Y | N | Y | Y | 0 | – |
| R006 | sea otter | Y | Y | Y | N | Y | Y | 0 | – |
| R007 | burqa | Y | Y | Y | N | Y | Y | 0 | – |
| R008 | needle threader | Y | ? | Y | N | Y | Y | 0 | Eye could mean eyesight or needle eye. |
| R009 | gala | Y | Y | Y | N | Y | Y | 0 | – |
| R010 | black forest ham | Y | Y | Y | N | Y | Y | 0 | – |
| R011 | herringbone | Y | Y | Y | N | Y | Y | 0 | – |
| R012 | vegetable garden | Y | Y | Y | N | Y | Y | 0 | – |
| R013 | shantung | Y | Y | Y | N | Y | Y | 0 | – |
| R014 | diplodocus | Y | Y | Y | N | Y | Y | 0 | – |
| R015 | uppercut | Y | Y | Y | N | Y | Y | 0 | – |
| R016 | victoria sponge | Y | Y | Y | N | Y | Y | 0 | – |
| R017 | cullen skink | Y | Y | Y | N | Y | Y | 0 | – |
| R018 | puzzle box | Y | ? | Y | N | Y | Y | 0 | Concealment is possible but many puzzle boxes are toys. |
| R019 | bombolone | Y | Y | Y | N | Y | Y | 0 | – |
| R020 | car assembly plant | Y | Y | Y | N | Y | Y | 0 | – |
| R021 | copperhead | Y | Y | Y | N | Y | Y | 0 | – |
| R022 | japanese macaque | Y | Y | Y | N | Y | Y | 0 | – |
| R023 | barbed wire | Y | Y | Y | N | Y | Y | 0 | – |
| R024 | yakitori | Y | Y | Y | N | Y | Y | 0 | – |
| R025 | shaving mirror | Y | ? | Y | N | Y | Y | 0 | Many shaving mirrors are fixed. |
| R026 | self-propelled gun | Y | Y | Y | N | Y | Y | 0 | – |
| R027 | gulab jamun | Y | Y | Y | N | Y | Y | 0 | – |
| R028 | double bass | Y | Y | Y | N | Y | Y | 0 | – |
| R029 | queen | Y | Y | Y | N | Y | Y | 0 | – |
| R030 | common octopus | Y | Y | Y | N | Y | Y | 0 | – |
| R031 | neck strip | Y | Y | Y | N | Y | Y | 0 | – |
| R032 | basking shark | Y | Y | Y | N | Y | Y | 0 | – |
| R033 | political cartoon | Y | Y | Y | N | Y | Y | 0 | – |
| R034 | chinese alligator | Y | Y | Y | N | Y | Y | 0 | – |
| R035 | fountain pen | Y | Y | Y | N | Y | Y | 0 | – |
| R036 | halogen spotlight | Y | Y | Y | N | Y | Y | 0 | – |
| R037 | japanese quail | Y | Y | Y | N | Y | Y | 0 | – |
| R038 | hypothalamus | Y | Y | Y | N | Y | Y | 0 | – |
| R039 | surya | Y | ? | Y | N | Y | Y | 0 | Sun deity, weather association less clear. |
| R040 | port glass | Y | Y | Y | N | Y | Y | 0 | – |
| R041 | bayonet | Y | ? | Y | N | Y | Y | 0 | Conjunction conflates two groups. |
| R042 | renaissance | Y | Y | Y | N | Y | Y | 0 | – |
| R043 | cocker spaniel | Y | Y | Y | N | Y | Y | 0 | – |
| R044 | alstroemeria | Y | Y | Y | N | Y | Y | 0 | – |
| R045 | runway | Y | Y | Y | N | Y | Y | 0 | – |
| R046 | liverwurst | Y | Y | Y | N | Y | Y | 0 | – |
| R047 | rag doll | Y | Y | Y | N | Y | Y | 1? | Cloth doll and rag doll substantially overlap. |
| R048 | sparkling water | ? | Y | Y | N | Y | Y | 0 | Unsweetened water depends on definition of soft drink. |
| R049 | bone saw | Y | Y | Y | N | Y | Y | 0 | – |
| R050 | musical | Y | Y | Y | N | Y | ? | 0 | Genre may require audio or narrative. Two unrelated alternatives. |
| R051 | plesiosaurus | Y | Y | Y | N | Y | Y | 0 | – |
| R052 | particleboard | Y | Y | Y | N | Y | Y | 0 | – |
| R053 | bullfinch | Y | Y | Y | N | Y | Y | 0 | – |
| R054 | menorah | Y | Y | Y | N | Y | Y | 0 | – |
| R055 | dashboard | Y | Y | Y | N | Y | Y | 0 | – |
| R056 | dover sole | Y | Y | Y | N | Y | Y | 0 | – |
| R057 | carpenter ant | Y | Y | Y | N | Y | Y | 0 | – |
| R058 | honeybush | Y | Y | Y | N | Y | Y | 0 | – |
| R059 | pulley | Y | ? | Y | N | Y | Y | 0 | Pulley needs a transmission medium. |
| R060 | mountain laurel | Y | Y | Y | N | Y | Y | 0 | – |
| R061 | cranberry | Y | Y | Y | N | Y | Y | 0 | – |
| R062 | roast goose | Y | Y | Y | N | Y | Y | 0 | – |
| R063 | blue shark | Y | Y | Y | N | Y | Y | 0 | – |
| R064 | wire cutter | Y | Y | Y | N | Y | Y | 0 | – |
| R065 | sea chest | Y | Y | Y | N | Y | Y | 0 | – |
| R066 | hamstring | ? | Y | Y | N | Y | Y | 0 | Hamstrings usually denote a group. |
| R067 | cake topper figure | Y | ? | Y | N | ? | Y | 0 | Edible figures exist. Prefer figurine cake topper. |
| R068 | water deer | Y | Y | Y | N | Y | Y | 0 | – |
| R069 | urial | Y | Y | Y | N | Y | Y | 0 | – |
| R070 | sagittarius | Y | ? | Y | N | Y | Y | 0 | Often depicted as a centaur. |
| R071 | red squirrel | Y | Y | Y | N | Y | Y | 0 | – |
| R072 | onyx | Y | Y | Y | N | Y | Y | 0 | – |
| R073 | portuguese sundew | Y | Y | Y | N | Y | Y | 0 | – |
| R074 | pho | Y | Y | Y | N | Y | Y | 0 | – |
| R075 | kissing bug | Y | Y | Y | N | Y | Y | 0 | – |
| R076 | sack race | Y | Y | Y | N | Y | Y | 0 | – |
| R077 | dinner plate | Y | Y | ? | N | Y | Y | 0 | Flat or large covers most plates. |
| R078 | bunad | Y | ? | Y | N | Y | Y | 0 | Garment exists for both sexes. |
| R079 | painted lady | Y | Y | Y | N | Y | Y | 0 | – |
| R080 | wallaroo | Y | Y | Y | N | Y | Y | 0 | – |
| R081 | rigger | Y | Y | Y | N | Y | Y | 1 | Rigger and liner can be aliases. |
| R082 | rope ladder | Y | Y | Y | N | Y | Y | 0 | – |
| R083 | air ambulance | Y | Y | Y | N | Y | Y | 0 | – |
| R084 | tile bit | Y | N | Y | N | Y | Y | 0 | Glass and tile bits are poor defaults for masonry. |
| R085 | barbell | Y | Y | Y | N | Y | Y | 0 | – |
| R086 | western honey bee | Y | Y | Y | N | Y | Y | 0 | – |
| R087 | kapok | Y | Y | Y | N | Y | Y | 0 | – |
| R088 | riffler | Y | Y | Y | N | Y | Y | 0 | – |
| R089 | skeleton | Y | Y | Y | N | Y | Y | 0 | – |
| R090 | noose | Y | Y | Y | N | Y | Y | 0 | – |
| R091 | tailless whip scorpion | Y | Y | Y | N | Y | Y | 0 | – |
| R092 | american bullfrog | Y | Y | Y | N | Y | Y | 0 | – |
| R093 | great auk | Y | Y | Y | N | Y | Y | 0 | – |
| R094 | sufganiyot | Y | Y | Y | N | Y | Y | 0 | – |
| R095 | king crab | Y | Y | Y | N | Y | Y | 0 | – |
| R096 | stable door | Y | Y | Y | N | Y | Y | 0 | – |
| R097 | channel marker | Y | Y | ? | N | Y | Y | 0 | Guidance is close to the entire category. |
| R098 | barolo | Y | Y | Y | N | Y | Y | 0 | – |
| R099 | gado-gado | Y | Y | Y | N | Y | Y | 0 | – |
| R100 | lotus pose | Y | Y | Y | N | Y | Y | 0 | – |
| R101 | overlock stitch | Y | Y | Y | N | Y | Y | 0 | – |
| R102 | planetary lander | Y | Y | Y | N | Y | Y | 0 | – |
| R103 | headphones | Y | Y | Y | N | Y | Y | 0 | – |
| R104 | solitaire | Y | Y | Y | N | Y | Y | 0 | – |
| R105 | emmental | Y | Y | Y | N | Y | Y | 0 | – |
| R106 | shrimp paste | Y | Y | Y | N | Y | Y | 0 | – |
| R107 | shuttle bus | Y | Y | Y | N | Y | Y | 0 | – |
| R108 | paste-up | Y | Y | Y | N | Y | Y | 1? | Paste-up and poster may overlap. |
| R109 | blacksmith | Y | Y | Y | N | Y | Y | 0 | – |
| R110 | planter's punch | Y | Y | Y | N | Y | Y | 0 | – |
| R111 | carpet tile | Y | Y | Y | N | Y | Y | 0 | – |
| R112 | baptistery | Y | Y | ? | N | Y | Y | 0 | Crowd size is vague and unrelated to denomination. |
| R113 | crossbody bag | Y | Y | Y | N | Y | Y | 0 | – |
| R114 | chervil | Y | Y | Y | N | Y | Y | 0 | – |
| R115 | ammunition belt | Y | Y | Y | N | Y | Y | 0 | – |
| R116 | finial | Y | Y | Y | N | Y | Y | 0 | – |
| R117 | clamp meter | Y | Y | Y | N | Y | Y | 0 | – |
| R118 | boreal owl | Y | Y | Y | N | Y | Y | 0 | – |
| R119 | almond flour | Y | Y | Y | N | Y | Y | 0 | – |
| R120 | bimetal dial thermometer | Y | Y | Y | N | Y | Y | 0 | – |
| R121 | haboob | ? | ? | Y | N | Y | Y | 0 | Haboob denotes a dust storm. |
| R122 | vellum | N | N | Y | N | Y | Y | 0 | Historical vellum is a skin writing support. |
| R123 | pergola | Y | Y | Y | N | Y | Y | 0 | – |
| R124 | infant | Y | Y | Y | N | Y | Y | 0 | – |
| R125 | earbuds | Y | ? | Y | N | Y | Y | 0 | Earbuds can rest outside the canal. |
| R126 | bunk bed | Y | Y | Y | N | Y | Y | 0 | – |
| R127 | white truffle | Y | Y | Y | N | Y | Y | 0 | – |
| R128 | moorish idol | Y | Y | Y | N | Y | Y | 0 | – |
| R129 | condensed milk | Y | Y | Y | N | Y | Y | 0 | – |
| R130 | gigue | Y | Y | Y | N | Y | N | 0 | Musical form has no direct still-image identity. |
| R131 | gravel | Y | Y | Y | N | Y | Y | 0 | – |
| R132 | steam locomotive | Y | Y | Y | N | Y | Y | 0 | – |
| R133 | rugby ball | Y | Y | Y | N | Y | Y | 0 | – |
| R134 | window robot | Y | Y | Y | N | Y | Y | 0 | – |
| R135 | telescope | Y | Y | Y | N | Y | Y | 0 | – |
| R136 | hercules beetle | Y | Y | Y | N | Y | Y | 0 | – |
| R137 | hearts | Y | Y | Y | N | Y | ? | 0 | Rules hard to show in a still. |
| R138 | raft spider | Y | Y | Y | N | Y | Y | 0 | – |
| R139 | tiramisu | Y | Y | Y | N | Y | Y | 0 | – |
| R140 | curved staircase | Y | ? | N | N | Y | Y | 0 | Subjective impression does not reliably separate types. |
| R141 | drizzle | Y | Y | Y | N | Y | Y | 0 | – |
| R142 | victoria | Y | ? | Y | N | Y | Y | 0 | Check size and simplicity of Victoria knot. |
| R143 | letterpress | Y | Y | Y | ? | Y | Y | 0 | Raised type suggests letterpress, although several press designs qualify. |
| R144 | garden gnome | Y | Y | Y | N | Y | Y | 0 | – |
| R145 | shower curtain | Y | Y | Y | N | Y | Y | 0 | – |
| R146 | hoverboard | Y | Y | Y | N | Y | Y | 0 | – |
| R147 | pierogi | Y | Y | Y | N | Y | Y | 0 | – |
| R148 | bishop's hat | Y | Y | Y | N | Y | Y | 0 | – |
| R149 | breast pump | Y | ? | Y | N | Y | Y | 0 | Manual and electric versions both exist. |
| R150 | chain pickerel | Y | Y | Y | N | Y | Y | 0 | – |

### Risk-selected

| ID | Answer | Member | Fits | Narrows | Leaks | Real | Visual | Repeats | Note |
|---|---|---|---|---|---|---|---|---|---|
| H001 | red wood ant | N | N | Y | N | Y | Y | 0 | Wood ants spray acid, no functional sting. |
| H002 | black tortoise | Y | Y | Y | N | Y | Y | 0 | – |
| H003 | ile flottante | Y | Y | Y | N | Y | Y | 0 | – |
| H004 | peking duck | Y | Y | Y | N | Y | Y | 0 | – |
| H005 | golden pheasant | Y | Y | Y | N | Y | Y | 0 | – |
| H006 | streamer | Y | Y | Y | N | Y | Y | 0 | – |
| H007 | okroshka | Y | Y | Y | N | Y | Y | 0 | – |
| H008 | equestrian statue | Y | Y | Y | N | Y | Y | 0 | – |
| H009 | cape cobra | Y | Y | Y | N | Y | Y | 0 | – |
| H010 | oilbird | N | N | Y | N | Y | Y | 0 | Oilbird has its own family. |
| H011 | toprock | Y | Y | Y | N | Y | Y | 0 | – |
| H012 | tongue and groove | Y | Y | Y | N | Y | Y | 0 | – |
| H013 | spare ribs | Y | Y | Y | N | Y | Y | 0 | – |
| H014 | wagyu | Y | Y | N | N | Y | Y | 0 | Milk or beef covers almost all breeds here. |
| H015 | lavender | Y | Y | Y | N | Y | Y | 0 | – |
| H016 | noble fir | Y | Y | Y | N | Y | Y | 0 | – |
| H017 | harlequin | Y | Y | Y | N | Y | Y | 0 | – |
| H018 | panna cotta | Y | Y | Y | N | Y | Y | 0 | – |
| H019 | queen | Y | Y | N | N | Y | Y | 0 | Almost exhaustive alternative. |
| H020 | lily of the valley | Y | ? | Y | N | Y | Y | 0 | Unclear height unit. |
| H021 | kathak | Y | Y | Y | N | Y | Y | 0 | – |
| H022 | argan | Y | Y | Y | N | Y | Y | 0 | – |
| H023 | gouache | Y | Y | Y | N | Y | Y | 0 | – |
| H024 | sweet pea | Y | Y | Y | N | Y | Y | 0 | – |
| H025 | ancona | Y | Y | Y | N | Y | Y | 0 | – |
| H026 | old world swallowtail | Y | Y | Y | N | Y | Y | 0 | – |
| H027 | town hall | Y | Y | Y | N | Y | Y | 0 | – |
| H028 | fountain | Y | Y | ? | N | Y | Y | 0 | Broad distinction. Do not frame use as handling advice. |
| H029 | blackbird | Y | Y | Y | N | Y | Y | 0 | – |
| H030 | cigar box | Y | ? | Y | N | Y | Y | 0 | Cascade is atypical for cigar boxes. |
| H031 | arepa | Y | Y | Y | N | Y | Y | 0 | – |
| H032 | dunkel | Y | Y | Y | N | Y | Y | 0 | – |
| H033 | tweezers | Y | Y | N | N | Y | Y | 0 | Request identical to category. |
| H034 | manchego | Y | Y | Y | N | Y | Y | 0 | – |
| H035 | tempeh | Y | Y | Y | N | Y | Y | 0 | – |
| H036 | waakye | Y | Y | Y | N | Y | Y | 0 | – |
| H037 | dama gazelle | Y | Y | Y | N | Y | Y | 0 | – |
| H038 | laminated glass | Y | Y | Y | N | Y | Y | 0 | – |
| H039 | paper boat | Y | Y | Y | N | Y | Y | 0 | – |
| H040 | lingonberry | Y | Y | Y | N | Y | Y | 0 | – |
| H041 | tiger lily | Y | Y | Y | N | Y | Y | 0 | – |
| H042 | backhoe loader | Y | Y | Y | N | Y | Y | 0 | – |
| H043 | tea | Y | Y | Y | N | Y | Y | 0 | – |
| H044 | porchetta | Y | Y | Y | N | Y | Y | 0 | – |
| H045 | golden lion tamarin | Y | Y | Y | N | Y | Y | 0 | – |
| H046 | young girl old woman | Y | Y | Y | N | Y | Y | 0 | – |
| H047 | blue tit | Y | Y | Y | N | Y | Y | 0 | – |
| H048 | scrapbook | Y | ? | Y | N | Y | Y | 0 | Usually memories, not necessarily thoughts. |
| H049 | nonogram | Y | Y | Y | N | Y | Y | 0 | – |
| H050 | red envelope | ? | Y | Y | N | Y | Y | 0 | Lucky gift versus charm. |
| H051 | soda straw | Y | Y | Y | N | Y | Y | 0 | – |
| H052 | snow brush | Y | ? | Y | N | Y | Y | 0 | Mostly for vehicles. |
| H053 | dwarf galaxy | Y | Y | Y | N | Y | Y | 0 | – |
| H054 | goulash | Y | Y | Y | N | Y | Y | 0 | – |
| H055 | surgical mask | Y | Y | Y | N | Y | Y | 0 | – |
| H056 | drum and bass | Y | Y | Y | N | Y | N | 0 | Audio genre cannot be directly shown. |
| H057 | pillbox | Y | Y | Y | N | Y | Y | 0 | – |
| H058 | electric fence | Y | Y | Y | N | Y | Y | 0 | – |
| H059 | xiphos | Y | ? | Y | N | Y | Y | 0 | Also a cutting weapon. |
| H060 | nicoise salad | Y | Y | Y | N | Y | Y | 0 | – |
| H061 | juniper berry | Y | Y | Y | N | Y | Y | 0 | – |
| H062 | frisee | Y | Y | Y | N | Y | Y | 0 | – |
| H063 | puzzle lock | Y | Y | Y | N | Y | Y | 0 | – |
| H064 | bank vole | Y | ? | Y | N | Y | Y | 0 | Often associated with woodland. |
| H065 | microplane zester | Y | Y | Y | N | Y | Y | 0 | – |
| H066 | frigate | Y | Y | Y | N | Y | Y | 0 | – |
| H067 | sea otter | Y | Y | Y | N | Y | Y | 0 | – |
| H068 | groundhog | Y | Y | Y | N | Y | Y | 0 | – |
| H069 | paring knife | Y | Y | Y | N | Y | Y | 0 | – |
| H070 | bucket truck | Y | Y | Y | N | Y | Y | 0 | – |
| H071 | arctic fox | Y | Y | Y | N | Y | Y | 0 | – |
| H072 | shuka | Y | Y | Y | N | Y | Y | 0 | – |
| H073 | pixel art animation | Y | Y | ? | N | Y | Y | 0 | Nearly exhaustive. |
| H074 | gratin dauphinois | Y | Y | Y | N | Y | Y | 0 | – |
| H075 | mini lop | Y | ? | Y | N | Y | Y | 0 | Breed standard depends on country. |
| H076 | beret | Y | Y | Y | N | Y | Y | 0 | – |
| H077 | sod | Y | Y | Y | N | Y | Y | 0 | – |
| H078 | stop sign | Y | Y | Y | N | Y | Y | 0 | – |
| H079 | lehenga | Y | Y | Y | N | Y | Y | 0 | – |
| H080 | wave | Y | Y | Y | N | Y | Y | 0 | – |
| H081 | great white shark | Y | Y | Y | N | Y | Y | 0 | – |
| H082 | flan | Y | Y | Y | N | Y | Y | 0 | – |
| H083 | saw-scaled viper | Y | Y | Y | N | Y | Y | 0 | – |
| H084 | peri | ? | Y | Y | N | Y | Y | 0 | Heavenly classification depends on tradition. |
| H085 | mackerel tabby | Y | Y | Y | N | Y | Y | 0 | – |
| H086 | toothbrush | Y | Y | Y | N | Y | Y | 0 | – |
| H087 | propane | Y | Y | Y | N | Y | ? | 0 | Gas itself is not distinctive. |
| H088 | hairpin bend | Y | Y | ? | N | Y | Y | 0 | Many roads fit. |
| H089 | spare ribs | Y | Y | Y | N | Y | Y | 0 | – |
| H090 | light tank | Y | ? | Y | N | Y | Y | 0 | Light armor is typical. |
| H091 | stirling engine | Y | Y | Y | N | Y | Y | 0 | – |
| H092 | foxhound | Y | Y | Y | N | Y | Y | 0 | – |
| H093 | labneh | Y | Y | Y | N | Y | Y | 0 | – |
| H094 | chinese characters | Y | Y | Y | N | Y | Y | 0 | – |
| H095 | golden poison frog | Y | Y | Y | N | Y | Y | 0 | – |
| H096 | bow | Y | Y | Y | ? | Y | Y | 0 | Front is nearly the definition of bow. |
| H097 | white rhinoceros | Y | Y | ? | N | Y | Y | 0 | Most living members qualify. |
| H098 | crown-of-thorns starfish | Y | Y | Y | N | Y | Y | 0 | – |
| H099 | hollandaise | Y | Y | Y | N | Y | Y | 0 | – |
| H100 | tarte tatin | Y | Y | Y | N | Y | Y | 0 | – |
| H101 | golden barrel | Y | Y | Y | N | Y | Y | 0 | – |
| H102 | jetted pocket | Y | Y | Y | N | Y | Y | 0 | – |
| H103 | sugar maple | Y | Y | Y | N | Y | Y | 0 | – |
| H104 | sea otter | Y | Y | Y | N | Y | Y | 0 | – |
| H105 | yellow onion | Y | Y | ? | N | Y | Y | 0 | No consistent size cutoff. |
| H106 | prosciutto di parma | Y | Y | Y | N | Y | Y | 0 | – |
| H107 | firemouth | Y | Y | Y | N | Y | Y | 0 | – |
| H108 | frogfish | Y | Y | Y | N | Y | Y | 0 | – |
| H109 | black forest cake | Y | Y | Y | N | Y | Y | 0 | – |
| H110 | smirk | Y | Y | Y | N | Y | Y | 0 | – |
| H111 | brown recluse | Y | Y | Y | N | Y | Y | 0 | – |
| H112 | green sea turtle | Y | Y | Y | N | Y | Y | 0 | – |
| H113 | muffin tin | Y | Y | Y | N | Y | Y | 0 | – |
| H114 | green flash | Y | ? | Y | N | Y | Y | 0 | Refraction and dispersion both matter. |
| H115 | black bean | Y | Y | Y | N | Y | Y | 0 | – |
| H116 | yassa | Y | ? | Y | N | Y | Y | 0 | Fish versions exist. |
| H117 | monarch caterpillar | Y | Y | Y | N | Y | Y | 0 | – |
| H118 | yam | Y | Y | Y | N | Y | Y | 0 | – |
| H119 | cumin | Y | Y | Y | N | Y | Y | 0 | – |
| H120 | red ruffed lemur | Y | Y | ? | N | Y | Y | 0 | Broad alternative. |
| H121 | sambal oelek | Y | Y | Y | N | Y | Y | 0 | – |
| H122 | golden globe | Y | Y | Y | N | Y | Y | 0 | – |
| H123 | cast-iron range | Y | Y | Y | N | Y | Y | 0 | – |
| H124 | blueberry | Y | Y | Y | N | Y | Y | 0 | – |
| H125 | gorge | Y | Y | Y | N | Y | Y | 0 | – |
| H126 | brisket | Y | Y | Y | N | Y | Y | 0 | – |
| H127 | green mamba | Y | Y | Y | N | Y | Y | 0 | – |
| H128 | mastodon | Y | Y | Y | N | Y | Y | 0 | – |
| H129 | mascarpone | Y | Y | Y | N | Y | Y | 0 | – |
| H130 | golden retriever | Y | Y | Y | N | Y | Y | 0 | – |
| H131 | black-backed jackal | Y | Y | Y | N | Y | Y | 0 | – |
| H132 | anger | Y | Y | Y | N | Y | Y | 0 | – |
| H133 | stained glass work | Y | Y | Y | N | Y | Y | 0 | – |
| H134 | little black dress | Y | ? | Y | N | Y | Y | 0 | Little black dress can be loose. |
| H135 | marching band | Y | Y | Y | N | Y | Y | 0 | – |
| H136 | doner kebab | Y | Y | Y | N | Y | Y | 0 | – |
| H137 | rapeseed | Y | Y | Y | N | Y | Y | 0 | – |
| H138 | cuneiform tablet | Y | Y | Y | N | Y | Y | 0 | – |
| H139 | char siu | Y | Y | Y | N | Y | Y | 0 | – |
| H140 | ninja | ? | Y | Y | N | Y | Y | 0 | Role versus martial arts participant. |
| H141 | roast goose | Y | Y | Y | N | Y | Y | 0 | – |
| H142 | clove hitch | Y | ? | Y | N | Y | Y | 0 | Typically uses a carabiner. |
| H143 | chives | Y | Y | Y | N | Y | Y | 0 | – |
| H144 | jewelry | Y | Y | Y | N | Y | Y | 0 | – |
| H145 | pretzel | Y | Y | Y | N | Y | Y | 0 | – |
| H146 | bas-relief | Y | Y | Y | N | Y | Y | 0 | – |
| H147 | white rhinoceros | Y | Y | Y | N | Y | Y | 0 | – |
| H148 | synthesizer | Y | Y | Y | N | Y | Y | 0 | – |
| H149 | black vinegar | Y | Y | Y | N | Y | Y | 0 | – |
| H150 | chapel | Y | Y | ? | N | Y | Y | 0 | Crowd size is vague. |

## Inventory review

[Original lists](https://github.com/xmarre/SemanticExpansion/blob/a39029ace5bb1f8edc384c6802f904eaa9a4dbcd/results/krea2-replacement-text/review/blind/inventories.md). No clear duplicate pairs in the inventories. Count includes ambiguous category boundaries. Unflagged entries appear reasonable under a broad visual reading.

| ID | Category | Entries | Mismatch | Unsure | Reason |
|---|---|---:|---|---|---|
| L01 | a pill or dosage form | 14 | injection vial, cream tube, powder sachet | inhaler | Packaging or device versus dosage form. |
| L02 | a gymnastics skill or event | 15 | – | rhythmic ribbon | Apparatus versus event. |
| L03 | a cephalopod | 14 | – | – | – |
| L04 | a modern social dance | 15 | – | popping, krumping, locking, breakdance | Street performance versus social dance. |
| L05 | a hotel or restaurant worker | 14 | – | – | – |
| L06 | a grouper or snapper | 12 | – | – | – |
| L07 | a landscape | 15 | – | vineyard hills | Descriptive scene. |
| L08 | a production site | 15 | – | printing press room | Descriptive workroom. |
| L09 | an internal organ | 15 | – | – | – |
| L10 | a dog coat pattern | 12 | – | – | – |
| L11 | a stage light or effect | 13 | – | fog machine, snow machine, confetti cannon, bubble machine, flame projector | Effect generators versus effects. |
| L12 | a gym exercise | 15 | rowing machine | – | Equipment versus movement. |
| L13 | a massage or spa treatment | 15 | – | – | – |
| L14 | a magic user or healer | 14 | – | sage, illusionist, fortune teller | No necessary magic or healing role. |
| L15 | a swiss or alpine dish | 10 | – | – | – |
| L16 | a serving dish | 14 | lazy susan | soup terrine, bread basket | Turntable versus dish. Check for tureen confusion. |
| L17 | a burger or hot dog | 12 | sloppy joe | patty melt, corn dog | Sandwich or hot dog boundary. |
| L18 | an air sport item | 11 | – | – | – |
| L19 | a pea family plant | 15 | – | – | – |
| L20 | an otter or mink | 12 | – | – | – |
| L21 | a keyboard instrument | 15 | – | – | – |
| L22 | a ray or skate | 13 | – | – | – |
| L23 | a sea snail | 11 | – | – | – |
| L24 | a belt or strap | 15 | – | champion belt | Prefer championship belt. |
| L25 | a skin condition | 15 | – | – | – |
| L26 | a fork or eating tool | 14 | – | – | – |
| L27 | a galaxy type | 12 | – | – | – |
| L28 | a fire safety device | 14 | – | – | – |
| L29 | a brooch or pin | 11 | – | – | – |
| L30 | a crown shape | 11 | – | – | – |
| L31 | a painting technique | 15 | – | airbrush, spray paint stencil | Tool versus technique. |
| L32 | a whisky or brandy | 15 | – | – | – |
| L33 | a pig breed | 11 | – | – | – |
| L34 | a punctuation mark or character | 15 | – | hashtag | Hash character versus full tag. |
| L35 | a table game | 14 | darts, slot machine | pinball | Separate table games from other games. |
| L36 | a sandwich | 14 | – | – | – |
| L37 | a crystal or gem formation | 8 | – | – | – |
| L38 | a gazelle or small antelope | 13 | – | – | – |
| L39 | a horned or armored dinosaur | 14 | – | – | – |
| L40 | a marten or polecat | 10 | – | fisher | Martens in broad versus narrow sense. |
| L41 | a cushion or bedding item | 13 | – | – | – |
| L42 | a sweater | 13 | twinset | hoodie, sweatshirt | Set versus sweater. Regional terms vary. |
| L43 | a historical warrior | 14 | – | – | – |
| L44 | a surface covering | 14 | – | – | – |
| L45 | a kind of timber | 13 | – | – | – |
| L46 | a tulip type | 9 | – | – | – |
| L47 | an aircraft part | 14 | – | – | – |
| L48 | a traffic sign | 15 | billboard, traffic light | milestone | Advertising, signals and markers versus traffic signs. |
| L49 | a tarot card | 14 | – | – | – |
| L50 | an electricity experiment or device | 12 | – | – | – |
| L51 | a bathroom cosmetic | 15 | – | – | – |
| L52 | an aquarium fish | 14 | – | – | – |
| L53 | a constrictor snake | 9 | – | – | – |
| L54 | a pakistani or bengali dish | 11 | – | – | – |
| L55 | a screwdriver or wrench | 14 | – | impact driver | Driver versus wrench. |
| L56 | a creative professional | 15 | – | – | – |
| L57 | a solar system body | 15 | – | – | – |
| L58 | a cleaning machine | 14 | – | – | – |
| L59 | an armadillo or pangolin | 10 | – | – | – |
| L60 | a room in a home | 15 | – | – | – |

## Selected references

- [US National Archives on historical vellum, parchment and paper](https://www.archives.gov/preservation/formats/paper-vellum.html)
- [Rigger and liner terminology](https://jenniferbranch.com/PaintingWatercolor/Art-Lessons/Art-Lesson-Rigger-Brush.html)
- [IRWIN drill bit application guide](https://www.irwin.de/uploads/eu/products/brochure/8_masonry_drilling.pdf#page=17)
- [Formica rufa and ant defenses](https://urbanentomology.ucr.edu/sites/default/files/2020-05/2005_klotz_et_al._adverse_reactions_to_ants_other_than_impor.pdf#page=2)
- [Oilbird family](https://www.birdguides.com/Species-Guide/ioc/steatornithidae/)
- [Training input](https://github.com/xmarre/SemanticExpansion/blob/a39029ace5bb1f8edc384c6802f904eaa9a4dbcd/training/replacement/frozen/entries.json) and [selector development filtering](https://github.com/xmarre/SemanticExpansion/blob/a39029ace5bb1f8edc384c6802f904eaa9a4dbcd/semantic_expansion/slots/learned_feedback.py#L538-L598)

