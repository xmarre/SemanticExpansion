# SemanticExpansion

Research into model-integrated mechanisms that let pretrained image generators express more of the concepts they already know when the prompt is generic.

Example: a model that can draw a recognizable Heliconia when asked for one may still answer `tropical plants` with a narrow set of palms and indistinct leaves. The project measures that gap, locates its cause inside the model, and tests internal interventions that close it. The first target model is Krea 2.

The project does not develop prompt expansion, wildcards or concept lookup tables. Those serve only as evaluation baselines.

The mechanism is an open research question. Research documents separate literature findings, source-code facts, hypotheses and empirical results.

Current evidence, ranking of the routes and next step: [docs/research-status.md](docs/research-status.md).
