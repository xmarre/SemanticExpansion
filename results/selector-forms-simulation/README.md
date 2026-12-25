# Simulation of selector forms

`forms.jsonl` holds one run in each line, made with `python -m semantic_expansion.selector_forms` on the CPU. No model was used. Reading: [selector-forms.md](../../docs/architecture/selector-forms.md).

- `form`, `contexts`, `steps`, `seed`, and for `levels` also `entries` and `levels`, are the arguments of the run.
- `new` and `trained` are categories. Below them stands each reading: `code`, `rule`, `decoder`, `decoder without context`, or `state` for forms that write it directly.
- Some short runs do not contain `decoder without context`. This reader has its own random numbers and changes no other value.
