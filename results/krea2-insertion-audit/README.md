# Insertion audit

`audit.py` traces the token ids, rows and groups that marked-phrase expansion produces. `audit.json` is its output for node commit `2c1b5e1` with the tokenizer change of PR 33 (`123b631`) and ComfyUI `7ad7adb`, on a CPU in 10 s, with PyTorch 2.16.0 and transformers 5.22.1.

Names come from a fixed table. The checks under `structure` use small random networks, so they show which inputs can influence which outputs, not the size of an effect in Krea 2.

Interpretation: [`docs/architecture/semantic-insertion.md`](../../docs/architecture/semantic-insertion.md).
