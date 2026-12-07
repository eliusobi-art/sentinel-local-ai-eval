# Run it on Colab (no Google Drive copy needed)

The notebook clones this repository, installs the dependencies, runs the
evaluation and then runs the exported GGUF offline.

1. Open the notebook `sentinel-eval-colab.ipynb` in Colab
   (File -> Upload notebook, or open the raw file from this repo).
2. Runtime -> Change runtime type -> **T4 GPU** (CPU also works, slower).
3. Press "Run all".

It does:

```bash
git clone --depth 1 https://github.com/eliusobi-art/sentinel-local-ai-eval.git
cd sentinel-local-ai-eval
pip install "torch>=2.4" "transformers>=4.44" "peft>=0.12" "gguf>=0.10"
python3 evaluar.py --datos datos/compacto --salida salida/compacta
python3 demo.py --gguf salida/sentinel-qwen2.5-0.5b-q4_k_m.gguf
```

If the trained adapter is not in the repository yet, the notebook falls back to
training it from scratch (about 5 hours on a T4 with the compact dataset) and
then exports and evaluates it, so it always ends with a result.

To run the whole thing on a free CPU-only Colab, use `datos/compacto` (the
default) and expect roughly 70-80 seconds per step.
