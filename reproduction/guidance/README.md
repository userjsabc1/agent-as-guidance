Run from the HOIDiNi directory using its GRAB dependencies and checkpoints. Set GRAB_ORIG_DATA_PATH, SMPL_MODELS_DATA, TMP_DIR and PYTHONPATH (include the project root). Set HOI_BERT_PATH to the local DistilBERT tokenizer/config directory. Compile the renderer with `c++ -O3 -shared -fPIC reproduction/guidance/hoi_tri.cpp -o /tmp/hoi_tri.so`.

Archive existing guidance_l020 outputs and create an empty guidance_l020 directory in each case before a fresh run. Launch one process per case with `CASE_NAME=s10_flute_pass_1 python reproduction/guidance/grab3_run.py`, substituting the appropriate case name. An external editor must handle each ready marker. Read prompt.txt, save x_prime.npy and decision.json, create preview_request, review candidate.mp4 after preview_done, then create reviewed. The sampler waits for the editor at every step.

Each comparison.mp4 shows the baseline on the left. The archived step directories contain the actual prompts, decisions, inputs, candidates and blended poses. After sampling all cases, run reproduction/guidance/eval3replay.py followed by reproduction/guidance/metrics3.py with the same interpreter and environment. Replay requires the locally generated phase1.pt and dno.pt checkpoints.


The prompt uses the Python interpreter that launches the sampler. Blender defaults to the command on PATH. Override its location with `HOI_BLENDER`. Edit the default template at `reproduction/grab_denoising/s10_flute_pass_1/PROMPT.md`, or select another UTF-8 template with `HOI_PROMPT_TEMPLATE`. Run from the HOIDiNi root, for example:

```bash
HOI_BLENDER=/path/to/blender HOI_PROMPT_TEMPLATE=/path/to/PROMPT.md \
  CASE_NAME=s10_flute_pass_1 /path/to/env/bin/python reproduction/guidance/grab3_run.py
```

Placeholders include `{python_executable}`, `{blender_executable}`, `{text_prompt}`, `{step_index}`, `{num_steps}`, `{timestep}` and `{context_frames}`. See `prompt_at` in `grab3_impl.py` for the complete list. The sampler restores the original 15 conditioning frames before preview and fusion, and saves the accepted, prefix-restored edit as `x_prime.npy`.
