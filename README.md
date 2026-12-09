# Is LLM self-consistency a usable signal for routing annotation work?

## Project description

The project is a part of the Natural Language Processing course at the Warsaw University of Technology. The project's goal is to check whether self-consistency across LLM reruns predicts correctness of multilabel annotations of manipulation techniques in English and Polish texts and supports cost-effective human-model routing. Negative results are considered valid research outcomes.

Authors: Tymoteusz Urban, Sebastian Trojan, Mateusz Nizwantowski  
Supervisor: Soveatin Kuntur - soveatin.kuntur.dokt@pw.edu.pl

## Useful Resources

- course main repo: https://github.com/grant-TraDA/NLP-2026W
- reports (LaTeX sources): `latex/`

| Phase | Deliverables | Points | Deadline |
| --- | --- | ---: | --- |
| 1. Literature review and concept | Report (max. 4 meaningful pages): state of the art (SOTA) and relevant datasets | 10 | 4.11 |
| 2. Reproducible PoC | Merge request with source code; EDA notebooks; preliminary models that reproduce; presentation with revised SOTA; updated report | 20 | 2.12 |
| 3. Complete solution | Extended report covering all phases, results, and analysis; merge request; final presentation | 30 | 13.01.2027 |

### Self-check before you submit

- [ ] Contribution table, one row per person, with hours — without it the report is not accepted, in every phase
- [ ] LLM-use declaration — same rule
- [ ] README that lets a stranger run one experiment
- [ ] Runtime and memory measured and reported
- [ ] Every number in every table says which split it comes from
- [ ] Every preprint checked for a published version
- [ ] Data statement present
- [ ] Rebuttal answers every review point AND every Q&A question, at a named place, checkably
- [ ] Correct template, submitted on time
- [ ] Folder named surname_surname_surname, same order as Milestone 1

## Environment

One Docker image holds everything: vLLM (as a Python library or as an OpenAI-compatible server), the analysis stack, JupyterLab and pytest. Python packages are pinned in `uv.lock`; model weights are pinned to a Hugging Face commit in `configs/models.yaml`. Both team GPUs are supported: RTX 4070 SUPER (12 GB, sm_89) and RTX 5070 Ti (16 GB, sm_120).

| Component | Version |
| --- | --- |
| vLLM | 0.33.0 |
| PyTorch | 2.14.0, CUDA 13.0 |
| Python | 3.12 (uv-managed) |
| Base image | `nvidia/cuda:13.0.3-devel-ubuntu24.04` |

### Host requirements

- Linux, or Windows with WSL2.
- NVIDIA driver **580 or newer**: `nvidia-smi` must report `CUDA Version: 13.0` or higher.
- Docker with the NVIDIA runtime. On Ubuntu with apt-installed Docker: install `nvidia-container-toolkit`, then `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`. The snap Docker package already includes the runtime. Test with:
  `docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all ubuntu:24.04 nvidia-smi`
- Docker Desktop on Windows has no `nvidia` runtime: replace `runtime: nvidia` with `gpus: all` in `compose.yaml`.
- About 20 GB of disk for the image (18 GB measured), plus 6–8 GB per model.

### First run

```bash
cp .env.example .env            # set GPU_MEM_UTIL for your card; HOST_UID/HOST_GID if not 1000
docker compose build
docker compose run --rm dev python scripts/check_env.py
```

`check_env.py` checks that the installed packages match `uv.lock`, that the driver and GPU are supported, and that vLLM loads Bielik, generates text, returns log-probabilities and reproduces seeded samples. It writes `outputs/env_check/<gpu>.json`. Commit that file so the reports from both machines can be compared.

### Daily use

```bash
docker compose run --rm dev                   # shell with the GPU; the repo is mounted at /workspace
docker compose up jupyter                     # JupyterLab, URL with token in the log; http://127.0.0.1:8888
MODEL=pllum docker compose up vllm            # OpenAI-compatible API at http://127.0.0.1:8000/v1
docker compose run --rm dev pytest                # CPU-only tests, a few seconds
```

The repository is bind-mounted, so code edits take effect without rebuilding. The host Hugging Face cache (`~/.cache/huggingface`) is mounted too, so weights are downloaded once. vLLM, Triton and torch.compile caches persist in the `cache` volume. Rebuild only when `pyproject.toml` or `uv.lock` changes.

### Models

`configs/models.yaml` pins each model's repository and commit. Load models in code through `routing.models` (`make_llm(get_model("bielik"))`), so every script and notebook uses the same revision, engine arguments and chat-template settings.

| Key | Weights | Role |
| --- | --- | --- |
| `bielik` | speakleash/Bielik-11B-v3.0-Instruct-awq (official AWQ) | study |
| `pllum` | mozarcik/PLLuM-12B-chat-2512-awq (community AWQ) | study |
| `mistral_nemo` | pbhappliedsystems/Mistral_Nemo_Instruct_2407_4bit_AWQ_Async (community AWQ) | study |
| `gemma4_e2b` | google/gemma-4-E2B-it-qat-w4a16-ct (official QAT, 4-bit) | smoke tests and speed only; text-only, thinking off |

```bash
docker compose run --rm dev python scripts/check_env.py --model gemma4_e2b   # smoke test any model
docker compose run --rm dev python scripts/bench.py                          # tokens/s for all models
```

`bench.py` runs each model on 100 SemEval PL paragraphs × 5 samples, with every completion forced to 256 new tokens, plus a single-request decode test. It writes `outputs/bench/<gpu>.json`.

Measured on the RTX 4070 SUPER (12 GB), 22 Nov 2026, `max_model_len` 2048:

| Model | single request, tok/s | batch, output tok/s | paragraphs/s (5 samples each) | batch-invariant: single / batch tok/s | prompt tokens | engine limits |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| gemma4_e2b | 181 | 5,521 | 4.31 | 31 / 2,435 | 153 | util 0.82 |
| bielik | 71 | 1,291 | 1.01 | 8 / 334 | 209 | util 0.82 |
| pllum | 61 | 936 | 0.73 | does not fit | 155 | util 0.86, 32 seqs, 2048 batched tokens |
| mistral_nemo | 63 | 922 | 0.72 | does not fit | 155 | util 0.86, 32 seqs, 2048 batched tokens |

- Bielik's tokenizer needs about 35% more tokens than the others for the same paragraphs (prompt tokens column), so compare models in paragraphs/s, not tok/s.
- On 12 GB, the 12B models run only with the limits shown (see `.env.example`). Their KV cache then holds about 4,100 tokens, roughly 9 sequences in flight, so batch throughput is capped by memory. In batch-invariant mode they do not start at all. Run them on the 16 GB card.
- Batch-invariant mode costs 4× batch throughput for Bielik and 2.3× for Gemma.

### Changing dependencies

Edit `pyproject.toml`, then refresh the lock and rebuild:

```bash
docker run --rm --user "$(id -u):$(id -g)" -e UV_CACHE_DIR=/uvc -e HOME=/uvc \
  -v ~/.cache/uv:/uvc -v "$PWD":/w -w /w ghcr.io/astral-sh/uv:0.13.9-python3.12-trixie-slim uv lock
docker compose build
```

Commit `pyproject.toml` and `uv.lock` together, and both of us rebuild. Changing the vLLM version also changes torch, CUDA and the kernels, so rerun `check_env.py` on both GPUs afterwards.

### Without Docker

On Linux with driver 580 or newer, `uv sync && source .venv/bin/activate` installs the same locked packages. Also `export VLLM_USE_FLASHINFER_SAMPLER=0`, which `compose.yaml` sets for you. Docker is still the reference environment.

### Reproducibility

**A seed alone does not make vLLM's sampled outputs reproducible.** vLLM gives each of the `n` samples its own seed, so the random draws are fixed. The logits are not: GPU kernels give slightly different numbers depending on how many sequences share a batch, and the batch composition at each step depends on request timing. When a random draw lands near a token boundary, those tiny differences flip the sampled token, and the completion diverges from there. Measured on the 4070 SUPER with Bielik (5 samples × 2 prompts, seed 1234, repeated in one process and across processes):

| `VLLM_BATCH_INVARIANT` | greedy | seeded `n=1` | seeded `n=5`, same process | seeded `n=5`, new process |
| --- | --- | --- | --- | --- |
| `0` (default) | identical | identical | 1 of 4 repeats differed | differed |
| `1` | identical | identical | identical | identical (same hash in 3 processes) |

`VLLM_BATCH_INVARIANT=1` (in `.env`, or `docker compose run -e VLLM_BATCH_INVARIANT=1 ...`) switches vLLM to batch-invariant kernels; 4-bit weights are then dequantized for a deterministic matmul instead of using the fast Marlin kernel. `outputs/bench/` holds the speed in both modes. `check_env.py` reports whether seeded samples reproduced.

Across the two GPUs, outputs are not expected to match even in batch-invariant mode, because each architecture uses different kernels. Compare `greedy_fingerprint` in the two env reports to see. In practice, run all reruns for a given model × prompt × item set on one GPU, and record the GPU in every run log.

## Data

### SemEval-2023 Task 3 (English and Polish, subtask 3)

The SemEval files are **not in the submitted code**. The organisers allow use "only in the context of this shared task, and only for scientific research purposes" and forbid redistribution, so everyone has to download them on their own:

1. Register a team at https://propaganda.math.unipd.it/semeval2023task3/ (the page asks for a member with a public research profile or a research affiliation; our team of students was accepted). The passcode arrives by e-mail; download the data from the team page.
2. For `en` and `pl`, copy `train-labels-subtask-3.txt`, `train-labels-subtask-3.template`, `dev-labels-subtask-3.txt` and `dev-labels-subtask-3.template` to `data/sem_eval/<lang>/`.
3. Run `python scripts/prepare_semeval.py`. It needs only pandas, so it runs in the Docker shell or in the CPU environment below, in a few seconds. It writes `data/sem_eval/en.csv` (12,625 paragraphs) and `data/sem_eval/pl.csv` (3,110), one row per paragraph with a 0/1 column per technique. It also recovers 16 Polish paragraphs that are glued to the previous line in the raw text file. The SemEval cells of `notebooks/02_data_preparation.ipynb` run the same script.

`data/sem_eval/task3_def.csv` (the 23 technique names with the short English definitions that the prompts use) is in the repository. Test labels are not public, so only train and dev are used: `routing.semeval.load` splits train by whole articles into `pool` (70%) and `val` (30%, seed 0), and the official dev split is our test set.

### MIPD

MIPD (CC BY-NC-ND 4.0) comes from https://github.com/ArkadiusDS/MIPD. The files we use are already in `data/mipd/` (`articles.csv`, `manipulation.csv`, `intention.csv`, `credibility.csv`), built from the original files: the first three with the MIPD cells of `notebooks/02_data_preparation.ipynb` (which need MIPD's own files, not in this repository, copied to `data/mipd/`), and `credibility.csv` (credible or disinformative) from the `data/disinformation/` folder of MIPD. Techniques were annotated only in disinformative articles.

## Reproducing the results

All commands run from the repository root. Outputs go to `outputs/`, which is git-ignored, because raw model answers stay private.

### Without a GPU (about 3 minutes)

Two results of the Phase 2 report need no GPU and no model download, only the SemEval CSVs from above. You need [uv](https://docs.astral.sh/uv/) (tested with 0.13.9; `pip install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`). The packages get the versions in `uv.lock`, without vLLM and PyTorch:

```bash
uv venv -p 3.12 .cpu
uv export -q --frozen --no-hashes --no-emit-project -o .cpu/constraints.txt   # versions from uv.lock
VIRTUAL_ENV=.cpu uv pip install -c .cpu/constraints.txt \
    pandas numpy scipy scikit-learn matplotlib pyyaml tqdm nbconvert ipykernel pytest   # ~30 s
VIRTUAL_ENV=.cpu uv pip install --no-deps -e .
.cpu/bin/python scripts/frontier_opus.py analyze   # frontier check (Claude Opus 5.5 vs Bielik), ~10 s
.cpu/bin/python scripts/semeval_baselines.py      # baselines without an LLM, PL, ~1 min
.cpu/bin/pytest -q                                # 8 tests, ~2 s
```

`uv.lock` covers Linux on x86-64 only (WSL2 included). Elsewhere the constraints do not apply and newer versions are installed.

`frontier_opus.py analyze` reads the saved answers in `data/frontier/` and prints the numbers of the frontier check in the report, e.g.:

```
identical answers in all 5 calls: 56.6%
  Opus 5.5 (vote of 5)     exact-set 0.288 [0.14, 0.46]  micro-F1 0.383  recall 0.573  right on non-empty gold 7/119
  Opus    Jaccard agreement          0.607 [0.54, 0.69]
  Opus    control: fewer techniques  0.957 [0.93, 0.98]
```

`semeval_baselines.py` should print, for the Polish dev split, exact-set accuracy 0.471 for always answering "no technique" (the floor in the EDA section) and micro-F1 0.288 for TF-IDF with logistic regression.

The EDA notebook runs on a CPU too, in about 10 s. It rewrites the figures `latex/img/eda_*.pdf` (only their creation date changes) and saves the executed copy in `.cpu/nb/`:

```bash
.cpu/bin/jupyter nbconvert --to notebook --execute --output-dir .cpu/nb notebooks/03_eda.ipynb
```

### With a GPU: the proof of concept

The PoC (Item "Proof of concept" in the report) uses the Docker environment above and the validation split only. The first run downloads the image layers (the built image takes 18 GB) and the weights: 5.8 GB for Bielik and 7.8 GB each for PLLuM and Mistral-NeMo. For each model (`bielik`, `pllum`, `mistral_nemo`) and language (`pl`, `en`) there are three runs:

```bash
M=bielik; L=pl
docker compose run --rm dev python scripts/semeval_llm.py --model $M --lang $L --roles val --method list \
    --samples 5 --temperature 1 --top-p 0.95 --top-k 64          # five samples -> <M>_list_t1_s5
docker compose run --rm dev python scripts/semeval_llm.py --model $M --lang $L --roles val --method list      # greedy -> <M>_list
docker compose run --rm dev python scripts/semeval_llm.py --model $M --lang $L --roles val --method perlabel  # P(Yes) -> <M>_perlabel
```

On a 12 GB card, PLLuM and Mistral-NeMo need `GPU_MEM_UTIL=0.86 MAX_NUM_SEQS=32 MAX_NUM_BATCHED_TOKENS=2048` in `.env` and `--max-model-len 3072` (see "Models" above); `semeval_llm.py` takes the context length from `--max-model-len` (default 8192), not from `MAX_MODEL_LEN`. Runs are written to `outputs/semeval_<lang>/<run>/`.

The 18 runs took 1.8 GPU-hours on the RTX 4070 SUPER, plus 36–58 s to load the model for each run (report, Table "runtime"): per language and model, 2–9 min for five samples, 1–3 min for the greedy answer and 5–20 min for P(Yes). Each run's `config.json` records its options, the model revision and the engine settings, and also the git commit, the vLLM and PyTorch versions, the GPU and `VLLM_BATCH_INVARIANT`. Runs made before 9 Dec 2026, including those of the PoC, have only the options and the model revision; they were all made on the RTX 4070 SUPER with the versions in `outputs/env_check/`.

Then the analysis, for `--lang pl` and `--lang en`:

```bash
docker compose run --rm dev python scripts/self_consistency.py \
    bielik_list_t1_s5 pllum_list_t1_s5 mistral_nemo_list_t1_s5 --lang pl
docker compose run --rm dev python scripts/consistency_signals.py \
    bielik_list_t1_s5 pllum_list_t1_s5 mistral_nemo_list_t1_s5 --lang pl \
    --greedy bielik_list pllum_list mistral_nemo_list --perlabel bielik_perlabel pllum_perlabel mistral_nemo_perlabel
docker compose run --rm dev python scripts/signal_combination.py bielik pllum mistral_nemo --lang pl
docker compose run --rm dev python scripts/self_consistency_figure.py   # after self_consistency.py for pl and en
```

They give Table "Self-consistency against free controls" (`outputs/self_consistency/<lang>/signals_val.json` and the output of `signal_combination.py`) and the PoC figure (`latex/img/poc_self_consistency.pdf`). The analysis needs no GPU: with the runs in `outputs/`, the same commands with `.cpu/bin/python` instead of `docker compose run --rm dev python` take about 1.5 min for both languages, almost all of it in `signal_combination.py`. Sampled answers are not bit-for-bit reproducible on a GPU (see "Reproducibility" above), so expect the AUROC values to move within their bootstrap intervals, not to match exactly.

Two groups of numbers in the report come from the first version of the pipeline, on branch `poc-pipeline` (its README has the commands): those marked "earlier pipeline" and the gpt-6-luna part of the frontier check.

### Settings and where the metrics are computed

Every setting of the runs is in the commands above and in the report (Appendix "Experimental settings and hardware").

- Sampling: temperature 1, top-p 0.95, top-k 64, seed 0. These are the defaults in the `generation_config.json` of Gemma 4 E2B (our smoke-test model); the three study models ship no sampling defaults. Only the temperature was varied (0.5, 1 and 1.5 for Bielik on the Polish validation split; report, question 10).
- Tuned on the validation split only: the per-technique thresholds (`routing.semeval.tune_thresholds`), applied unchanged to the test split. The baselines' settings (TF-IDF with logistic regression, C = 4; k = 10 neighbours) are fixed in `scripts/semeval_baselines.py`.
- Split: `routing.semeval.load` splits the official training data by whole articles (70% pool, 30% validation, seed 0); the official dev split is the test set.
- Task metrics (micro-F1, macro-F1 over techniques present, exact-set accuracy): `routing.semeval.evaluate`, with scikit-learn.
- Consistency scores (−H, Jaccard, modal set) and the vote: `sampled_table` in `scripts/consistency_signals.py`. AUROC: `auc` there (scikit-learn; ties count half). Accuracy of the accepted share: `accepted_accuracy`.
- Bootstrap intervals: `auc_ci` (`consistency_signals.py`) and `bootstrap_ci` (`self_consistency.py`) resample paragraphs; `delta_ci` (`signal_combination.py`) and `frontier_opus.py` resample whole articles.

`pytest` checks the consistency scores, the AUROC, the task metrics and the thresholds on hand-computed examples, the CSV builder (including glued paragraphs), and the split sizes (617 PL and 2,682 EN validation paragraphs).

### Known gaps and assumptions

- **Data access.** SemEval needs registration with the organisers (see "Data"). Without it, nothing in this README can be reproduced: even the frontier check, whose saved answers (labels only) are in `data/frontier/`, reads the gold labels from the SemEval CSVs. The official test labels were never released, so the dev split is our test set.
- **Raw outputs are private.** The model answers in `outputs/` are not in the repository (see the data statement in the report), so the analysis scripts can be checked only on new GPU runs.
- **GPU reruns differ slightly.** In vLLM's default mode, seeded samples depend on how requests are batched. `VLLM_BATCH_INVARIANT=1` makes them repeatable, but the 12B models do not fit in that mode on 12 GB.
- **Platform.** The lock and the Docker image cover Linux on x86-64 with an NVIDIA driver 580 or newer. The image pins its base image and Python packages; the build tools installed with apt are not pinned.
- **MIPD.** The four CSVs are in the repository; rebuilding them needs MIPD's own files from its GitHub repository.
