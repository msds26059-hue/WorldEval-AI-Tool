# WorldEval-TTDS: Action-Grounded Trajectory Audit

**Uzair Nawaz · MSDS26059 · MS Data Science · Information Technology University, Lahore**  
Tools and Techniques for Data Science · Instructor: Dr. Wasim Ahmad Khan

WorldEval-TTDS is a CPU-based AI tool that learns to recognize observed motion in 2D trajectories, compares it with a requested action, and reports trajectory errors, confidence, failure cases and descriptive policy comparisons. It is a functional companion to the research direction **Automatic, Action-Grounded Evaluation of World Models for Policy Assessment**.

**This is an independent educational prototype, not the published [WorldEval system by Li et al.](https://arxiv.org/abs/2505.19017), its implementation, or an established world-model benchmark.** All reported data and controller tasks are synthetic. The tool does not generate video or track objects. The broader proposal studies external model outputs and independent policy validation; those experiments remain future research.

## What works

* CSV upload with strict schema, finite-number, step, label and reference validation.
* Genuine logistic regression and random forest fitting on ten motion-only features.
* Separate training, calibration, validation and test scene groups; exact-copy checks across splits.
* Temperature calibration, raw/calibrated probability comparison and explicit confidence coverage.
* Learned and geometric command diagnostics, with validation-based score selection.
* Origin-aligned reference trajectories, average/final displacement error and error curves.
* Policy tables, episode and failure filters, observed/reference SVG paths, held-out confusion matrix and classifier report.
* Client-side CSV and JSON export; reproducible experiments, figures, source code and test logs.

**Verified on 20 December 2026:** all 42 automated tests passed, and the synthetic experiment was rerun. Its scientific numerical outputs match the original manuscript run within absolute tolerance 1e-10 (runtime and environment metadata are not expected to match). Twelve browser checks also passed, including training, CSV upload, filters, trajectory rendering and exports. Genuine screenshots are in `assets/screenshots/`.

The sandbox blocks direct Chromium navigation to localhost. Browser verification therefore loaded the original interface assets and used a local Python HTTP bridge to the running, unmodified `app.py`; scores and interface results were not mocked. This is a limitation of the verification environment, not a change needed to run the application on a normal laptop. See [VERIFICATION_2026-12-20.md](VERIFICATION_2026-12-20.md).

## Quick start: Windows PowerShell

Python **3.12** is recommended to match the tested interpreter. Install Python first if `py` is not recognized. Extract the source archive and open PowerShell in the directory containing this README and `app.py`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open **http://127.0.0.1:8000** in your browser. Click **Load synthetic demo**. For a real upload demonstration, click **Sample CSV**, choose the downloaded file, and click **Validate & evaluate**. Stop the local server with `Ctrl+C`.

These PowerShell commands are a documented Windows target; **Windows was not tested**. Python 3.11 is also an untested compatibility target. The original manuscript run used Linux/Python 3.12.16. The 20 December reproduction used Linux/Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. `requirements-lock.txt` records the exact observed package versions; `requirements.txt` provides compatible ranges. A clean installation on another operating system is not claimed to have been tested.

## Linux or macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

macOS was not tested. CPU execution is sufficient, and no GPU, model download or paid API is required. The application binds only to `127.0.0.1`; it is a local research application, not a public hosting service. If port 8000 is busy, run `python app.py --port 8001` and use the corresponding URL.

## Usage workflow

1. In **02 / Model**, choose Logistic regression or Random forest, then click **Train selected model**. The model fits only the documented built-in training groups. The calibration and validation groups remain separate. Uploading evaluation data does not retrain or tune the model.
2. In **01 / Data**, load the synthetic demo or select an evaluation CSV. Each accepted file produces a dataset summary and evaluation results. Invalid files produce a readable error rather than silently repaired motion.
3. In **03 / Analysis**, inspect hard action match, selected action score, retained coverage and policy outcomes. Policy averages are descriptive episode-weighted means; arbitrary uploads may contain different task mixes.
4. Filter by policy, inspect observed/reference paths and prefix errors, and optionally restrict the visible rows to mismatches or low-confidence cases. Low-confidence cases remain included in policy averages and exports.
5. Export all evaluated episodes to CSV or JSON. Expand the optional-label panel only when `observed_action` labels are supplied; the commanded action is never substituted for ground-truth observed motion.

The exact recording sequence is in [docs/Demo_Sequence.md](docs/Demo_Sequence.md).

## Architecture

```mermaid
flowchart TD
    A[Trajectory CSV] --> B[Schema and episode validation]
    B --> C[Motion-only features]
    C --> D[Calibrated action classifier]
    B --> E[Geometry and reference errors]
    D --> F[Command consistency diagnostics]
    E --> F
    F --> G[Policy summaries and failure inspection]
    H[Independent task outcomes] --> G
    G --> I[Dashboard and exports]
```

The Python standard library serves the local UI and JSON API. NumPy and SciPy provide numerical operations; scikit-learn fits the classifiers; Matplotlib produces the reproducible scientific plots. HTML/CSS/JavaScript and SVG make the dashboard work without a CDN, external chart service or API key. Models are reconstructed from the deterministic training CSVs on startup; no executable pickle or downloaded model checkpoint is required.

## Input contract

Required CSV columns are `policy,episode,step,command,x,y`. Each `(policy,episode)` needs 5–2,000 consecutive unique nonnegative integer steps and one fixed command from `left`, `right`, `up`, `down`, `stay`. The parser sorts initially unordered rows. Coordinates must be finite, in common units and a common frame, with positive y pointing up and uniform time steps. The upload limit is 8 MB and 100,000 rows.

Optional fields include paired `ref_x,ref_y`, an independently sourced `observed_action`, a shared `task_id`, binary `task_success`, and descriptive `scenario`. Supplied metadata must be complete and constant inside each episode. Missing coordinates, partial references, invalid commands, conflicting labels, duplicate/gapped steps, inconsistent row widths and nonfinite numbers are rejected. A constant reference is valid; missing references produce unavailable ADE/FDE, not zero error.

See [docs/Data_Card.md](docs/Data_Card.md) for the complete schema, generation assumptions, split procedure and limitations. Raw video upload is not supported. Extracted camera/robot paths require validated tracking, action mapping, time/scale/frame alignment and new external validation before interpretation.

## Dataset and experimental design

The synthetic recognition benchmark has **2,600 episodes in 260 disjoint scene groups**: 1,200 train, 400 calibration, 400 validation and 600 test. Every scene contains ten correlated episodes, balanced across the five latent generating actions. Shared scene drift, sensor noise and rotation coexist with episode-level speed variation, correlated noise and low-signal cases. Labels specify the latent generating direction; under ambiguous motion they are not a substitute for independent human annotations.

A separate demonstration uses six fixed synthetic controllers on **60 shared goal-and-obstacle tasks**, giving 360 episodes. Task success comes from final goal distance and collision geometry, independently of learned probabilities and action matching. A high-speed controller can follow the right direction yet overshoot. A straight-line controller can collide with an obstacle.

The model sees ten features, including the original six displacement/length statistics and four path/temporal statistics. Neither commands nor policy IDs enter the feature matrix. Temperature is fitted only on calibration groups. Lowest validation multiclass NLL selects the classifier; validation binary Brier selects the geometric mixture weight; validation balanced accuracy selects the binary consistency threshold. Test data do not choose these settings. Separate scene/task bootstraps use 1,000 resamples; frames are never treated as independent experimental units.

## Executed results

The exact values, data hashes, configuration, software versions and uncertainty are in [results/metrics.json](results/metrics.json). These are **synthetic test results**, not world-model video performance.

| Recognition method | Accuracy | Macro F1 |
|---|---:|---:|
| Training-scaled direction rule | 73.83% | 0.7605 |
| Logistic regression, selected on validation | **79.50%** | **0.8036** |
| Random forest | 78.83% | 0.7996 |

For logistic regression, the 95% scene-bootstrap accuracy interval is **76.0%–82.5%**, and the macro-F1 interval is **0.7705–0.8314**. A confidence threshold of 0.57, chosen on validation, retains **73.5%** of test episodes and gives **90.70%** observed-action accuracy among retained episodes. This is a measured coverage/accuracy tradeoff, not a guarantee for later uploads.

The geometric mixture selected **w=0** for both models. The score therefore reduces to the learned requested-action probability. Adding the proposed geometric component did not improve validation Brier; the project reports this negative result. Logistic temperature scaling also did **not** improve held-out NLL or ECE: raw NLL was about 0.5234 versus 0.5236 after scaling, and raw ECE was about 0.0199 versus 0.0286. Probability calibration must be measured rather than assumed.

Binary command correctness is imbalanced: only **124/600 (20.67%)** test commands match the latent observed action. An always-inconsistent baseline achieves 79.33% accuracy but 50% balanced accuracy. The selected score gives **88.00% raw accuracy, 89.16% balanced accuracy, AUROC 0.9629 and binary Brier 0.0593**, using its validation threshold of 0.20.

| Synthetic controller | Mean action score | Independent task success |
|---|---:|---:|
| Direct | 0.8632 | 68.33% |
| Fast | 0.8606 | 18.33% |
| Careful | 0.8313 | 95.00% |
| Noisy | 0.7794 | 35.00% |
| Confused | 0.4452 | 30.00% |
| Hesitant | 0.4398 | 18.33% |

Across these six fixed controllers, the selected action score has Spearman correlation **0.4348** with task success; the shared-task bootstrap interval is **−0.0290 to 0.7537**. The interval includes zero and the policy set is small and artificial. In particular, Fast receives a higher action score than Careful while achieving much lower success. This is evidence for keeping action fidelity and task outcomes separate, not for using action scores as a validated policy ranking.

![Executed model comparison](results/figures/model_comparison.png)

![Action scores and independent outcomes](results/figures/policy_comparison.png)

These are actual experiment figures, not screenshots of the application. Vector PDFs and PNGs for the confusion matrix, calibration, robustness, score ablation and trajectory examples are in `results/figures/`.

## Reproduce the work

From the repository directory, using the environment's Python executable:

```bash
python experiments/generate_data.py
python experiments/run_experiments.py
python -m unittest discover -s tests -v
```

On Windows, replace `python` with `.\.venv\Scripts\python.exe` if needed. The experiment script also regenerates datasets, so the first command is optional. Results and figures are written under `results/`; configuration is saved in `experiments/config.json`. Do not move data between splits or tune on the test results. Numerical performance is deterministic for the saved data and tested versions; wall-clock timings depend on hardware and load. The recorded numerical pipeline took about seven seconds on the execution host, excluding figure rendering and output saves; the 360-episode evaluation took about 0.08 seconds. These are observations, not latency guarantees.

**42 automated tests passed** in the executed environment. [results/test_log.txt](results/test_log.txt) records the run. Tests cover input failures, missing/constant references, known trajectory errors, translation invariance, feature leakage prevention, duplicate/cross-scene splitting, class coverage, probability normalization, calibration argmax preservation, policy task pairing, JSON serialization, startup, real CSV HTTP upload, model retraining and safe errors. Python compilation and JavaScript syntax checks also succeeded.

Optional rendered browser verification requires additional development tooling:

```bash
python -m pip install playwright
python -m playwright install chromium
python app.py
# In a second terminal with the same environment:
python experiments/browser_smoke.py
```

The script exercises training, file upload, filtering, SVG paths, CSV/JSON downloads and invalid input. On 20 December 2026, all 12 checks passed using system Chromium and the documented local HTTP bridge. Direct browser-to-localhost navigation was restricted in this sandbox. See [results/browser_verification.json](results/browser_verification.json) and `verification/sandbox_browser_bridge.py` for the method actually used.

## Repository map

| Path | Purpose |
|---|---|
| `app.py` | Local server, training and evaluation endpoints |
| `src/data_processing.py` | Strict CSV and episode validation |
| `src/feature_extraction.py` | Ten motion-only features |
| `src/action_classifier.py` | Logistic/RF fitting and temperature scaling |
| `src/evaluator.py` | Validation-selected scoring and episode evaluation |
| `src/evaluation_metrics.py` | Recognition, calibration, geometry and bootstrap metrics |
| `src/policy_evaluation.py` | Descriptive policy summaries and matched-task ranking |
| `src/synthetic_data.py` | Benchmark and controller/task generators |
| `src/visualization.py` | Scientific plots from actual results |
| `assets/` | HTML, CSS and JavaScript dashboard |
| `datasets/` | Four partition CSVs, sample evaluation data and task specifications |
| `models/model_card.json` | Reconstructible model configuration and scope |
| `experiments/` | Generation, experiment, legacy audit and optional browser scripts |
| `results/` | Executed JSON results, plots, logs and environment records |
| `tests/` | Core mathematical/schema tests and real HTTP route tests |
| `docs/` | Data card, metric definitions, earlier-code audit, demo sequence and references |

## Prior implementation and limitations

The earlier supplied prototype's 100% result was reproduced. It used separate RNG seeds and no command feature, but its strong cardinal velocities and small averaged noise made the classes unusually easy to separate. [docs/Prior_Implementation_Audit.md](docs/Prior_Implementation_Audit.md) explains the evidence and improvements. This is not a claim that the old and new percentages are comparable on the same dataset.

The current tool is limited to one fixed 2D command per episode, assumed common units/frame/time, and synthetic training. It has no raw-video tracker, physical plausibility metric, human labels, external established benchmark evaluation or real-robot evidence. Origin alignment hides absolute start errors. Net-motion diagnostics can miss detours. Classifier confidence is different from tracking confidence and may be unreliable under distribution shift. Score and task rankings can disagree; arbitrary uploaded task mixes do not support causal policy comparisons. Windows and Python 3.11 targets remain unverified. Browser checks passed using the documented sandbox bridge. The companion submission bundle contains two three-minute MP4s with local eSpeak narration, not ElevenLabs. GitHub and YouTube publication and Google Form submission have not been performed by the packaging process.

Future research should validate real extracted tracks, extend action representations, calibrate on target-domain scenes, compare with existing action-control benchmarks, obtain blinded human labels, and evaluate fixed policies on independent matched tasks. These are proposed extensions, not completed functions.

## Research references

The project builds on existing work and does not claim the first action-grounded evaluator or the first world-model-based policy ranking. Key sources include [WorldEval](https://arxiv.org/abs/2505.19017), [dWorldEval](https://proceedings.mlr.press/v306/li26hi.html), [MiraBench](https://arxiv.org/abs/2605.29360), [Astra](https://arxiv.org/abs/2512.08931), [VBench](https://openaccess.thecvf.com/content/CVPR2024/html/Huang_VBench_Comprehensive_Benchmark_Suite_for_Video_Generative_Models_CVPR_2024_paper.html), [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html) and [selective classification](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html). Exact verified citation metadata is in [docs/References.md](docs/References.md); the research paper provides the broader literature synthesis.

## Publishing to GitHub

This package is GitHub-ready source, not evidence of a published repository. After reviewing it, create a new **public** repository in your own GitHub account, use **Add file → Upload files**, and upload the contents of this directory. Do not upload only the ZIP. Check that `README.md`, `app.py`, `src`, `datasets`, `experiments`, `tests` and `results` appear at the repository root. Commit the files, copy the repository URL, and verify it in a signed-out/private browser window before submission. Exclude local virtual environments, credentials and unrelated personal files. A private repository is also permitted by the supplied final instructions when `drwasimahmadkhan` is added as a collaborator. Ensure reviewer access before submitting the URL. The final project package includes a field-by-field upload guide.

License: [MIT](LICENSE), for this educational source and generated synthetic data. Referenced papers and external software retain their own licenses. AI-assisted preparation must be disclosed according to course policy; the student should run the tool, understand the code and defend the results rather than infer authorship from AI-detection scores.
