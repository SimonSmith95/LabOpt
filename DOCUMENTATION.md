# LabOpt — Lab Optimisation Tool
## Complete Documentation

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Installation & Setup](#2-installation--setup)
3. [How to Use the Application (GUI Walkthrough)](#3-how-to-use-the-application-gui-walkthrough)
   - 3.1 [Launching the GUI](#31-launching-the-gui)
   - 3.2 [Loading Your CSV File](#32-loading-your-csv-file)
   - 3.3 [Configuring Parameters](#33-configuring-parameters)
   - 3.4 [Setting Objectives](#34-setting-objectives)
   - 3.5 [Choosing Batch Size, n-Batches and Sampler](#35-choosing-batch-size-n-batches-and-sampler)
   - 3.6 [Running the Optimisation Loop](#36-running-the-optimisation-loop)
   - 3.7 [Entering Batch Results](#37-entering-batch-results)
   - 3.8 [Saving and Resuming Sessions](#38-saving-and-resuming-sessions)
   - 3.9 [Design Space Visualisation](#39-design-space-visualisation)
   - 3.10 [Defining Parameter Constraints](#310-defining-parameter-constraints)
   - 3.11 [Objective Boundaries (Feasibility Filters on Measured Results)](#311-objective-boundaries-feasibility-filters-on-measured-results)
   - 3.12 [Context Variables (Uncontrollable Environmental Conditions)](#312-context-variables-uncontrollable-environmental-conditions)
   - 3.13 [Dataset Statistics (Analysis tab)](#313-dataset-statistics-analysis-tab--dataset-health-sub-tab)
   - 3.14 [Power Analysis — Sample Size Calculator](#314-power-analysis--sample-size-calculator)
   - 3.15 [Exporting Reports](#315-exporting-reports)
   - 3.16 [Surrogate Validation](#316-surrogate-validation)
   - 3.17 [Data Workshop — Cleaning & Preparing Your Dataset](#317-data-workshop--cleaning--preparing-your-dataset)
4. [Headless / Scripting Mode](#4-headless--scripting-mode)
5. [Codebase Architecture](#5-codebase-architecture)
   - 5.1 [File Map](#51-file-map)
   - 5.2 [Module Dependency Diagram](#52-module-dependency-diagram)
   - 5.3 [The Ask / Tell Cycle](#53-the-ask--tell-cycle)
6. [Module Reference](#6-module-reference)
   - 6.1 [parameter_config.py](#61-parameter_configpy)
   - 6.2 [csv_loader.py](#62-csv_loaderpy)
   - 6.3 [sampler_utils.py](#63-sampler_utilspy)
   - 6.4 [optuna_builder.py](#64-optuna_builderpy)
   - 6.5 [session_manager.py](#65-session_managerpy)
   - 6.6 [worker.py](#66-workerpy)
   - 6.7 [GUI Widgets](#67-gui-widgets)
   - 6.8 [main.py & BHOP.py](#68-mainpy--bhoppy)
   - 6.9 [contextual_sampler.py](#69-contextual_samplerpy)
7. [Validation Script (validate_perovskite.py)](#7-validation-script-validate_perovskitepy)
   - 7.1 [What It Validates and Why](#71-what-it-validates-and-why)
   - 7.2 [How to Run It](#72-how-to-run-it)
   - 7.3 [Configuration Constants](#73-configuration-constants)
   - 7.4 [Section-by-Section Breakdown](#74-section-by-section-breakdown)
   - 7.5 [Output Files](#75-output-files)
   - 7.6 [Interpreting the Pass/Fail Report](#76-interpreting-the-passfail-report)
8. [Configuration Reference](#8-configuration-reference)
9. [Common Adjustments & Recipes](#9-common-adjustments--recipes)
10. [Troubleshooting](#10-troubleshooting)
11. [Assumptions, Limitations & When to Trust the Results](#11-assumptions-limitations--when-to-trust-the-results)
    - 11.1 [Data Assumptions](#111-data-assumptions)
    - 11.2 [Optimizer Assumptions](#112-optimizer-assumptions)
    - 11.3 [Validation Caveats](#113-validation-caveats)
    - 11.4 [When to Use LabOpt](#114-when-to-use-and-when-not-to-use-labopt)
    - 11.5 [Reporting and Reproducibility](#115-reporting-and-reproducibility)
12. [Design of Experiments (DoE)](#12-design-of-experiments-doe)
    - 12.1 [What is a DoE and Why Does it Matter?](#121-what-is-a-doe-and-why-does-it-matter)
    - 12.2 [Supported Strategies](#122-supported-strategies)
    - 12.3 [The Surrogate Readiness Formula](#123-the-surrogate-readiness-formula)
    - 12.4 [DoE Workflow in LabOpt](#124-doe-workflow-in-labopt)
    - 12.5 [Assumptions and Limitations](#125-assumptions-and-limitations)
    - 12.6 [Coverage Metrics Explained](#126-coverage-metrics-explained)
    - 12.7 [Exporting DoE Results](#127-exporting-doe-results)
13. [Session Naming & Multi-User Deployment](#13-session-naming--multi-user-deployment)
    - 13.1 [Project Names and Researchers](#131-project-names-and-researchers)
    - 13.2 [Environment Variables for Docker / Shared Lab](#132-environment-variables-for-docker--shared-lab)
    - 13.3 [Session Browser](#133-session-browser)
    - 13.4 [Backward Compatibility](#134-backward-compatibility)

---

## 1. Project Overview

**LabOpt** is a lab-facing optimisation tool. It wraps the
[Optuna](https://optuna.org/) optimisation framework in a clean PySide6 GUI,
making it practical for wet-lab or materials-science workflows where:

- Experiments are run in **batches** (you ask the model for N suggestions,
  run them in the lab, then return the measured results).
- The experiment parameters are described by a **CSV file** you already have
  (historical data or an experiment log).
- The user needs to be able to **pause, close, and resume** the optimisation
  across days or weeks.

### What each part does

| File / folder | Role |
|---|---|
| `main.py` | GUI entry point — call `python main.py` |
| `main_window.py` | Full PySide6 application window |
| `LabOpt_logo.png` | Application logo (toolbar + window icon) |
| `parameter_config.py` | Data models shared across the whole app |
| `csv_loader.py` | Reads CSV, auto-detects column types |
| `sampler_utils.py` | Dead-region-aware parameter sampling |
| `optuna_builder.py` | Creates the Optuna study, ask/tell API |
| `session_manager.py` | Saves / loads session state to JSON + SQLite |
| `worker.py` | Background QThread running the BO loop |
| `param_card_widget.py` | UI widget for one parameter |
| `batch_results_dialog.py` | Dialog to enter lab measurements |
| `dead_region_dialog.py` | Dialog to define forbidden parameter zones |
| `BHOP.py` | Headless scripting example (no GUI needed) — see `LabOpt` entry point |
| `test_backend.py` | Pytest test suite for all backend modules |
| `validate_perovskite.py` | Stand-alone validation suite for the perovskite dataset |
| `test_data/` | Example CSV and auto-generated session files |
| `validation_results/` | PNG plots and metrics CSV from the validation script |

---

## 2. Installation & Setup

### Requirements

- **Python 3.10+** (tested on 3.14)
- All dependencies in `requirements.txt`

### Install

```bash
pip install -r requirements.txt
```

The dependencies are:

| Package | Version | Purpose |
|---|---|---|
| `optuna` | ≥ 3.6 | Bayesian optimisation engine |
| `pyside6` | ≥ 6.7 | GUI framework |
| `pandas` | ≥ 2.0 | CSV handling |
| `numpy` | ≥ 1.26 | Numerical operations |
| `matplotlib` | ≥ 3.8 | Plots (validation script) |
| `sqlalchemy` | ≥ 2.0 | Optuna's SQLite backend |
| `scikit-learn` | ≥ 1.4 | RF surrogates (surrogate quality badge, importance, profiler) |
| `scipy` | ≥ 1.11 | Scientific utilities |
| `openpyxl` | ≥ 3.1 | Excel (.xlsx / .xls) file read / write |

> **Note for Windows users:** If you see a `UnicodeEncodeError` when running
> scripts in the terminal, the script already adds `sys.stdout.reconfigure`
> at the top to handle this. See [Troubleshooting](#10-troubleshooting).



## 3. How to Use the Application (GUI Walkthrough)

### 3.1 Launching the GUI

```bash
python main.py
```

The main window opens with an empty state. You will see:
The left dock has three outer tabs:

| Tab | Purpose |
|-----|---------|
| **Settings** | Objectives selector, parameter cards, sampler, batch settings, Ask / Pause |
| **Analysis** | Dataset Statistics, Trials table, Best / Pareto table, Power Analysis |
| **DoE** | Design of Experiments: strategy selection, generation, readiness bar |

The Analysis tab has four inner sub-tabs: **Dataset Health** | **Trials** | **Best / Pareto** | **Power Analysis**

- **Left dock — Settings tab** — Objectives selector, sampler, batch settings, warnings, Ask / Pause buttons
- **Left dock — Analysis tab** — Dataset Statistics panel, Trials table, Best/Pareto table, Power Analysis inputs
- **Centre panel** — switches automatically based on the active tab; shows parameter cards (Settings), dataset statistics or design space (Analysis), or DoE coverage plots (DoE)
- **Toolbar** — Load CSV, Reload CSV, 📋 Enter Pending Results…
- **Status bar** — trial count, best value, current status

---

### 3.2 Loading Your CSV File

Go to **File → Load CSV** (or click the toolbar icon).

LabOpt accepts both **CSV** (`.csv`) and **Excel** (`.xlsx`, `.xls`) files —
the same dialog accepts both formats. Excel files are read from the first
sheet using `openpyxl`; the column layout requirements are identical to CSV.

Your data file must have:
- **One column per experiment parameter** (inputs).
- **One or more result columns** (outputs / objectives).
- Optionally: rows where result columns are blank — those are treated as
  pending experiments and can be used to warm-start the model.

**Example format:**

```csv
spin_speed,concentration,hotplate_temp,thickness_nm
2000,0.05,80,125.3
3000,0.08,100,89.7
1500,0.03,60,210.5
```

After loading, the app:
1. Infers the type of each column (`INT`, `FLOAT`, `CATEGORICAL`, `BOOL`).
2. Creates a **parameter card** in the left dock for each non-result column.
3. Displays the result columns in the **Objectives** selector at the top.

> **Type inference rules** (from `csv_loader.infer_column_type`):
> - Bool if only {0, 1} or {True, False} values.
> - Categorical if object/string dtype or ≤ 8 unique numeric values.
> - INT if all values equal their integer cast.
> - FLOAT otherwise.

---

### 3.3 Configuring Parameters

Each parameter column gets a **parameter card** in the left dock. You can:

| Control | What it does |
|---|---|
| **Enable toggle** | Uncheck to hold this parameter fixed (excluded from optimisation) |
| **Type selector** | Override the auto-detected type if needed |
| **Min / Max fields** | The full range Optuna is allowed to suggest within |
| **Dead Regions button** | Open a dialog to mark forbidden sub-ranges |
| **Categorical choices** | Tick/untick which categories are allowed |
| **Bool toggle** | Set True, False, or "Optimize" (let the model choose) |

#### Dead Regions

Click **Dead Regions** on any numeric parameter to open the Dead Region
Dialog. Here you can define intervals (e.g. `[2800, 3200]` for a spin coater
speed that is mechanically unsafe). The sampler will **never** suggest values
inside a dead region.

Internally, dead regions are stored as the *complement* — a list of
`AllowedSubRange` objects that cover everything *outside* the dead zones.

---

### 3.4 Setting Objectives

At the top of the window, use the **Objectives** selector to choose:
- **Which column** is the result you want to optimise.
- **Direction**: `minimize` (e.g. defect density) or `maximize`
  (e.g. device efficiency).

For **multi-objective** optimisation, select more than one result column.
The sampler switches automatically to NSGA-II and a Pareto-front table
replaces the single-best display.

#### Replicate Aggregation (optional)

Before clicking **Apply Objectives →** you can tick **Aggregate replicates**
and set a ±tolerance. Any rows in the CSV whose numeric parameter values agree
within that tolerance are merged: objective values are averaged, and an
`n_replicates` column is added to the All Trials table so you can see how
many raw measurements were combined.

- `tolerance = 1e-6` (default) → exact-match only.
- `tolerance = 0.5` → merge rows within ±0.5 of every numeric parameter.
- Categorical parameters always require an exact match regardless of tolerance.

#### Analysis tab — live feedback after each batch

After each submitted batch the app automatically switches to the **Analysis**
tab so you can see the new data immediately.

The Analysis tab has four inner sub-tabs in the left dock:

| Inner sub-tab | What it shows |
|---|---|
| **Dataset Health** | Descriptive statistics for the loaded dataset (auto-populated on Apply Objectives) |
| **Trials** | Full table of all completed trials, colour-coded with an `n_replicates` column |
| **Best / Pareto** | Best trial (single-obj) or the full Pareto front (multi-obj) |
| **Power Analysis** | Sample-size calculator (see §3.14) |

When either **Trials** or **Best / Pareto** is active, the right-hand panel
shows the embedded **Design Space** view (see §3.9).

A **Surrogate quality badge** below the export buttons shows the
cross-validated R² of a Random Forest trained on all completed trials.
Hover the badge for the methodology and tier definitions.

---

### 3.5 Choosing Batch Size, n-Batches and Sampler

| Setting | Description |
|---|---|
| **Batch size** | How many experiments to suggest per round |
| **Number of batches** | Total rounds of ask → experiment → tell. Set large (e.g. 50) and enable Auto-stop to let the model decide when to halt. |
| **Sampler** | `TPE` (recommended), `NSGAII` (multi-obj), `Random` (baseline), `GP` (Gaussian Process) |

#### Sampler details

| Sampler | Best for | Notes |
|---|---|---|
| `TPE` | Single-objective, ≤ 20 parameters | Default. Multivariate Parzen estimator; good balance of exploration and exploitation. |
| `NSGAII` | Multi-objective | Genetic algorithm. Batch size should ideally be a multiple of the population size. |
| `Random` | Baselines / debugging | No model — uniform random sampling. Useful to confirm BO adds value. |
| `GP` | Smooth continuous spaces with < 200 trials | Gaussian Process surrogate. Provides calibrated uncertainty estimates. Scales as O(n³) — switch to TPE above ~200 completed trials. |

#### Auto-stop criterion

Tick **Auto-stop when converged** in the Batch Settings group to let LabOpt
halt automatically when the best objective value has not improved:

- **Min improvement** — minimum relative change required per batch (default 1%).
- **over N batches** — the window of consecutive batches to check (default 3).

**Example**: with threshold 1% and window 3, LabOpt stops when the last 3 batches
each produced less than 1% relative improvement over the previous best.

**Recommended workflow**: set *Total batches* to a generous upper bound (e.g. 50)
and rely on auto-stop to halt the study when it plateaus — you can always click
"Ask Next Batch" again if you want to continue.

> **Note**: `GP` sampler does not support inequality constraints via
> `constraints_func`. Constraints are still enforced post-hoc by projection,
> but the surrogate does not learn to avoid infeasible regions automatically.

---

### 3.6 Running the Optimisation Loop

Click **Ask Next Batch** in the toolbar (or press the shortcut).

The app:
1. Starts the `OptimizationWorker` thread.
2. The worker calls `ask_batch()` — Optuna suggests `batch_size` parameter
   sets based on all previous results.
3. A **Batch Results Dialog** opens, showing the suggested parameter values.
4. The suggested parameters are also written to `pending_batch.csv` in the
   session folder — you can hand this to the lab as a work order.

---

### 3.7 Entering Batch Results

After running your experiments, come back to the dialog and:

#### Correcting actual compositions (important for real experiments)

The parameter columns in the dialog show the **suggested target values** with an
amber background. In practice, lab equipment cannot always hit a target with
100 % accuracy. **You can double-click any parameter cell to edit it** and enter
the composition you actually achieved. This ensures Optuna learns from what
was *really* measured, not the idealized target.

> **Rule of thumb:** if your composition error is < ~5 % relative (e.g. you
> targeted 0.15 and achieved 0.14–0.16), it is fine to leave the values
> unchanged. Larger errors (> 5–10 %) should be corrected before submitting
> so the surrogate model trains on accurate data.

#### Entering measurement results

- **Type the measured values** directly into the objective (white) cells, or
- Click **⬇ Import Results from CSV** to load a CSV that already has the
  results filled in. The app matches rows by parameter values and auto-fills
  the cells.

Click **Submit All** to tell Optuna the results. The app then:
1. Appends the actual compositions + results to your experiment CSV (so the
   CSV always reflects the full history, including any composition corrections).
2. Calls `tell_batch()` to store the results in the Optuna SQLite DB.
3. Moves to the next batch (ask → experiment → tell).
4. Updates the trials table in the centre panel.

#### Outlier detection (automatic)

While you type a result value, the dialog compares it against the surrogate
model's prediction for that composition (using Out-of-Bag Random Forest
predictions). If the entered value is more than 90% away from the prediction
**or** more than 2.5 standard deviations away, the spinbox turns **orange**
as a caution indicator.

This is **advisory only** — the orange highlight does not prevent submission.
It catches typos (e.g. typing `1200` instead of `120`) and instrument failures
before they corrupt the surrogate.

The highlight is disabled when fewer than 5 completed trials exist (not enough
data to calibrate the model).

#### Pre-submit validation gate

When you click **Submit All**, LabOpt runs three automated checks before saving:

1. **Constraint violations** — are the actual parameter values you entered
   consistent with the algebraic constraints? (e.g. fractions summing to 1)
2. **Large parameter deviations** — did you change any suggested parameter by
   more than 20% of its full range? (flags accidental edits)
3. **Outlier result** — is the entered measurement more than 90% away from the
   model's prediction for that composition?

If any check fails a single confirmation dialog appears listing all issues,
with two buttons:
- **Submit Anyway** — proceeds with the current values.
- **Back / Re-enter** *(default)* — returns to the form so you can correct values.

Click **Cancel** to close the dialog without submitting. The pending batch is
still saved — see §3.8 for how to come back to it later.

---

### 3.8 Saving and Resuming Sessions

LabOpt **automatically saves** the session after every ask and every tell.
The session is stored as two files in the same folder as your CSV (or a chosen
directory):

```
labopt_study_20260822_232040.db           ← Optuna SQLite database
labopt_study_20260822_232040_session.json ← Session metadata + pending batch
```

To **resume**:
- Go to **File → Load Session** and pick the `_session.json` file, or
- Use **File → Recent Sessions** to open a previously used session.

The app reloads the config, reconnects to the SQLite DB, and if there was a
pending batch it shows a banner at the top of the screen.

#### Entering results for a pending batch after coming back from the lab

**Option 1 — Toolbar button (recommended):** Click **📋 Enter Pending Results…**
in the toolbar (it is enabled whenever a pending batch exists). The batch
results dialog opens directly. The parameter cells show the original suggested
target values in amber — **double-click any cell to edit it** if the lab
achieved a different composition. Fill in your measurements and click Submit.

**Option 2 — CSV auto-fill:** Click **Load Updated CSV…** in the resume banner.
Select a CSV file that already has the measured results in the objective column(s).
The app matches rows by parameter values and auto-fills the dialog.

> **Important:** Always keep the `.db` and `_session.json` files together in
> the same folder. Moving one without the other will cause a
> `FileNotFoundError` on load.

> **Never start a new session** to submit results for a pending batch. Always
> reload the original session — this preserves the full Optuna learning history.

---

### 3.9 Design Space Visualisation

The **Design Space** panel lets you inspect where the historical data
lives in parameter space and — as soon as a batch is suggested — see
whether the suggested experiments sit sensibly within that space or are
dangerously far from any observed data.

#### Accessing the Design Space

The Design Space is permanently embedded in the **right-hand panel** of the
main window. It becomes visible automatically whenever you switch to the
**Analysis** tab → **Trials** or **Best / Pareto** inner sub-tab. No button
click is needed.

Switching the Analysis tab to **Dataset Health** or **Power Analysis** replaces
the right-hand panel with those views instead, and switching back to Trials or
Best/Pareto brings the Design Space back.

#### Four tabs inside the Design Space panel

The Design Space panel has four tabs:

| Tab | Contents |
|---|---|
| **📊 Design Space** | Pairplot / parallel coordinates / marginals — where the data lives in parameter space |
| **🔗 Correlation Matrix** | Annotated heatmap showing Pearson or Spearman correlations between all numeric parameters and all objectives |
| **📈 Importance** | Horizontal bar chart of permutation importances from a Random Forest; shows which parameters drive each objective. Requires ≥ 15 completed rows. |
| **🔮 Profiler** | What-if / prediction profiler — adjust sliders for each numeric parameter and dropdowns for categoricals to see the surrogate's predicted objective value update in real-time. Requires ≥ 10 completed rows. |

Switch between them freely.

#### Correlation Matrix tab

The correlation matrix shows **which input parameters drive each objective**
and how parameters correlate with each other:

- Colour scale: `RdBu_r` — blue = strong negative (–1), white = none (0), red = strong positive (+1)
- Each cell is annotated with the numeric correlation value.
- A dashed line separates the **parameter block** (rows/columns) from the
  **objective block**, making it easy to focus on the input → output relationships.
- Use the **Pearson / Spearman** dropdown to switch methods:
  - **Pearson** — linear correlation (fast, standard, sensitive to outliers).
  - **Spearman** — rank-based (robust to outliers, catches monotonic non-linear trends).

**What to look for:**
- A cell near **±1** between a parameter and the objective → that parameter has a strong effect.
- A cell near **0** → that parameter is relatively unimportant for the objective.
- High correlations *between parameters* can indicate redundant inputs or constraint boundaries.

#### What is plotted (Design Space tab)

The plot type is chosen automatically based on the number of enabled
numeric (`INT` or `FLOAT`) parameters in your study:

| # enabled numeric params | Plot type |
|---|---|
| ≤ 5 | **Pairwise scatter grid** — every pair of parameters as a lower-triangle scatter. Diagonal cells show histograms. |
| 6–12 | **Parallel coordinates** — one vertical axis per parameter; historical trials as translucent coloured lines. |
| > 12 | **1-D marginal strip** — one histogram per parameter stacked vertically. |

All historical data points are **coloured by objective value** on a
`RdYlGn` colourmap:
- **Minimize** direction → green = low (good), red = high (bad).
- **Maximize** direction → reversed (green = high = good).

#### Suggested batch overlay

When you click "Ask Next Batch" and the batch is ready, the design space
is automatically updated to overlay the suggestions **before** the results
dialog opens. Suggested points appear as:

- **Pairplot** — pink ★ stars with a white outline at each pair-coordinate.
- **Parallel coords** — thick bright lines (one colour per suggestion).
- **Marginals** — dashed vertical lines at the suggested value.

This lets you immediately judge:
- **Are the suggestions inside the data cloud?** — If stars/lines sit far
  outside the historical data cloud, the model is extrapolating. Be cautious.
- **Are they heading towards good (green) regions?** — If suggestions cluster
  near green points, the optimizer is exploiting known good areas.
- **Are they spread out?** — Spread-out suggestions indicate the optimizer is
  exploring; clustered suggestions indicate convergence/exploitation.

#### Toolbar controls

| Control | Effect |
|---|---|
| **Colour by objective** dropdown | Switch which objective drives the colour scale (relevant when multiple objectives are defined). |
| **⟳ Refresh** button | Manually force a redraw (e.g. after changing a parameter's enabled/disabled state). |

#### When does it auto-refresh?

| Event | Design Space behaviour |
|---|---|
| CSV loaded + objectives applied | Redraws with historical data, no suggestions |
| "Ask Next Batch" completes | Suggestions overlaid in pink |
| Switching to Trials or Best/Pareto inner sub-tab | Shows the latest data immediately |

The panel always shows the current state of the data. No manual refresh is
needed after submitting new results — the next time you view it the plots
will reflect the latest completed trials.

---

### 3.10 Defining Parameter Constraints

Parameter constraints let you express **algebraic rules** that the suggested
experiments must satisfy. The most common use case is a **compositional
constraint** — when your parameters are fractions that must sum to 1.

#### Opening the dialog

After loading a CSV, click **📐 Constraints…** in the Objectives panel (just
below "Apply Objectives →"). The Constraint Editor dialog opens.

#### Adding a constraint

1. Click **+ Add** to create a new row.
2. Type the **expression** (using Python arithmetic notation):
   ```
   CsPbI + FAPbI + MAPbI
   ```
3. Choose the **operator**: `=`, `<=`, or `>=`.
4. Enter the **target value** (e.g. `1.0` for a unit-sum constraint).
5. *(Equality only)* Optionally type a **residual parameter** name — the
   parameter that will be computed automatically to satisfy the constraint
   (so it is removed from the Optuna search space):
   ```
   Residual param: MAPbI
   ```
   This means LabOpt will suggest CsPbI and FAPbI freely, then set
   `MAPbI = 1 − CsPbI − FAPbI` automatically.
6. Click **Validate** to check that the expression is well-formed and the
   residual parameter exists in your CSV.
7. Click **OK** to accept.

> **Tip:** You only need a residual parameter for **equality** constraints.
> For inequality constraints (`<=`, `>=`), leave the residual blank — LabOpt
> will project violated suggestions back onto the constraint boundary.

#### Applying constraints to the study

After defining constraints, click **Apply Objectives →** in the usual way.
This rebuilds the Optuna study with the constraints active. Constraints are
stored in the session JSON and restored automatically on reload.

#### How equality constraints work (N−1 strategy, surrogate-correct)

For an equality constraint `A + B + C = 1` with residual `C`:
- Optuna's **search space is reduced**: only `A` and `B` are free variables.
  `C` has no distribution and is never suggested by Optuna directly.
- After `study.ask()`, `C` is computed as `1 − A − B`.  
  If `A + B > 1` (residual would be negative), `A` and `B` are scaled
  down proportionally so the sum stays at exactly 1 and `C ≥ 0`.
- The **session JSON and BatchResultsDialog always show the fully
  constrained values** — including the computed `C` — so the user sees
  exactly what to prepare in the lab.
- When results are submitted, the **raw Optuna trial is marked FAILED**
  (removing its unconstrained internal params from the surrogate), and a
  new COMPLETE trial is added using the constraint-satisfying values.
  This means the surrogate always trains on feasible data and its
  coordinate system matches the actual experiments — providing correct
  Bayesian learning regardless of how far the raw suggestion was from the
  feasible space.

#### How inequality constraints work

For an inequality `A * B <= 50000` (a budget constraint):
- Optuna suggests `A` and `B` freely.
- After suggestion, the constraint is evaluated. If violated, both `A` and `B`
  are scaled uniformly to the boundary (`A * B = 50000`).
- The TPE / NSGA-II sampler also receives a `constraints_func` so that
  over time it learns to avoid infeasible regions.

#### Expression syntax

Expressions use standard Python arithmetic. Available operators:
`+`, `-`, `*`, `/`, `**`, `(`, `)`.

Parameter names must **exactly match** your CSV column names (case-sensitive).

**Examples:**

| Expression | Op | Target | Meaning |
|---|---|---|---|
| `CsPbI + FAPbI + MAPbI` | `=` | `1.0` | Fractions sum to 1 |
| `temperature * time` | `<=` | `50000` | Processing budget cap |
| `concentration` | `>=` | `0.05` | Minimum concentration |
| `x1 + x2 + x3 + x4` | `=` | `1.0` | 4-component mixture |

---

### 3.11 Objective Boundaries (Feasibility Filters on Measured Results)

Objective boundaries let you declare a **hard physical limit on any measured
output** — a threshold that, if exceeded, makes an experiment unacceptable
regardless of how well the primary objective performed.

#### The difference between an objective and a boundary

| | Primary objective | Objective boundary |
|---|---|---|
| Purpose | Maximise or minimise a measured quantity | Declare a hard pass/fail limit |
| Effect on study | Drives the surrogate's search direction | Steers the surrogate away from infeasible regions |
| How it is set | Minimize / Maximize in the Objectives panel | Expression + operator + threshold in the Boundaries dialog |
| Number needed | Usually 1 (single-objective studies converge fastest) | As many as needed — each adds one feasibility signal |

**Example situation:** You are optimising reaction `yield` (%) in a chemical
synthesis. You also measure `purity` (%) for every batch. Any batch with
`purity < 95 %` fails the product specification and cannot be used — even if
its `yield` is excellent.

With objective boundaries you keep **one primary objective** (`yield`) and add
one boundary (`purity >= 95.0`). The optimiser converges as fast as a
single-objective study, but it automatically learns to avoid parameter
combinations that historically produced low-purity batches.

> **Why not add purity as a second objective?**
> Adding a second objective switches the study into multi-objective mode
> (Pareto optimisation), which typically needs 5–10× more experiments to trace
> the trade-off front. Objective boundaries are the correct tool when you know
> the limit in advance and just want to exclude everything below it — not trade
> off against it.

#### Opening the dialog

After loading a CSV and applying objectives, click **🚧 Objective Boundaries…**
in the Objectives panel (next to the **📐 Constraints…** button).

The dialog lists all currently defined boundaries and provides **Add**, **Edit**,
and **Remove** buttons.

#### Adding a boundary

1. Click **＋ Add Boundary**.
2. Enter a **Name** (e.g. `"Purity specification"`).
3. Enter the **Expression** — a formula using the names of your measured output
   columns:
   ```
   purity
   ```
   or a combination of measured columns:
   ```
   impurity_A + impurity_B
   ```
4. Choose the **Operator**: `<=` (must stay below) or `>=` (must stay above).
5. Enter the **Target value** — the numeric threshold (e.g. `95.0`).
6. Click **OK**. The dialog shows which columns will be required as measurements.
7. Click **OK** on the main dialog to save.

> **Tip:** Scientific notation is accepted in the target field — for example
> `9.5e1` is identical to `95.0`. The expression field on the left only
> accepts column names and arithmetic operators, not mathematical functions.

#### Expression syntax

Objective boundary expressions follow the same rules as parameter constraint
expressions. Allowed operators: `+`, `-`, `*`, `/`, `**`, `(`, `)`.

Column names must **exactly match** your CSV headers (case-sensitive). Any
column in your CSV that is not a controlled parameter can be referenced.

**Examples:**

| Expression | Op | Target | Meaning |
|---|---|---|---|
| `purity` | `>=` | `95.0` | Purity must stay above 95% |
| `impurity_A + impurity_B` | `<=` | `2.0` | Total impurities must stay below 2% |
| `roughness` | `<=` | `5.0` | Surface roughness below 5 nm |
| `crystallinity` | `>=` | `0.85` | Crystallinity must exceed 85% |
| `defect_density * thickness` | `<=` | `1e-4` | Combined defect metric |

#### How LabOpt enforces objective boundaries

Objective boundaries work through **feasibility-aware surrogate training**:

1. **You measure** the boundary variable (e.g. `purity`) after each experiment
   and enter its value in the Batch Results Dialog alongside your primary
   objective value.

2. **LabOpt stores** the measured purity as hidden metadata on each experiment
   record (a `user_attr` with the prefix `bnd_`). It is **not** stored as an
   additional Optuna objective — the study remains single-objective.

3. **The sampler reads** this metadata when planning the next batch. Each past
   experiment is labelled either *feasible* (boundary satisfied) or *infeasible*
   (boundary violated). The Bayesian optimisation surrogate (TPE or NSGAII)
   treats infeasible trials differently — it learns which regions of the
   parameter space historically produced infeasible outcomes and actively steers
   future suggestions away from those regions.

4. **Violated experiments are kept** in the database. Their data is never
   discarded. The boundary violation is a signal to the sampler, not a reason
   to hide the measurement.

5. **The violation amount is quantitative.** A batch with `purity = 91 %`
   (4 points below the limit of 95 %) generates a larger infeasibility signal
   than one with `purity = 94 %` (only 1 point below). This allows the sampler
   to learn a graded sense of how far a region is from feasibility.

6. **The effect grows with data.** In the first few batches the surrogate has no
   boundary data and makes no feasibility assumptions. After 10–20 experiments
   with some violations, the sampler will clearly favour feasible regions.

#### What you see in the Batch Results Dialog

After defining an objective boundary, the **Batch Results Dialog** gains
additional measurement rows, one per boundary variable:

```
──── Objectives ────────────────────
  yield:    [ 87.3 ]                ← primary objective (white background)

──── Boundary Measurements ─────────
  purity:   [ 92.1 ] ← VIOLATION    (red background — below 95.0)
```

The row turns **red** in real time as you type if the entered value violates
the boundary. Violations are noted in the pre-submit confirmation and recorded
so the surrogate can learn from them.

#### How boundaries interact with the sampler

| Sampler | Boundary enforcement |
|---|---|
| **TPE** (recommended) | Full constraint-aware training. ✅ |
| **NSGAII** | Full constraint-aware training. ✅ |
| **Random** | Boundaries are checked and flagged but do not steer suggestions. ⚠ |
| **GP** | Boundaries are checked and flagged, but the GP surrogate does not support constraint-aware training. Switch to TPE for boundary-aware optimisation. ⚠ |

#### Boundaries vs. parameter constraints — which to use?

| Situation | Use |
|---|---|
| Fractions of components must sum to 1 | Parameter constraint (equality) |
| Total processing time × temperature must not exceed a budget | Parameter constraint (inequality) |
| Measured product purity must stay above a specification threshold | **Objective boundary** |
| Measured crystallinity must exceed a threshold | **Objective boundary** |
| Humidity (uncontrollable) should be recorded for model training | Context variable |

---

### 3.12 Context Variables (Uncontrollable Environmental Conditions)

Context variables allow the surrogate model to account for **environmental
conditions that affect your experiment but cannot be controlled** — ambient
humidity, atmospheric pressure, batch-to-batch reagent purity, and similar
factors.

#### The problem context variables solve

Without context variables, LabOpt treats every non-objective column as a
**controllable input** — something it can suggest values for. But some
measured quantities are outputs of the environment, not inputs you set:

- Humidity fluctuates and cannot be dialled in.
- Atmospheric pressure at your lab location is fixed.
- Reagent purity varies between supplier batches.

If these are ignored, the surrogate cannot distinguish "this experiment had a
poor yield because the composition was wrong" from "this experiment had a poor
yield because the humidity spiked." Over time, this confuses the model and
makes it penalise good parameter combinations that happened to run under
unfavourable conditions.

**Example:** If you are optimising synthesis temperature to maximise yield,
and humidity affects yield strongly, the model might wrongly conclude that
high temperature is bad — when in fact it was high humidity that caused the
failures.

#### What context variables do

| Role | Controllable parameter | Context variable |
|---|---|---|
| You set it? | ✅ Yes | ❌ No (measured) |
| Optuna suggests values? | ✅ Yes | ❌ No |
| Surrogate learns from it? | ✅ Yes | ✅ Yes |
| Appears in batch suggestions? | ✅ Yes | ❌ No |
| Correctable after experiment? | Via param editing | ✅ Yes (dedicated cells) |

#### Marking a column as a context variable (GUI)

1. Load your CSV.
2. In the **Objectives** panel, find the **Context Variables** section
   (below the objective checkboxes).
3. **Check** the columns that represent uncontrollable conditions.
4. Click **Apply Objectives →** as usual.

The context columns will no longer appear as parameter cards. Instead, a
**🌡 Current Conditions** panel appears in the Settings tab.

#### Entering current conditions before asking

Before clicking **Ask Next Batch**, fill in the **🌡 Current Conditions**
panel with today's estimated values:

```
Humidity (%):          [65.0]
Atmospheric Pressure:  [1013.2]
```

These **planned context values** tell the contextual sampler what conditions
the next experiments will run under, so it can pick the controllable
parameters best suited to *those specific* conditions.

> If you leave the panel blank, LabOpt falls back to standard Optuna
> suggestions (no context conditioning). This is safe — context is optional.

#### Correcting context values when entering results

After running the experiments, the **Batch Results Dialog** shows editable
context cells pre-filled with the planned values (light purple background).

If actual conditions differed — for example, a humidity sensor showed 35%
instead of the planned 10% — **edit the cell before clicking Submit**.

```
Humidity (%) — Planned: 10.0  →  Actual: [35.0]
```

Only the **actual** (possibly corrected) context values are stored in the
Optuna trial. The planned value is discarded. This ensures the surrogate
always trains on what truly happened during the experiment.

#### What the model learns

Context values are stored per trial and used as additional features in the
RF surrogate. The model learns:

```
f(Temperature, Humidity) → Yield
```

The **Design Space Profiler** gains sliders for context variables, so you
can ask: *"What yield would I expect at Temperature=150°C if humidity is 35%
vs. 65%?"*

The **Feature Importance** chart shows the relative contribution of context
variables vs. controllable parameters.

#### CSV format with context variables

Your CSV can include context columns alongside your normal columns:

```csv
temperature,humidity_pct,atm_pressure_hpa,yield_pct
150,62.3,1013.1,0.82
180,71.5,1012.8,0.74
160,58.1,1013.4,0.91
```

When loading this CSV and marking `humidity_pct` and `atm_pressure_hpa` as
context variables, their historical values are automatically loaded into each
trial's metadata for surrogate training.

#### Caveats

- Context variables must currently be **numeric** (FLOAT). Categorical context
  support (e.g. `lab_technician`, `equipment_ID`) is planned for a future release.
- A column cannot be both an **objective** and a **context variable**.
  LabOpt validates this when you click **Apply Objectives →**.
- The contextual RF sampler requires **≥ 15 completed trials** before it
  activates. Below that threshold, standard Optuna TPE/GP is used.
- Context conditioning improves suggestions but does not guarantee they are
  optimal for the specified conditions — it is only as good as the surrogate's
  fit to the historical data.

---

### 3.13 Dataset Statistics (Analysis tab — Dataset Health sub-tab)

The **Dataset Health** inner sub-tab of the Analysis tab opens automatically
when you click **Apply Objectives →**.  It shows descriptive statistics for
the loaded dataset so you can inspect the data before or during optimisation.

LabOpt presents numbers only.  It does not interpret whether a dataset is
suitable for Bayesian optimisation — that judgement belongs to the domain
expert.  Hover any metric label to see its definition and formula.

#### Metrics shown

**Dataset Overview**

| Metric | Definition |
|--------|-----------|
| Rows | Total row count after cleaning (empty rows removed) |
| Complete rows | Rows with no missing values in parameter or objective columns |
| Missing (%) | (n_missing_cells / (n_rows × n_columns)) × 100 % |
| Parameters | Number of enabled parameter columns |
| Objectives | Number of objective columns |
| Rows per parameter | complete_rows / n_parameters |

**Per-objective statistics** (one block per objective column)

| Metric | Definition |
|--------|-----------|
| Mean | Arithmetic mean of all non-missing values |
| Std | Sample standard deviation: sqrt(sum((x − mean)²) / (n − 1)) |
| Min / Max | Minimum and maximum observed values |
| Median | 50th percentile |
| IQR | Interquartile range: Q3 − Q1 |
| CV (%) | Coefficient of Variation: (std / \|mean\|) × 100 %. Blank when mean ≈ 0 |
| Outliers (IQR) | Rows outside [Q1 − 1.5 × IQR, Q3 + 1.5 × IQR] (Tukey, 1977) |
| Replicate groups | Distinct parameter combos with ≥ 2 runs — enables noise estimation |
| Noise std (replicates) | sqrt(mean of within-group sample variances). Blank if < 2 replicate groups |
| SNR | Signal-to-Noise Ratio: (max − min) / noise_std. Blank if no noise estimate |

**Noise std** and **SNR** are blank (not zero) when no replicates are present.
They become available once at least two distinct parameter combinations each
have two or more experimental runs.  Consider including deliberate replicates
in your design to obtain a direct noise estimate.

Click **Refresh** to re-compute the statistics after reloading the CSV.


### 3.14 Power Analysis — Sample Size Calculator

The **Power Analysis** inner sub-tab (inside the Analysis tab) is a standalone
statistical sample-size calculator. It answers the question:

> *"Given that my measurements have a typical spread of σ and I need to detect
> an improvement of at least Δ, how many experiments N do I need to be
> confident the result is real?"*

This is independent of the Bayesian optimisation — you can use it at any time,
before or during an optimisation campaign, to assess whether your experiment
budget is sufficient.

#### Accessing Power Analysis

Click the **Analysis** tab in the left dock, then select the **Power Analysis**
inner sub-tab. The input form appears on the left; the result panel and plots
appear in the right-hand panel. Switching to any other inner sub-tab (Dataset
Health, Trials, Best/Pareto) or to a different outer tab (Settings, DoE)
updates the right panel accordingly.

#### Input parameters

| Field | What to enter |
|---|---|
| **Min. effect (Δ)** | The smallest improvement you *need* to reliably detect, in the same units as your objective column. E.g. if your yield is in %, enter `5` to detect a 5 percentage-point improvement. |
| **Spread (σ)** | The expected measurement standard deviation (noise). Click **📊 From data** to auto-fill this from your loaded objective column. |
| **Significance (α)** | Type I error rate — the probability of a false positive. Standard choices: 0.01, 0.05, 0.10. Default 0.05 means a 5% chance of concluding an improvement exists when it does not. |
| **Desired power (1−β)** | The probability of detecting the effect if it truly exists. Standard choices: 0.70, 0.80, 0.90, 0.95. Default 0.80 means an 80% chance of detecting a true Δ. |
| **Test type** | One-sample / paired: compare one group to a reference value, or before/after on the same samples. Two-sample (independent): compare two separate groups — the reported N is *per group*. |

#### The "📊 From data" button

If a CSV is loaded and objectives are configured, the **📊 From data** button
is enabled. Clicking it sets σ to the standard deviation of the loaded
objective column, giving you a data-driven noise estimate rather than a guess.

The tooltip shows the estimated value and the number of data points used:
`Set σ = 12.4 (std of 47 values) — Click to apply.`

#### Outputs

| Output | Meaning |
|---|---|
| **N = [number]** | The minimum number of experiments required to achieve the chosen power at the given α. For two-sample tests this is the required sample size *per group*. |
| **Cohen's d** | The standardised effect size: `d = Δ / σ`. Interpretations: Small < 0.2, Medium 0.2–0.5, Large 0.5–0.8, Very large > 0.8. |
| **Adequacy badge** | Traffic-light comparing your current trial count to the required N: ✅ adequate (n ≥ N), ⚠ borderline (50–99% of N), 🔴 underpowered (< 50% of N). |

#### The two plots

**Power Curve (left plot):** Shows achieved statistical power (%) vs. number
of experiments N. A horizontal dashed line marks your chosen target power;
a vertical dashed line marks the required N. If you have loaded an active
study, a dotted green line shows the achieved power at your current trial
count.

**N vs. Effect Size (right plot):** Shows how the required N changes as a
function of Δ (the minimum detectable effect), holding σ, α, and power
constant. The vertical red dashed line marks your current Δ setting. This
plot helps you understand how sensitive the required N is to your choice of
minimum detectable effect.

#### Mathematical background

The required N is computed from the two-sided t-test formula:

```
Cohen's d  =  Δ / σ
z_α        =  scipy.stats.norm.ppf(1 − α/2)     e.g. 1.96 for α = 0.05
z_β        =  scipy.stats.norm.ppf(power)         e.g. 0.84 for power = 0.80

N_one_sample   =  ceil( ((z_α + z_β) / d)² )
N_two_sample   =  2 × N_one_sample               (N per group)
```

For typical settings (α = 0.05, power = 0.80) this simplifies to:
`N ≈ 7.85 × (σ / Δ)²`

#### Interpreting the results with a high-spread dataset

If your objective has a large standard deviation (e.g. σ = 364,517) and you
want to detect a change of Δ = 9,999, Cohen's d = 9,999 / 364,517 ≈ 0.027
(a very small effect, much less than 0.2). This requires approximately
**10,432 experiments** — because you are trying to find a signal that is
only 2.7% of the typical noise level.

Conversely, if Δ = 99,999 (about 27% of σ), d ≈ 0.274 (a medium effect),
and the required N drops to roughly **104 experiments**. It is not the
absolute size of σ that matters, but *how large the effect you care about is
relative to the noise*.

> **Practical guidance:** if the required N is far larger than your experiment
> budget, you have three options: (1) increase Δ — only care about larger
> improvements; (2) reduce σ — improve measurement precision or add more
> replicates per condition; (3) accept a lower power (say 0.70) and acknowledge
> that the study is exploratory.

#### Caveats

- The calculation assumes normally distributed measurement noise and a
  two-sided test. For non-normal distributions (e.g. heavily skewed yield
  data) the true required N may differ.
- Power analysis describes the minimum sample size needed for a frequentist
  hypothesis test. In the Bayesian optimisation workflow you are not running
  a traditional hypothesis test — the power calculation helps you assess
  whether you have *enough data for the surrogate to learn reliably*, but
  there is no exact correspondence between the two frameworks.
- The "adequate power" badge compares your **total trial count** to the
  required N. If experiments are spread unevenly across parameter space, the
  effective data for any one region may be much lower.

---

### 3.15 Exporting Reports

Click **Export Report…** in the Analysis tab to open the **Export Report** dialog.

The dialog shows a checklist of available sections.  Sections are pre-ticked where
data is available; unavailable sections are greyed out with a tooltip explaining
the prerequisite.

| Section | Prerequisite |
|---------|-------------|
| Dataset Statistics | CSV loaded with objectives configured |
| All Trials Table | ≥ 1 completed trial |
| Best / Pareto Table | ≥ 1 completed trial |
| Convergence Plot | ≥ 2 completed trials |
| Pareto Front Plot | Multi-objective study + ≥ 2 trials |
| Design Space Pairplot | ≥ 2 completed trials |
| Surrogate Validation | ≥ 30 unique rows |
| DoE Design | DoE generated in the DoE tab |

If **Surrogate Validation** is selected and validation has not been run, it
executes automatically before the report is generated (3–10 min depending on
dataset size).  You do not need to visit the Analysis tab first.

The report is saved as a self-contained HTML file (all images embedded as
base64 PNG) that works offline.  Individual PNG plots (200 dpi) are also
exported to a companion `_plots/` folder for use in presentations.

To export as PDF: open the HTML file in your browser → File → Print →
Save as PDF.


### 3.16 Surrogate Validation

The **Surrogate Validation** checkbox (in the Analysis tab, next to the
Export Report button) runs a rigorous five-section validation of the surrogate
model on the currently loaded dataset — without requiring you to open the
Design Space dialog.

This is a **generalised** validation that works on any dataset, not just
the perovskite example used by `validate_perovskite.py`.

#### When is the checkbox enabled?

The checkbox is enabled automatically once you apply objectives and your CSV
has **≥ 30 unique rows** (fewer than that and the statistics are not
meaningful). The exact count is the number of unique numeric-parameter
combinations after dropping NaNs.

#### Starting a validation run

1. Switch to the **Analysis** tab.
2. Tick **Surrogate Validation** (next to the Export Report button).
3. A progress bar and status label appear above the surrogate quality badge.
4. Wait 3–10 minutes (depending on dataset size — see estimates below).

The checkbox cannot be ticked twice while a run is in progress — it
temporarily disables itself.

#### What the engine checks (§0–§5)

| Section | What it does | Pass condition |
|---|---|---|
| **§0 Data Quality** | Distribution of the objective; within-replicate std; n_unique | n_unique ≥ 30 |
| **§1 Surrogate Accuracy** | RF + GP 70/30 hold-out and repeated 5-fold CV | Pearson r > 0.5; Spearman ρ > 0.5; CV RMSE < 30% of target range |
| **§2 BO Benchmark** | GP+EI / RF+EI / Greedy / Random strategies on a fixed pool — does BO beat random? | GP+EI and RF+EI reach top-20% of pool faster than Random |
| **§3 EI Marginals** | 1-D Expected Improvement sweep per parameter (other features held at median) | Top EI suggestion inside training data bounding box (±20%) |
| **§5 Pass/Fail Summary** | Evaluates all 8 checks and produces a colour-coded table | — |

#### The 8 pass/fail checks

| # | Check | Pass condition |
|---|---|---|
| 1 | Enough unique data | n_unique ≥ 30 |
| 2 | RF Pearson r (hold-out) | r > 0.5 |
| 3 | GP Pearson r (hold-out) | r > 0.5 |
| 4 | RF Spearman ρ (hold-out) | ρ > 0.5 |
| 5 | CV RMSE (both models) | RMSE < 30% of target range |
| 6 | GP+EI beats Random | GP+EI median steps ≤ Random median steps |
| 7 | RF+EI beats Random | RF+EI median steps ≤ Random median steps |
| 8 | EI suggestions in-range | All feature-wise argmax EI values within ±20% of training data range |

The overall rating is:
- 🟢 **GREEN** — all 8 checks passed.
- 🟡 **YELLOW** — 6+ checks passed (≥ 75%).
- 🔴 **RED** — fewer than 6 checks passed.

#### Results after completion

When the run finishes:
- The checkbox shows **✅** and a summary label (e.g. `✅ 6/8 checks passed (YELLOW)`).
- **7 new tabs** appear in the embedded Design Space panel (switch to Analysis → Trials or Best/Pareto to see them):
  - 📊 Data Quality
  - 🎯 Surrogate Accuracy
  - 📉 Residuals
  - 📈 BO Benchmark
  - 📈 BO (Normalised)
  - 🔍 EI Marginals
  - ✅ Validation Summary
- All 7 plots are embedded in the **Export Report** HTML output (see §3.15).

#### Runtime estimates

| n_unique rows | Approx. runtime |
|---|---|
| 30–50 | 1–2 minutes |
| 50–100 | 2–4 minutes |
| 100–200 | 4–8 minutes |

The bottleneck is the §2 BO Benchmark (6 runs × 4 strategies × 25 BO steps
× GP fitting). You can reduce the runtime by using datasets with fewer unique
rows.

#### Relationship with the Design Space dialog validation

The Design Space dialog also has a validation checkbox. Both checkboxes run
the same engine (`validate_generic.py` / `ValidationWorker`) but are
independent triggers — you can use either entry point:

- **Analysis tab** (this section) — no need to open the Design Space dialog.
- **Export Report dialog** — validation can be triggered from the report export dialog without visiting the Analysis tab.
- **Design Space dialog** — useful if you already have the dialog open.

If you run validation from the Analysis tab and then open the Design Space
dialog, the 7 result tabs are automatically injected into the dialog —
you do not need to re-run.

#### Technical implementation

The backend is implemented in:
- **`validate_generic.py`** — `ValidationEngine` (pure Python, no Qt) — returns `ValidationResults` with figure objects and pass/fail metrics.
- **`validation_worker.py`** — `ValidationWorker(QThread)` — runs the engine in a background thread; emits `progress_updated`, `validation_done`, `error_occurred` signals.

Both files can be imported in headless scripts. See the module docstrings for the public API.

---

### 3.17 Data Workshop — Cleaning & Preparing Your Dataset

The **Data** tab (left-hand panel) is a built-in data cleaning and inspection workspace.
It lets you view, filter, and modify your experiment data *before* it is loaded into the
surrogate model — without ever editing the original file on disk.

#### How to open it

Click the **Data** tab in the left-hand panel.  The table is populated automatically
when you switch to this tab after loading a data file.

---

#### Load Options

The top group controls how the file is read from disk.

| Setting | Purpose |
|---------|---------|
| **Format** | Read-only display of the detected file format (CSV, Excel, etc.). |
| **Delimiter** | Column separator for text files. `Auto-detect` works for most cases. |
| **Decimal** | Decimal point character — use `Comma ( , )` for Swedish/EU locale files. |
| **Encoding** | Character encoding — `Auto-detect` tries UTF-8-BOM, UTF-8 then Latin-1. |
| **Sheet / Key** | Worksheet selector (Excel only). Hidden for single-sheet workbooks. |
| **Header row** | 0-based row index of the column headers. |

Click **Reload with these settings** to re-read the file using the options above.

> **Tip:** If your columns appear merged or the data looks garbled, try changing the
> Delimiter or Encoding and clicking Reload.

---

#### Row Filter

Three toggle buttons let you focus the table view:

- **All** — show every row (default)
- **Accepted** — show only rows that will be loaded as training trials
- **Rejected** — show only rows that are excluded, with a reason sub-filter

The **Reason** dropdown narrows rejected rows further (e.g. "Missing objective",
"Duplicate parameters", etc.).  The summary line below the toggles shows the
accepted/rejected counts at a glance.

Rows are classified by running the same logic as **Apply Objectives →** — so what you
see in the Data tab exactly matches what the surrogate will see.

---

#### Column Tools

Select the column to operate on from the **Target column** dropdown (populated from
the currently loaded dataset).  You can also type a column name manually.

| Button | Action |
|--------|--------|
| **Rename Column…** | Rename the selected column. |
| **Drop Column** | Remove the column from the working dataset (recorded in the edit log). |
| **Fill Empty Cells…** | Replace NaN / blank cells with Mean, Median, Zero, Forward-fill, Back-fill, or a Constant value. |
| **Set type → Apply** | Convert the column to Numeric, Integer, Text/categorical, or Boolean. |
| **Find / Highlight Duplicates** | Re-run duplicate detection and refresh the Status column. |

> All column operations are **non-destructive** — they are recorded in the edit log
> and can be undone by clicking **Reset to File**.

---

#### Edit Log & Actions

| Button | What it does |
|--------|-------------|
| **Preview Rejection Status** | Re-evaluate which rows will be accepted without committing to the study. |
| **Apply to Study** | Commit the edited dataset to the surrogate: saves the edit log, rebuilds the study from the cleaned data. |
| **Reset to File** | Discard all pending edits and reload the raw file. The edit log is cleared. |

The edit log label shows the number of pending operations and a brief summary.
Operations are persisted to the session file so they survive app restarts.

---

#### Typical workflow

1. Load your experiment file via **File → Load Data File…** (or during New Session).
2. Switch to the **Data** tab to inspect the data.
3. Use the Row Filter to identify and understand rejected rows.
4. Use Column Tools to rename, drop, fill, or retype columns as needed.
5. Click **Preview Rejection Status** to see the effect of your edits.
6. When satisfied, click **Apply to Study** to rebuild the surrogate with the cleaned data.
7. Use **Reset to File** at any time to start over with the raw file.

> **Note:** Applying edits via the Data tab rebuilds the surrogate from the edited
> dataset only — it does not modify your original file on disk.

---

## 4. Headless / Scripting Mode

`BHOP.py` is a self-contained example showing how to use the backend without
any GUI. This is useful for automated pipelines or running from a script.

```python
# Minimal pattern (see BHOP.py for the full annotated example)
from parameter_config import StudyConfig, ParameterConfig, ParameterType, ObjectiveConfig
from optuna_builder import build_study, ask_batch, tell_batch, load_historical_trials
from session_manager import SessionManager

# 1. Define your search space
config = StudyConfig(
    parameters=[
        ParameterConfig(name="x", ptype=ParameterType.FLOAT, full_min=0.0, full_max=1.0),
    ],
    objectives=[ObjectiveConfig(column_name="y", direction="minimize")],
    batch_size=3,
    n_batches=5,
    sampler_name="TPE",
)

# 2. Create a session
state = SessionManager.create_new_session(config, csv_path="", session_dir="/tmp/my_run")
study = build_study(config, state.storage_path, state.study_name)

# 3. Seed with historical data (optional)
load_historical_trials(study, [{"params": {"x": 0.5}, "values": [1.23]}], config)

# 4. Ask / measure / tell loop
for _ in range(config.n_batches):
    trials = ask_batch(study, config, config.batch_size)
    results = [{"trial_number": t.number, "values": [my_measure(t.params)]}
               for t in trials]
    tell_batch(study, [r["trial_number"] for r in results],
               [r["values"] for r in results])

print("Best:", study.best_trial.params, "→", study.best_trial.value)
```

Replace `my_measure(params)` with your actual experiment or simulation.

---

## 5. Codebase Architecture

### 5.1 File Map

```
PythonProject1/
│
├── main.py                  Entry point (GUI)
├── main_window.py           MainWindow (QMainWindow) — all GUI logic
│
├── parameter_config.py      Data models — shared by every other module
├── csv_loader.py            CSV I/O + type inference
├── sampler_utils.py         Dead-region-aware Optuna suggestion helpers
├── optuna_builder.py        Study creation + ask/tell API
├── session_manager.py       Save/load JSON session + SQLite path tracking
├── worker.py                QThread running the batch loop
│
├── surrogate_quality.py     Surrogate quality computation (cross-validated R², RMSE, Pearson r)
├── report_generator.py      HTML report + PNG plot export
│
├── param_card_widget.py     UI: one card per parameter in the left dock
├── batch_results_dialog.py  UI: dialog for entering batch results
├── dead_region_dialog.py    UI: dialog for defining dead regions
├── constraint_dialog.py     UI: dialog for defining algebraic parameter constraints
├── design_space_widget.py   UI: design space, correlation, importance, profiler tabs
├── power_analysis_widget.py UI: Power Analysis tab — input form + result panel + plots
├── power_analysis_math.py   Pure-math backend for power analysis (no Qt / matplotlib)
│
├── BHOP.py                  Headless scripting example
├── test_backend.py          Pytest test suite
├── validate_perovskite.py   Stand-alone validation suite (perovskite dataset only)
├── validate_generic.py      Generalised surrogate validation engine — works on any CSV
├── validation_worker.py     QThread wrapper running validate_generic in the background
├── requirements.txt         pip dependencies
│
└── test_data/
    ├── Perovskite_dataset.csv     Example perovskite stability dataset
    ├── *.db                       Auto-generated Optuna SQLite databases
    ├── *_session.json             Auto-generated session files
    └── pending_batch.csv          Auto-generated lab work order
```

---

### 5.2 Module Dependency Diagram

```
                    ┌─────────────────┐
                    │  main.py        │
                    │  (entry point)  │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │  main_window.py │◄──── param_card_widget.py
                    │  (GUI)          │◄──── batch_results_dialog.py
                    └──┬──────────┬──┘◄──── dead_region_dialog.py
                       │          │
           ┌───────────▼──┐  ┌────▼──────────────┐
           │  worker.py   │  │  session_manager.py│
           │  (QThread)   │  │                    │
           └───────┬──────┘  └────────────────────┘
                   │                    │
          ┌────────▼──────────┐         │
          │  optuna_builder.py│◄────────┘
          │  (ask / tell)     │
          └──────┬────────────┘
                 │
      ┌──────────▼──────────────────────────────┐
      │            parameter_config.py           │
      │  (ParameterConfig, StudyConfig, etc.)    │
      └──────────┬───────────────────────────────┘
                 │                │
     ┌───────────▼──┐    ┌────────▼───────┐
     │ csv_loader.py│    │sampler_utils.py│
     │              │    │                │
     └──────────────┘    └────────────────┘
```

All backend modules (`optuna_builder`, `session_manager`, `csv_loader`,
`sampler_utils`) import only from `parameter_config` and standard library /
third-party packages — they have **no dependency on PySide6** and can be used
without a GUI.

---

### 5.3 The Ask / Tell Cycle

One "round" of optimisation looks like this:

```
 Worker thread                 Main thread (GUI)             User / Lab
 ─────────────                 ─────────────────             ──────────
 ask_batch()
   Optuna suggests N params
   → N Trial objects
 mark_batch_pending()
   Saves session JSON
   Writes pending_batch.csv ──────────────────────────────► Lab runs experiments
 emit batch_ready signal
                               BatchResultsDialog opens
                               (auto-fills from CSV if available)
                                                             User enters values
                               submit_results() called
 [unblocked by Event]
 tell_batch()
   Results stored in SQLite
 clear_pending_batch()
   Removes pending_batch.csv
 emit batch_complete signal
                               UI tables updated
```

This cycle repeats `n_batches` times, then `optimization_done` is emitted.

---

## 6. Module Reference

### 6.1 `parameter_config.py`

Defines all shared data models. **No external dependencies** beyond the
standard library.

#### `ParameterType` (Enum)

```python
class ParameterType(Enum):
    INT         = "INT"
    FLOAT       = "FLOAT"
    BOOL        = "BOOL"
    CATEGORICAL = "CATEGORICAL"
```

#### `AllowedSubRange`

A single continuous allowed interval `[low, high]`.

```python
@dataclass
class AllowedSubRange:
    low: float
    high: float
```

Used in `ParameterConfig.allowed_subranges` to describe the valid parameter
space after dead regions have been removed.

#### `ParameterConfig`

Full configuration for one experiment parameter.

| Field | Type | Description |
|---|---|---|
| `name` | `str` | Column name in the CSV |
| `ptype` | `ParameterType` | Data type |
| `enabled` | `bool` | If False, excluded from optimisation |
| `full_min` | `float` | Absolute minimum (INT / FLOAT) |
| `full_max` | `float` | Absolute maximum (INT / FLOAT) |
| `allowed_subranges` | `List[AllowedSubRange]` | Valid intervals (complement of dead zones). Defaults to `[full_min, full_max]` |
| `step` | `Optional[int]` | Step size for INT params (None = 1) |
| `all_choices` | `List[str]` | All unique values seen in CSV (CATEGORICAL / BOOL) |
| `allowed_choices` | `List[str]` | Subset the user allows (CATEGORICAL) |
| `fixed_value` | `Optional[bool]` | For BOOL: None = optimise, True/False = hold fixed |

Serialisation: `to_dict()` / `from_dict()` for JSON persistence.

#### `ObjectiveConfig`

```python
@dataclass
class ObjectiveConfig:
    column_name: str
    direction: Literal["minimize", "maximize"] = "minimize"
```

#### `ParameterConstraint`

An algebraic rule that the suggested experiment must satisfy.

```python
@dataclass
class ParameterConstraint:
    expression:     str                     # e.g. "CsPbI + FAPbI + MAPbI"
    operator:       Literal["=", "<=", ">="]
    target:         float                   # e.g. 1.0
    residual_param: Optional[str] = None    # equality only: param computed from others
```

Key methods:
- **`is_satisfied(params) → (bool, float)`** — evaluates the expression with the
  given params dict; returns `(satisfied, violation_magnitude)`.
- **`eval_expr(expression, params) → float`** — static method; evaluates a
  Python arithmetic expression with the given variable bindings.

#### `StudyConfig`

Top-level configuration for an entire optimisation session.

| Field | Type | Default | Description |
|---|---|---|---|
| `parameters` | `List[ParameterConfig]` | `[]` | All input parameters |
| `objectives` | `List[ObjectiveConfig]` | `[]` | Result columns to optimise |
| `constraints` | `List[ParameterConstraint]` | `[]` | Algebraic constraints on parameter values |
| `batch_size` | `int` | `1` | Suggestions per round |
| `n_batches` | `int` | `10` | Total rounds |
| `sampler_name` | `str` | `"TPE"` | `"TPE"`, `"NSGAII"`, `"Random"`, or `"GP"` |
| `replicate_aggregation` | `bool` | `False` | Enable replicate aggregation on CSV load |
| `replicate_tolerance` | `float` | `1e-6` | Absolute ±tolerance for numeric parameters when merging replicates |
| `auto_stop` | `bool` | `False` | Stop when the best value hasn't improved by the threshold |
| `auto_stop_min_improvement` | `float` | `0.01` | Minimum relative improvement per batch (1% default) |
| `auto_stop_n_batches` | `int` | `3` | Window of consecutive batches to check for convergence |
| `context_variables` | `List[ContextConfig]` | `[]` | Uncontrollable environmental columns (see §3.11) — learned by the surrogate but never suggested |

#### `ContextConfig`

Configuration for one context variable (uncontrollable environmental condition).

```python
@dataclass
class ContextConfig:
    column_name: str           # CSV column name
    description: str = ""      # Optional human-readable label (shown in GUI)
```

Context values are stored in each completed trial as `user_attrs["ctx_<column_name>"]`
so the surrogate can access them as additional features during training.

---

### 6.2 `csv_loader.py`

Handles all CSV I/O and auto-detection logic.

#### `load_csv(path) → pd.DataFrame`

Reads a CSV and strips whitespace from column names.

#### `infer_column_type(series, categorical_threshold=8) → ParameterType`

Auto-detects the parameter type of a pandas Series using this priority order:

1. **BOOL** — dtype bool, or ≤ 2 unique values all in `{0, 1, True, False}`
2. **CATEGORICAL** — object/string dtype
3. **CATEGORICAL** — numeric but ≤ `categorical_threshold` unique values
4. **INT** — all non-null values equal their integer cast
5. **FLOAT** — everything else

**To change the threshold** for when a numeric column is treated as
categorical, pass `categorical_threshold=N` when calling
`extract_param_defaults()`.

#### `extract_param_defaults(df, result_columns, categorical_threshold=8) → List[ParameterConfig]`

Builds a `ParameterConfig` for each non-result column using the inferred
types and the min/max (or unique choices) found in the data.

#### `load_trials_from_csv(df, config) → List[dict]`

Converts complete rows (where all objective columns have values) into a list
of `{"params": {...}, "values": [...]}` dicts for seeding into Optuna.

#### `append_rows_to_csv(path, rows)`

Appends new result rows to the experiment CSV. Called after each batch is
submitted, so the CSV always reflects the full history.

---

### 6.3 `sampler_utils.py`

Dead-region-aware helpers for Optuna parameter suggestion.

#### The Dead-Region Problem

Standard Optuna `suggest_int(name, low, high)` cannot skip intervals. For
parameters with forbidden zones (e.g. a spin coater that vibrates dangerously
between 2800–3200 rpm), the solution is a **two-level suggestion**:

1. **Level 1 (categorical):** pick which sub-range to sample from, weighted
   by the number of valid values each sub-range contains.
2. **Level 2 (int/float):** sample the actual value within the chosen
   sub-range.

This approach is compatible with Optuna's TPE Parzen estimator.

#### `subrange_suggest_int(trial, name, subranges, step=1) → int`

Suggests an integer from the union of `subranges`. With a single sub-range
this is identical to `trial.suggest_int()`.

#### `subrange_suggest_float(trial, name, subranges) → float`

Same but for floats, weighted by interval width.

#### `compute_allowed_subranges(full_min, full_max, dead_regions) → List[AllowedSubRange]`

Computes the complement of `dead_regions` within `[full_min, full_max]`.

```python
# Example: spin speed 1000–5000, dead zone 2800–3200
allowed = compute_allowed_subranges(1000, 5000, [(2800, 3200)])
# → [AllowedSubRange(1000, 2800), AllowedSubRange(3200, 5000)]
```

Dead regions are **clipped, sorted, and merged** before inversion, so
overlapping or out-of-bounds inputs are handled gracefully.

Raises `ValueError` if dead regions cover the entire range.

#### `validate_subranges(subranges, full_min, full_max) → List[str]`

Returns a list of human-readable error strings (empty = valid). Checks for:
- Empty list
- Zero-width sub-ranges (`low >= high`)
- Out-of-bounds sub-ranges
- Overlapping sub-ranges

---

### 6.4 `optuna_builder.py`

Translates `StudyConfig` into a live Optuna study and provides the
ask/tell batch interface.

#### `build_study(config, storage_path, study_name) → optuna.Study`

Creates (or reloads) a persistent Optuna study backed by a SQLite database.

- **`storage_path`** — absolute path to the `.db` file.
- **`study_name`** — unique name; `load_if_exists=True` means this is safe to
  call on every app start.
- Sampler is chosen by `config.sampler_name`:
  - `"TPE"` → `TPESampler(seed=42, multivariate=True)`
  - `"NSGAII"` → `NSGAIISampler(seed=42)` (multi-objective only)
  - `"Random"` → `RandomSampler(seed=42)`

#### `build_distributions(config) → Dict[str, BaseDistribution]`

Returns the Optuna distributions dict that matches the internal parameter key
space. Required by `study.ask()` and `load_historical_trials()`.

For multi-sub-range parameters the keys are:
- `"{name}__range_idx"` — `CategoricalDistribution` (which sub-range)
- `"{name}__in_range_{idx}"` — `IntDistribution` or `FloatDistribution`

#### `ask_batch(study, config, batch_size) → List[optuna.Trial]`

Asks Optuna for `batch_size` suggestions without running any objective.
Returns `Trial` objects, each with `.number` and `.params`.

#### `tell_batch(study, trial_numbers, results)`

Reports measured results back for the given trial numbers.

- `trial_numbers`: list of `int`
- `results`: list of `[float]` (single objective) or `[float, float, ...]`
  (multi-objective)

#### `load_historical_trials(study, trial_dicts, config) → (added, skipped)`

Adds completed trials from a list of `{"params": {...}, "values": [...]}` dicts
to the study. Deduplicates by parameter fingerprint so it is safe to call
after every CSV reload.

Returns `(number_added, number_skipped)`.

#### `get_pareto_front(study) → List[FrozenTrial]`

For multi-objective studies returns the Pareto front; for single-objective
returns `[study.best_trial]`.

---

### 6.5 `session_manager.py`

Provides save/load persistence for the entire application state.

#### `SessionState` dataclass

| Field | Type | Description |
|---|---|---|
| `session_path` | `str` | Absolute path to the `_session.json` file |
| `storage_path` | `str` | Absolute path to the Optuna `.db` file |
| `study_name` | `str` | Unique Optuna study name |
| `csv_path` | `str` | Path to the experiment data CSV |
| `study_config` | `StudyConfig` | Full configuration |
| `pending_batch` | `Optional[List[dict]]` | Trials asked but not yet told |

`pending_batch` entries have the shape:
```python
{"trial_number": int, "params": {"param_name": value, ...}}
```

#### `SessionManager` (static methods)

| Method | Description |
|---|---|
| `create_new_session(config, csv_path, session_dir)` | Creates a new session and returns the initial `SessionState`. The SQLite DB is not created yet — Optuna creates it lazily. |
| `save(state)` | Writes state to disk **atomically** (write-to-.tmp then rename) to prevent corruption. |
| `load(session_path)` | Loads a `_session.json`. Raises `FileNotFoundError` if the paired `.db` is missing. |
| `list_recent_sessions(n=5)` | Returns the N most recent sessions from `~/.labopt_sessions.json`, filtering out any that no longer exist on disk. |
| `mark_batch_pending(state, trials)` | Saves the pending batch to the session JSON and writes `pending_batch.csv` for the lab. |
| `clear_pending_batch(state)` | Clears the pending batch and deletes `pending_batch.csv`. |
| `match_pending_to_csv(state, df)` | Tries to match pending trial parameters against rows in a DataFrame (for auto-filling result dialogs). Returns `{trial_number: [values]}` or `None`. |

The global recent-session registry is stored at `~/.labopt_sessions.json`
(user's home directory).

---

### 6.6 `worker.py`

A `QThread` subclass that runs the batch optimisation loop in the background,
keeping the GUI responsive.

#### Signals

| Signal | Payload | When emitted |
|---|---|---|
| `batch_ready` | `List[dict]` — `{"trial_number": int, "params": dict}` | After `ask_batch()` completes; GUI should open `BatchResultsDialog` |
| `batch_complete` | `(batches_done: int, total_batches: int)` | After `tell_batch()` completes |
| `optimization_done` | `str` — `"completed"`, `"converged"`, or `"cancelled"` | All batches done, auto-stop triggered, or stop() was called |
| `error` | `str` — error message | On unhandled exception |

#### Thread-safety pattern

The worker waits on a `threading.Event` (`_results_ready`) after emitting
`batch_ready`. The main thread calls `submit_results()` or `cancel_results()`
from the results dialog, which sets the event and unblocks the worker.

#### Control methods (call from the main thread)

| Method | Effect |
|---|---|
| `pause()` | Blocks the loop at the next pause-check (before each ask) |
| `resume()` | Unblocks the loop |
| `stop()` | Sets the stop flag; also unblocks any waiting events so the thread exits cleanly |
| `submit_results(results)` | Delivers results and unblocks the worker |
| `cancel_results()` | Cancels the current batch and stops the loop |

---

### 6.7 GUI Widgets

#### `main_window.py — MainWindow`

The top-level `QMainWindow`. Key responsibilities:

- **`_do_load_csv(path)`** — loads CSV, infers column types, builds parameter
  cards, auto-loads historical trials into a new or existing study.
- **`_action_ask_next_batch()`** — syncs config from UI, creates/resumes
  study, starts `OptimizationWorker`.
- **`_on_batch_ready(param_dicts)`** — opens `BatchResultsDialog`; tries to
  auto-fill from the CSV via `SessionManager.match_pending_to_csv()`.
- **`_on_results_submitted(results)`** — calls `worker.submit_results()`.
- **`_on_batch_complete(done, total)`** — refreshes results tables and
  auto-switches the left dock to the **Analysis** tab so the user sees
  the new data without any manual clicking.
- **`_refresh_results_tables()`** — updates the two `QTableWidget`s in the
  Analysis tab's **Trials** and **Best/Pareto** inner sub-tabs.

Left dock layout (three outer tabs via `QTabWidget`):

| Outer tab | Inner sub-tabs / Contents |
|---|---|
| **Settings** | Objectives group, Sampler group, Batch Settings group, warning label, Ask Next Batch button, Pause button |
| **Analysis** | Inner tabs: Dataset Health · Trials · Best/Pareto · Power Analysis. Right panel shows: Dataset Health widget / Design Space panel / Power Analysis result panel depending on active inner tab. |
| **DoE** | DoE widget — strategy selection, N, generate, pairplot + coverage metrics in right panel |

#### `design_space_widget.py — DesignSpaceWidget / CorrelationWidget / DesignSpaceDialog`

**`DesignSpaceWidget`** — embeds a Matplotlib figure showing historical data
in parameter space. Plot type is chosen automatically:

| # numeric params | Plot type |
|---|---|
| ≤ 5 | Pairwise lower-triangle scatter grid with diagonal histograms |
| 6–12 | Parallel coordinates (one vertical axis per parameter) |
| > 12 | 1-D marginal strip (stacked histograms) |

Key methods:
- **`refresh(df, params, objectives, suggestions=None)`** — redraws the plot.
- **`clear()`** — hides the canvas and shows the placeholder.
- **`_add_colorbar(sm, ax_or_axes, label)`** — attaches a colorbar with
  human-readable tick labels (e.g. "1.4M" instead of "1.4 × 10⁶") so the
  axis label never overlaps the offset text.

**`CorrelationWidget`** — embeds a Matplotlib heatmap showing pairwise
Pearson or Spearman correlations between all numeric parameters and all
objective columns.

Key features:
- **Pearson / Spearman** dropdown — switch method without reopening.
- **⟳ Refresh** button — manual redraw.
- Cells annotated with the numeric correlation value (bold).
- Dashed line separates the parameter block from the objective block.
- Colours scale from blue (–1) → white (0) → red (+1) using `RdBu_r`.

Key methods:
- **`refresh(df, params, objectives)`** — recomputes and redraws.
- **`clear()`** — resets the canvas.

**`DesignSpaceDialog`** — non-modal `QDialog` wrapping both widgets in a
`QTabWidget` ("📊 Design Space" | "🔗 Correlation Matrix"). Capped to the
screen size on first open; freely resizable thereafter.

Key methods:
- **`refresh(df, params, objectives, suggestions=None)`** — calls both
  `DesignSpaceWidget.refresh()` and `CorrelationWidget.refresh()`.
- **`clear()`** — calls both widgets' `clear()`.
- **`hide()`** — hides the window without destroying data (reopen is instant).

#### `param_card_widget.py — ParamCardWidget`

A `QFrame` representing one parameter. It:
- Shows different controls depending on `ParameterType`
  (spin boxes for numeric, checkboxes for categorical, radio buttons for bool).
- Has a **Dead Regions** button that opens `DeadRegionDialog`.
- Exposes `get_config() → ParameterConfig` to read the current UI state.
- Exposes `set_config(ParameterConfig)` to populate from a saved session.

#### `batch_results_dialog.py — BatchResultsDialog`

A `QDialog` showing a table of suggested parameters (read-only) and editable
result cells. Users can type values directly or import from a CSV.
Emits the filled-in results list when **Submit** is clicked.

#### `dead_region_dialog.py — DeadRegionDialog`

A `QDialog` for defining forbidden intervals on a numeric parameter.
- Displays existing sub-ranges and allows adding/removing rows.
- Shows a live **preview** of the allowed ranges as the user edits.
- Validates with `sampler_utils.validate_subranges()` before accepting.
- For categorical parameters, shows a checklist to un-allow specific values.

#### `constraint_dialog.py — ConstraintDialog`

A `QDialog` for creating, editing, and removing algebraic parameter
constraints. Opened via the **📐 Constraints…** button in the Objectives panel.

Each constraint row contains:
- **Expression** field — Python arithmetic expression over parameter names.
- **Operator** combo — `=`, `<=`, `>=`.
- **Target** spin box — numeric RHS value.
- **Residual param** field — (equality only) the parameter computed from the others.
- **Validate** button — checks syntax and that the residual name exists in the
  parameter list.
- **🗑 Remove** button — removes the row.

Key methods:
- **`get_constraints() → List[ParameterConstraint]`** — returns the validated
  list of constraints when the dialog is accepted.

---

### 6.8 `main.py` & `BHOP.py`

#### `main.py`

```python
def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
```

Simple entry point. Run with `python main.py`.

#### `BHOP.py`

Contains `run_headless_example()` — a fully annotated scripting template.
Demonstrates:
1. Building a `StudyConfig` with dead regions.
2. Creating a session in a temp directory.
3. Seeding 3 historical data points.
4. Asking for a batch.
5. Measuring with a mock function.
6. Telling the results.

Run with `python BHOP.py` to see it in action without the GUI.

---

### 6.9 `contextual_sampler.py`

Provides the RF-based contextual acquisition function used when context
variables are defined. Fully independent of PySide6 — usable in headless
scripting.

#### `ContextualSurrogate`

The central class. Fits a Random Forest on `(controllable_params + context_vars)
→ objective` and uses Expected Improvement to recommend controllable parameter
values given a fixed current context.

```python
class ContextualSurrogate:
    def __init__(self, config: StudyConfig): ...
    def fit(self, study: optuna.Study) -> bool: ...
    def suggest(self, current_context: dict, n_return: int = 1) -> List[dict]: ...
```

**`fit(study) → bool`**
- Reads all COMPLETE trials from `study`.
- Controllable param values come from `trial.params`.
- Context values come from `trial.user_attrs["ctx_<name>"]`.
- Trials with missing context have those features imputed with the column mean.
- Returns `True` if ≥ `MIN_TRIALS` (15) complete trials exist; `False` otherwise.

**`suggest(current_context, n_return=1) → List[dict]`**
- Generates 2000 Latin Hypercube candidates over the controllable parameter space.
- Appends the fixed `current_context` values to each candidate's feature vector.
- Scores each candidate with Expected Improvement (EI) using per-tree variance
  from `rf.estimators_` for uncertainty estimation.
- Returns the top `n_return` candidates sorted by EI, as plain `{name: value}` dicts.

**EI formula (minimisation):**
```
EI(x) = (y_best - μ(x)) · Φ(z) + σ(x) · φ(z)
where z = (y_best - μ(x)) / σ(x)
```
For maximisation, the sign of `(y_best - μ(x))` is flipped.

#### Integration with `ask_batch`

When `ask_batch(study, config, batch_size, context=current_context)` is called
with a non-empty `context` dict and `config.context_variables` is non-empty:

1. Standard Optuna `study.ask()` is called to create `batch_size` RUNNING trials
   (preserving trial numbering and state management).
2. If `ContextualSurrogate.fit()` succeeds, `suggest()` returns RF-optimised
   param dicts conditioned on the current context.
3. The RF-chosen param values override the Optuna-suggested params in the
   `BatchSuggestion.params` field shown to the user.
4. `tell_batch()` uses the original Optuna trial numbers; context values are
   stored as `user_attrs` on the corrected COMPLETE trial.

If `fit()` returns `False` (insufficient data), the Optuna-suggested params are
used unmodified (standard BO behaviour).

#### Multi-objective contextual suggestions

For multi-objective studies, `ContextualSurrogate` fits one RF per objective.
Candidates are scored by the **product** of per-objective EI values. This is a
practical approximation — it does not compute the full multi-objective EI
(EHVI), but is fast and reasonable for 2–3 objectives.

---

## 7. Validation Script (`validate_perovskite.py`)

This script verifies that the surrogate model and BO suggestions are reliable
**before** using the optimiser in a real experiment campaign, using the fully
measured perovskite stability dataset as ground truth.

### 7.1 What It Validates and Why

Because the dataset (`Perovskite_dataset.csv`) is closed and fully measured,
it can be treated as ground truth. Five rigorous checks are run:

| Check | Why it matters |
|---|---|
| **§0 Sanity checks** | Confirm the data is internally consistent (composition sums, replicates) |
| **§1 Surrogate hold-out** | Verify the model can *predict* held-out compositions — if it can't, its suggestions are worthless |
| **§2 Virtual BO** | Simulate the full BO loop on the dataset and compare against random sampling — the gold-standard benchmark |
| **§3 Acquisition surface** | Check that suggestions are physically valid and the model landscape looks plausible |
| **§4 Domain knowledge** | Cross-check predictions against known perovskite chemistry (MA-rich = unstable) |

---

### 7.2 How to Run It

From the project root directory:

```bash
# Windows (adjust path to your python.exe if needed)
"C:\Users\simon\AppData\Local\Python\pythoncore-3.14-64\python.exe" validate_perovskite.py

# macOS / Linux
python validate_perovskite.py
```

Runtime is approximately **3–8 minutes** depending on CPU speed (the repeated
5-fold CV and 10 × 30-step virtual BO are the slow parts).

All plots are saved to `validation_results/` and a metrics table is saved to
`validation_results/surrogate_metrics.csv`. The console prints a pass/fail
checklist at the end.

---

### 7.3 Configuration Constants

All tunable knobs are at the top of the file under `# CONFIGURATION`:

```python
CSV_PATH   = "test_data/Perovskite_dataset.csv"  # path to your dataset
OUT_DIR    = "validation_results"                 # output folder for plots

SEED       = 42       # random seed for reproducibility
TEST_SIZE  = 0.30     # fraction held out for the 70/30 split
N_CV_FOLDS = 5        # k in k-fold cross-validation
N_CV_REPS  = 5        # how many times to repeat the k-fold CV

N_SEED_BO  = 8        # initial random points before BO starts
N_BO_ITER  = 30       # BO steps per run (after seeding)
N_BO_RUNS  = 10       # independent BO runs for confidence bands
GRID_STEP  = 0.025    # resolution of the simplex grid (smaller = finer heatmap)
EI_XI      = 0.01     # Expected Improvement exploration bonus
                      # (larger = more exploration, smaller = more exploitation)

FEATURES   = ["CsPbI", "FAPbI", "MAPbI"]   # input column names
TARGET     = "Instability index"             # result column name
```

**Common adjustments:**

| What to change | Which constant | Effect |
|---|---|---|
| Use a different dataset | `CSV_PATH`, `FEATURES`, `TARGET` | Points at a different CSV |
| Faster run (less accurate) | Reduce `N_CV_REPS`, `N_BO_RUNS` | Fewer repeat runs |
| Finer heatmap | Reduce `GRID_STEP` (e.g. `0.01`) | More grid points, slower |
| More exploration in BO | Increase `EI_XI` (e.g. `0.1`) | Wider uncertainty bonus |
| Stricter surrogate test | Increase `TEST_SIZE` | Fewer training points = harder test |

---

### 7.4 Section-by-Section Breakdown

#### §0 — Data Loading & Sanity Checks (`section0`)

1. Loads the CSV and prints basic stats (row count, min/max/mean of target).
2. **Composition sum check**: verifies `CsPbI + FAPbI + MAPbI ≈ 1.0` for
   every row (tolerance ±0.02). Flags any violations.
3. **Replicate analysis**: groups rows by composition, counts replicates,
   reports max within-group standard deviation and median coefficient of
   variation.
4. Shows the top-5 compositions by mean instability index.
5. **Saves two plots:**
   - `s0_ternary_raw.png` — ternary scatter of all measured compositions,
     coloured by mean instability (log scale, green = stable).
   - `s0_replicate_variance.png` — same scatter but coloured by within-group
     standard deviation (shows where noise is highest).

#### §1 — Surrogate Hold-out Validation (`section1`)

1. Averages replicates → one value per unique composition.
2. **(A) 70/30 hold-out split**: trains both a Random Forest (RF) and a
   Gaussian Process (GP) on 70% of the data, predicts on the remaining 30%.
3. **(B) Repeated 5-fold CV**: runs `N_CV_FOLDS × N_CV_REPS` fits, averages
   the out-of-fold predictions.
4. Reports for each model × split: **Pearson r**, **Spearman ρ**, **RMSE**,
   **MAE**.
5. **Saves two plots:**
   - `s1_predicted_vs_true.png` — 4-panel predicted-vs-true scatter (RF
     hold-out, GP hold-out, RF CV, GP CV), coloured by dominant cation region.
   - `s1_residuals_by_region.png` — residual plots coloured by region to
     detect systematic bias.

The surrogate models used:
- **Random Forest**: 500 trees, `min_samples_leaf=2`
- **Gaussian Process**: `ConstantKernel × Matérn(ν=2.5) + WhiteKernel`,
  fitted with 5 restarts, `normalize_y=True`

#### §2 — Pool-based Virtual BO Experiment (`section2`)

1. Uses all unique compositions as a fixed **pool**.
2. Starts each run with `N_SEED_BO` random compositions.
3. At each of `N_BO_ITER` steps:
   - Fits a GP surrogate on all observed points.
   - Computes **Expected Improvement (EI)** on all unobserved pool points.
   - Picks the point with the highest EI.
   - "Measures" it by looking up the true value from the dataset.
4. Compares four strategies: **GP+EI**, **RF+EI**, **Greedy** (GP mean only,
   no exploration), **Random**.
5. Runs `N_BO_RUNS` independent repetitions for confidence bands.
6. Reports: median steps to reach the top-20% threshold for each strategy.
7. **Saves two plots:**
   - `s2_bo_convergence.png` — convergence curves (best found vs. evaluations).
   - `s2_bo_convergence_normalised.png` — normalised version (1.0 = global best found).

#### §3 — Acquisition Surface & Suggestion Sanity (`section3`)

1. Generates a regular grid of `~861` compositions covering the full simplex
   (step = `GRID_STEP`).
2. Predicts GP mean, GP std, and RF mean on the grid.
3. Computes EI across the grid.
4. Picks the **top-5 EI grid points** as "next suggestions" and checks:
   - Do the fractions sum to 1.0? ✓/✗
   - Are they inside the convex hull of the existing data (not extrapolating)?
   - Reports predicted mean ± σ for each.
5. Computes correlation between GP predicted mean and MA fraction (should be
   strongly positive — MA-rich = more unstable).
6. **Saves four plots:**
   - `s3_gp_mean.png` — ternary heatmap of GP predicted mean (log scale).
   - `s3_gp_std.png` — ternary heatmap of GP uncertainty.
   - `s3_gp_ei.png` — ternary heatmap of EI (acquisition surface), with
     gold stars marking the top-5 suggestions.
   - `s3_rf_mean.png` — ternary heatmap of RF predicted mean.

#### §4 — Domain Knowledge Cross-check (`section4`)

1. Predicts GP and RF values at the three pure-component corners (pure Cs,
   pure FA, pure MA).
2. Verifies that MA corner > Cs corner and MA corner > FA corner (literature:
   pure MAPbI₃ is unstable).
3. Prints the top-10 observed compositions (lowest mean instability).
4. Prints the top-10 grid compositions by GP predicted mean.
5. Checks that the best GP-predicted composition has MA < 20%.
6. **Saves two plots:**
   - `s4_top10_compositions.png` — ternary diagram with all data in grey and
     top-10 highlighted as diamonds (left: GP prediction; right: observed).
   - `s4_instability_vs_MA.png` — scatter of instability vs. MA fraction
     overlaid with GP mean curve from the grid.

#### §5 — Summary Pass/Fail Report (`section5`)

Prints a formatted table with 10 checks and their status. Also saves
`validation_results/surrogate_metrics.csv` with all numeric metrics in a
machine-readable format.

---

### 7.5 Output Files

All saved to `validation_results/`:

| File | What it shows |
|---|---|
| `s0_ternary_raw.png` | Raw data landscape — where stable compositions are |
| `s0_replicate_variance.png` | Experimental noise level across the triangle |
| `s1_predicted_vs_true.png` | Surrogate accuracy (4 panels) |
| `s1_residuals_by_region.png` | Systematic bias check by region |
| `s2_bo_convergence.png` | BO vs. random convergence curves |
| `s2_bo_convergence_normalised.png` | Same, normalised to global best |
| `s3_gp_mean.png` | GP predicted mean heatmap |
| `s3_gp_std.png` | GP uncertainty heatmap (where the model is least confident) |
| `s3_gp_ei.png` | Acquisition surface + top-5 suggested experiments (gold stars) |
| `s3_rf_mean.png` | RF predicted mean heatmap (cross-check vs. GP) |
| `s4_top10_compositions.png` | Where the model thinks the best compositions are |
| `s4_instability_vs_MA.png` | MA-fraction trend check |
| `surrogate_metrics.csv` | Tabular: Pearson r, Spearman ρ, RMSE, MAE for both models × both splits |

---

### 7.6 Interpreting the Pass/Fail Report

The final checklist uses these thresholds (all adjustable in `section5`):

| Check | Pass condition | What it means if it fails |
|---|---|---|
| Composition sums | 0 violations | Data has a formatting error — fix before using |
| Pearson r > 0.5 on hold-out | Both RF and GP | Model cannot predict held-out points — trust no suggestions |
| Spearman ρ > 0.5 on hold-out | Both RF and GP | Model cannot rank compositions correctly |
| CV RMSE < 30% of range | Both models | Prediction error is too large relative to the measurement scale |
| BO reaches top-20% faster than random | GP+EI ≤ Random | BO gives no benefit — check kernel, scaling, or acquisition settings |
| Top-5 EI suggestions inside convex hull | All 5 | Model is suggesting extrapolations — increase data coverage or reduce `GRID_STEP` |
| Top-5 suggestions sum to 1.0 | All 5 | Grid generation bug — never happens with the current simplex grid |
| GP mean vs. MA correlation r > 0.3 | Positive correlation | Model has inverted the physics — check target column direction |
| MA corner worse than Cs corner | GP predicts correctly | Model is biased — investigate outliers or kernel choice |
| Best GP composition has MA < 20% | True | Model recommends MA-rich compositions — physically wrong, check scaling |

**Overall rating:**
- 10/10 PASS → surrogate and BO are reliable for this dataset.
- 7–9/10 → review failures individually; minor issues may be acceptable.
- < 7/10 → something is fundamentally wrong; do not rely on suggestions.

---

## 8. Configuration Reference

### `StudyConfig` — full field table

| Field | Type | Default | Notes |
|---|---|---|---|
| `parameters` | `List[ParameterConfig]` | `[]` | Ordered list of all input parameters |
| `objectives` | `List[ObjectiveConfig]` | `[]` | 1 objective = single-obj; ≥2 = multi-obj |
| `constraints` | `List[ParameterConstraint]` | `[]` | Algebraic constraints on parameter values |
| `batch_size` | `int` | `1` | Experiments per round (1–20 is typical) |
| `n_batches` | `int` | `10` | Total rounds; can be increased mid-session |
| `sampler_name` | `str` | `"TPE"` | `"TPE"`, `"NSGAII"`, `"Random"`, or `"GP"` |
| `replicate_aggregation` | `bool` | `False` | Enable replicate merging on CSV load |
| `replicate_tolerance` | `float` | `1e-6` | Absolute ±tolerance for merging numeric params |
| `auto_stop` | `bool` | `False` | Enable convergence-based auto-stop |
| `auto_stop_min_improvement` | `float` | `0.01` | Minimum relative improvement per batch (1%) |
| `auto_stop_n_batches` | `int` | `3` | Window of consecutive batches to check |

### `ParameterConfig` — full field table

| Field | Type | Default | Applies to |
|---|---|---|---|
| `name` | `str` | required | All |
| `ptype` | `ParameterType` | required | All |
| `enabled` | `bool` | `True` | All |
| `full_min` | `float` | `0.0` | INT, FLOAT |
| `full_max` | `float` | `1.0` | INT, FLOAT |
| `allowed_subranges` | `List[AllowedSubRange]` | `[full_min, full_max]` | INT, FLOAT |
| `step` | `Optional[int]` | `None` (= 1) | INT only |
| `all_choices` | `List[str]` | `[]` | CATEGORICAL, BOOL |
| `allowed_choices` | `List[str]` | `[]` | CATEGORICAL |
| `fixed_value` | `Optional[bool]` | `None` | BOOL only |

### Sampler comparison

| Sampler | Best for | Notes |
|---|---|---|
| `TPE` | Single objective, ≤ 20 parameters | Uses multivariate Parzen estimator. Best default choice. |
| `NSGAII` | Multi-objective | Genetic algorithm; batch sizes should be multiples of the population size |
| `Random` | Baselines / debugging | No learning; useful to verify the BO is adding value |

---

## 9. Common Adjustments & Recipes

### Change the dataset

1. Put your new CSV in `test_data/` (or anywhere accessible).
2. Launch the app → **File → Load CSV** → select your file.
3. The app auto-detects column types. Review the parameter cards and adjust
   ranges / types if needed.

---

### Add a dead region (forbidden parameter zone)

In the GUI:
1. Click the **Dead Regions** button on the parameter card.
2. Click **+** to add a row.
3. Enter the `[low, high]` of the forbidden interval.
4. Click **Apply** — the preview updates to show the remaining allowed ranges.

In code:
```python
from sampler_utils import compute_allowed_subranges
from parameter_config import ParameterConfig, ParameterType

config = ParameterConfig(
    name="spin_speed",
    ptype=ParameterType.INT,
    full_min=1000,
    full_max=5000,
    allowed_subranges=compute_allowed_subranges(1000, 5000, [(2800, 3200)]),
)
# Allowed: [1000, 2800] and [3200, 5000]
```

---

### Run multi-objective optimisation

1. In the Objectives panel, select **two or more** result columns.
2. Set direction for each (minimize / maximize).
3. The sampler is automatically switched to `NSGAII`.
4. After optimisation, the centre panel shows a **Pareto front** table instead
   of a single best trial.

In code:
```python
config = StudyConfig(
    objectives=[
        ObjectiveConfig("efficiency", "maximize"),
        ObjectiveConfig("cost",       "minimize"),
    ],
    sampler_name="NSGAII",
    ...
)
```

---

### Warm-start from a historical CSV

Load a CSV that already has result columns filled in. When you start the
optimisation, the app calls `load_historical_trials()` to inject all
complete rows into the study as COMPLETE trials. Optuna will use this history
to make better initial suggestions.

Deduplication is automatic — reloading the same CSV multiple times is safe.

---

### Change the BO sampler at runtime

In the GUI, change the **Sampler** dropdown before clicking "Ask Next Batch".
The new sampler takes effect from the next session creation — it does not
affect an already-running study since the sampler is fixed at `build_study()`
time.

To switch sampler mid-study programmatically, create a new study with
`load_if_exists=False` (losing history) or use `study.sampler =
optuna.samplers.TPESampler()` directly (undocumented but works).

---

### Adjust the Expected Improvement exploration level (validation script)

In `validate_perovskite.py`, change `EI_XI`:

```python
EI_XI = 0.01   # default — moderate exploration
EI_XI = 0.0    # pure exploitation (greedy)
EI_XI = 0.1    # more exploration (useful when the landscape is noisy)
```

---

### Point the validation script at a different dataset

1. Change `CSV_PATH`, `FEATURES`, and `TARGET` at the top of
   `validate_perovskite.py`.
2. If your data is not a 3-component ternary, the ternary plot functions will
   need to be replaced — they assume exactly 3 feature columns.
   For non-ternary data, replace `draw_ternary_frame` and `ternary_to_cart`
   with standard 2-D scatter or parallel-coordinates plots.

---

### Enforce a compositional constraint (fractions summing to 1)

**In the GUI:**
1. Load your CSV and select the objective column(s).
2. Click **📐 Constraints…**.
3. Click **+ Add**, then fill in:
   - Expression: `CsPbI + FAPbI + MAPbI`
   - Operator: `=`
   - Target: `1.0`
   - Residual param: `MAPbI`  ← LabOpt will compute this automatically
4. Click **Validate**, then **OK**.
5. Click **Apply Objectives →** as usual.

From this point, every batch suggestion will have `CsPbI + FAPbI + MAPbI = 1.0`
guaranteed. The `MAPbI` column will appear in the `BatchResultsDialog` with its
computed value already filled in.

**Programmatically (headless mode):**
```python
from parameter_config import ParameterConstraint, StudyConfig

config = StudyConfig(
    parameters=[...],          # CsPbI, FAPbI defined; MAPbI included too
    objectives=[...],
    constraints=[
        ParameterConstraint(
            expression="CsPbI + FAPbI + MAPbI",
            operator="=",
            target=1.0,
            residual_param="MAPbI",
        )
    ],
)
```

---

### Run only a subset of validation sections

Each section is a standalone function. You can call only what you need:

```python
from validate_perovskite import section0, section1
import pandas as pd

df = pd.read_csv("test_data/Perovskite_dataset.csv")
s0 = section0(df)
s1 = section1(df)
# Skip §2 (slow virtual BO) and go straight to domain check
```

---

## 10. Troubleshooting

### `UnicodeEncodeError: 'charmap' codec can't encode character`

**Cause:** Windows terminal using cp1252 encoding; the script prints Unicode
characters (─, ✓, ρ, §, etc.).

**Fix:** The script already calls `sys.stdout.reconfigure(encoding="utf-8")`
at startup. If you still see this error, run:

```cmd
chcp 65001
python validate_perovskite.py
```

Or launch from Windows Terminal (which defaults to UTF-8) instead of the
legacy cmd.exe.

---

### `FileNotFoundError: Optuna database not found`

**Cause:** The `_session.json` was moved without its paired `.db` file.

**Fix:** Keep both files in the same directory. If the `.db` was deleted,
the session cannot be recovered — start a new session and reload your CSV.

---

### `The system cannot find the file python.exe`

**Cause:** The Windows Store python stub is on PATH but points nowhere.

**Fix:** Use the full path to your Python interpreter:
```cmd
"C:\Users\<you>\AppData\Local\Python\pythoncore-3.14-64\python.exe" main.py
```
Or configure PyCharm's run configuration to use the correct interpreter
(`Settings → Project → Python Interpreter`).

---

### Session shows "pending batch" on startup but no dialog appears

**Cause:** The app was closed while a batch was pending. On the next start,
the session is loaded with `pending_batch` set.

**Fix:** Use **File → Load Updated CSV** to load a CSV that contains the
results, then the app will auto-match and open the result dialog. Alternatively,
click "Ask Next Batch" again — the pending batch results dialog will open
automatically.

---

### Optuna suggests values outside an expected range

**Cause:** The `allowed_subranges` may not be set correctly, or the type
was inferred as FLOAT when INT was expected.

**Fix:** Check the parameter card for that column. Ensure the type is correct
and the range is as expected. For integer parameters, make sure the CSV
column has no decimal values (e.g. `2000` not `2000.0`).

---

### The GP in the validation script is very slow

The GP fits `n_restarts_optimizer=5` times per fit. With 25 CV folds × 2 models
+ 10 BO runs × 30 steps, this adds up.

**To speed up:**
```python
# In validate_perovskite.py
N_CV_REPS  = 2   # reduce from 5
N_BO_RUNS  = 5   # reduce from 10

def make_gp():
    ...
    return GaussianProcessRegressor(
        kernel=kernel, n_restarts_optimizer=2,   # reduce from 5
        normalize_y=True, random_state=SEED,
    )
```

---

---

## 11. Assumptions, Limitations & When to Trust the Results

This section exists so you can make an **informed decision** about whether
LabOpt is appropriate for your experiment before committing real lab time to its
suggestions.  Every tool has assumptions; understanding them protects you from
misplaced confidence.

---

### 11.1 Data Assumptions

#### Replicate averaging
When two or more rows in your CSV have identical parameter values (replicates),
LabOpt averages them into a single training point before fitting the surrogate.

- **Assumes**: measurement noise is independent and identically distributed
  (i.i.d.) — i.e. each replicate is an unbiased noisy observation of the
  same true underlying value.
- **Breaks down when**: there is systematic batch-to-batch drift (e.g. equipment
  calibration shifts between runs), or when replicates come from meaningfully
  different conditions not captured in the CSV columns.
- **What to check**: `§0 – Replicate analysis` in the validation script prints
  the median coefficient of variation (CV).  A CV > 50 % is a warning sign.
  If replicates from the same day agree well but across-day replicates vary
  greatly, your system has drift — consider adding a time/batch column.

#### Stationarity
Both the Gaussian Process (GP) and the TPE surrogate assume the objective
function is **stationary** — that the smoothness and correlation length are
roughly the same everywhere in parameter space.

- **Breaks down when**: the landscape has abrupt phase transitions, bimodal
  distributions, or very different behaviour in different regions.
- **What to look for**: residual plots (`s1_residuals_by_region.png`)
  showing systematically higher errors in one part of parameter space.

#### Column independence
LabOpt treats each enabled CSV column as an independent free variable — with one important exception: **context variables are explicitly modelled with interactions**.

The RF surrogate used by the contextual sampler learns:

```
f(controllable_params + context_vars) → objective
```

This means the model learns that, say, `temperature = 180°C` produces high yield at `humidity = 40%` but low yield at `humidity = 80%` — a cross-term that a strict independence assumption would miss. Context variables therefore *intentionally* break column independence in a beneficial direction.

The independence concern still applies to **controllable parameters that are physically coupled but unconstrained**:

- **Breaks down when**: two controllable columns are physically linked but no algebraic constraint captures it (e.g. temperature and pressure in a sealed reaction vessel).
- **What to do**: use the **📐 Constraints…** dialog to add algebraic rules, or disable one of the coupled columns and compute it from the other.

#### No hidden variables
The surrogate can only learn from factors that are recorded in your CSV.

**Uncontrollable environmental factors** — ambient humidity, atmospheric pressure, reagent purity, equipment calibration drift — can be handled directly using **context variables** (§3.11). Mark these columns as context variables and the surrogate will learn their effect on the objective without treating them as optimisable inputs. This is the primary mechanism for addressing hidden environmental variables in LabOpt.

The remaining risk is for factors that are **never measured and recorded at all**:

- **Examples of truly hidden variables**: time-of-day effects, individual instrument behaviour that shifts without being logged, unknown reagent degradation not reflected in any column.
- **What this causes**: unexplained variance that looks like measurement noise, inflating RMSE and causing the surrogate to give inconsistent suggestions.
- **Mitigation for controllable hidden factors**: add them as parameters or categorical columns (e.g. `operator = "A"/"B"`, `batch = 1/2/3`) so the model can learn their effect.
- **Mitigation for uncontrollable numeric factors**: add them as context variables (see §3.11).
- **No mitigation**: completely unlogged factors — the only solution is better experimental record-keeping.

---

### 11.2 Optimizer Assumptions

#### TPE needs sufficient historical data
The TPE sampler builds a probabilistic model (Parzen density estimators).
Before it has seen roughly **5–10 trials per free parameter**, its model is
no better than random — the first few batches are essentially exploration.

> **Rule of thumb**: if you have fewer than `5 × N_parameters` historical
> rows in your CSV, load them first (via "Apply Objectives") to seed the model
> before asking for suggestions.  The app warns you if this ratio is not met.

#### Batch parallelism reduces per-trial efficiency
Standard sequential BO asks one experiment at a time, fits the surrogate,
then asks again.  LabOpt's batch mode asks `batch_size` experiments at once
using Optuna's **constant liar** approximation (each trial assumes the pending
results equal the current best).  This means:

- Batch BO requires **more total experiments** to reach a given quality than
  single-trial BO would.
- The degradation is modest for `batch_size ≤ 5`; it increases for larger batches.
- Use `batch_size = 1` if experiment throughput allows, to maximise learning rate.

#### EI assumes Gaussian noise
The Expected Improvement formula is optimal under Gaussian (symmetric,
light-tailed) measurement noise.  If your measurements have a heavy tail or
are skewed (common in degradation or lifetime data), EI will be overconfident.

- **Symptom**: the model repeatedly suggests compositions in a narrow region
  based on a few outlier observations.
- **Mitigation**: log-transform the target column before loading if the
  distribution is strongly right-skewed (e.g. lifetime data).

#### Categorical parameters are unordered
LabOpt encodes categorical parameters using `CategoricalDistribution`.  Optuna
does not know that `"low" < "medium" < "high"`.

- **What to do**: for ordinal categories, replace them with a numeric column
  (e.g. `0`, `1`, `2`) and set the type to `INT`.

#### Equality constraint: residual coordinate system
When an equality constraint is active (e.g. `A + B + C = 1`) with a residual
parameter, the surrogate operates in the **N−1 dimensional** internal space
of free parameters.  LabOpt enforces the constraint by:

1. Failing the raw Optuna suggestion (if it violates the constraint).
2. Adding a corrected COMPLETE trial with the feasible values.

The surrogate therefore always trains on constraint-satisfying data.
However, the internal coordinate system is not the same as the physical
fractions — the surrogate may sample unevenly across the feasible simplex,
particularly in early iterations when the model is undetermined.  This is
expected and resolves as more data accumulates.

#### Power analysis and BO sample requirements

The **Power Analysis** inner sub-tab (§3.14) computes required sample sizes
using the classical two-sided t-test formula.  This is a **useful planning
tool** but
answers a fundamentally different question than Bayesian Optimisation:

| Goal | Appropriate tool | Typical N |
|---|---|---|
| *Find* the best parameters | Bayesian Optimisation | 30–150 (adaptive) |
| *Confirm* an improvement is statistically significant | Power analysis (t-test) | `7.85 × (σ/Δ)²` |

**BO typically needs far fewer experiments than the power N to find a good
solution.**  This is because BO is *adaptive* — it concentrates experiments in
promising regions rather than sampling randomly.  A surrogate trained on 40
well-chosen trials often outperforms a random search with 200 trials.  The power
N is the budget needed to *confirm* via a hypothesis test that the discovered
optimum is better than baseline by at least Δ — it is not the budget needed to
*find* that optimum.

**Practical interpretation of the adequacy badge:**

- ✅ **Adequate** (n ≥ power N): you have enough data to both find *and* statistically confirm improvements of Δ. Strong position.
- ⚠ **Borderline** (50–99% of power N): BO suggestions are likely still useful — the surrogate can learn from this data. You may not have enough for a formal statistical test of the final result, but the exploration is not wasted.
- 🔴 **Underpowered** (< 50% of power N): if σ >> Δ, measurements are so noisy relative to the effect you care about that the surrogate may struggle to learn any reliable pattern. Consider whether Δ is realistic for your system, or whether measurement precision can be improved.

**When power N is the right number to target:**  After BO identifies a promising parameter set, run replicates at that condition and at the baseline. The power N tells you how many total measurements you need (split across conditions) to publish a statistically credible claim that the improvement is real.

**The biggest risk:** If σ is very large relative to Δ (Cohen's d < 0.1), even BO will struggle — measurement noise drowns the signal completely. In this regime, improving measurement precision (reducing σ) is more valuable than running more experiments.

---

### 11.3 Validation Caveats

#### Virtual BO (§2) is optimistic
The pool-based virtual BO test (`section2` in `validate_perovskite.py`)
simulates the optimisation loop using **exact ground-truth values** from the
dataset.  In a real campaign:

- Each evaluation has measurement noise.
- You may not be able to hit the exact suggested composition in the lab.
- The pool is fixed (only compositions already in the dataset are candidates).

This means **real-world BO will typically converge more slowly** than the
virtual BO plots suggest.  The gap between BO and random is usually still
present, just smaller.

#### Good metrics on perovskite don't transfer
The validation suite (`validate_perovskite.py`) proves that the surrogate
machinery works correctly on the perovskite stability dataset.  It does
**not** prove that it will work on your dataset.

**Before trusting LabOpt suggestions for a new material system:**
1. Collect ≥ 30 historical data points covering your parameter space.
2. Adapt `validate_perovskite.py` to your CSV (change `FEATURES`, `TARGET`,
   and the domain-knowledge checks in `section4`).
3. Run it and confirm that Pearson r > 0.5 on the hold-out.
   4. Only then use LabOpt suggestions to guide new experiments.

#### Surrogate r > 0.5 does not mean absolute predictions are accurate
A Pearson r of 0.85 means the model ranks compositions well but does not
mean its absolute predictions are numerically precise.  RMSE quantifies the
typical absolute error — check it against the range of your target to assess
practical accuracy.

---

### 11.4 When to Use (and When Not to Use) LabOpt

#### Good fit ✅
| Situation | Why LabOpt helps |
|---|---|
| 3–15 continuous parameters | Well within TPE's reliable range |
| Experiments take hours to days | BO's sequential learning is worth the setup cost |
| Historical data available (≥ 20 rows) | Seeds the surrogate for better early suggestions |
| Noisy measurements with replicates | Averaging + GP WhiteKernel handles noise |
| Multi-component mixtures (fractions) | Use equality constraints with a residual param |

#### Use with caution ⚠
| Situation | Recommendation |
|---|---|
| > 15 free parameters | Switch to NSGAII; consider dimensionality reduction first |
| Very tight budget (< 20 experiments total) | BO may not outperform random; use Design of Experiments (DoE) instead |
| Strongly non-stationary landscape | Add domain-specific features or split into sub-regions |
| Many categorical parameters | TPE handles categories, but the space can be hard to explore |
| Strong time/batch effects | Add a batch column or use a model that accounts for drift |

#### Not recommended ❌
| Situation | Why |
|---|---|
| Real-time feedback loops (< minutes per experiment) | BO setup overhead exceeds benefit; use bandit algorithms |
| Combinatorial discrete spaces (e.g. molecular graph search) | Use graph neural networks + genetic algorithms |
| Safety-critical systems | LabOpt has no built-in safety constraints or failure modes; add guardrails manually |
| Fewer than 5 total experiments planned | You have no budget for exploration; use expert knowledge directly |

---

### 11.5 Reporting and Reproducibility

If you use LabOpt in research, include the following in your methods section:

- Optuna version (`pip show optuna`)
- Sampler used (TPE / NSGAII / Random)
- Number of historical seed trials
- Batch size and number of batches
- Any constraints applied (expression, operator, target, residual param)
- The `surrogate_metrics.csv` from the validation script

This allows others to assess the quality of your surrogate model and
reproduce your optimisation trajectory.

---

## 12. Design of Experiments (DoE)

The DoE feature helps you plan your first batch of experiments *before* any
LabOpt session has results.  A well-chosen initial design gives the surrogate
model a global view of the parameter space from the start, which typically
reduces the total number of experiments needed to reach the optimum by 20–40%.

---

### 12.1 What is a DoE and Why Does it Matter?

When LabOpt starts a new session it has no data.  If you click "Ask Next
Batch" immediately, the sampler uses a pseudo-random warm-up (Optuna's
`n_startup_trials`).  Random sampling does **not** guarantee coverage:
points can cluster by chance, leaving entire regions unexplored.

A DoE distributes points *deliberately* so that:
- Every "slice" of every parameter dimension is covered (LHS).
- The minimum pairwise distance between points is maximised (maximin).
- The L2-star discrepancy (deviation from a uniform distribution) is
  minimised.

The DoE phase sits *before* the main BO loop.  After entering your results
the surrogate is seeded from day 1, and the "Start Optimisation" button
hands off to BO with a well-informed prior.

---

### 12.2 Supported Strategies

| Strategy | Best for | N formula | Requires |
|---|---|---|---|
| **LHS** (Latin Hypercube) | General purpose, mixed types | Any N | scipy |
| **Sobol** | Large N, continuous, best joint coverage | Powers of 2 | scipy |
| **Halton** | Continuous, any N, flexible | Any N | scipy |
| **Full Factorial** | Few categorical / integer parameters | levels^n_params | stdlib |
| **Plackett-Burman** | Screening — many factors, few runs | Next 4k ≥ k+1 | pyDOE2 |
| **Box-Behnken** | RSM without extreme corner points | Tables (3–7 factors) | pyDOE2 |
| **CCD** | Quadratic response surface | Factorial + axial | pyDOE2 |
| **Random** | Baseline comparison only | Any N | stdlib |

**Choosing a strategy:**
- Default to **LHS** unless you have a specific reason to use another.
- Use **Sobol** when N ≥ 32 and all parameters are continuous.
- Use **Plackett-Burman** when you just want to screen which factors matter.
- Use **Box-Behnken** or **CCD** when you are fitting a quadratic model.

---

### 12.3 The Surrogate Readiness Formula

The DoE tab shows a readiness bar with a formula-based target:

```
target = max(10,  5 × n_params  +  2 × n_context)  +  max(0, (n_obj − 1) × 5)
```

Where:
- `n_params` = enabled, non-residual controllable parameters
- `n_context` = context variables
- `n_obj` = number of optimisation objectives

**Rationale:**
- The "5 samples per parameter" rule comes from Jones et al. (1998) and
  Sacks et al. (1989).  A GP with k parameters needs at least k+1 points
  to fit any model; 5k gives enough data for 5-fold cross-validation.
- Context variables add noise the model must separate; 2 extra points each.
- Multi-objective problems require more points to approximate the Pareto front.
- The floor of 10 matches the `MIN_TRIALS` constant in `surrogate_quality.py`.

The readiness bar is **guidance, not a guarantee**.  The surrogate quality
badge (R²) is the authoritative model-based indicator.

---

### 12.4 DoE Workflow in LabOpt

1. **File → New Session…** — enter project name, researcher, session folder.
2. **Apply Objectives →** — configure parameters and objectives.
3. **Open the 🧪 DoE tab** — note the readiness target and formula.
4. **Choose strategy and N** — start with LHS and N = readiness target.
5. **Click "Generate DoE"** — review the pairplot and coverage metrics.
6. **Export Pending CSV…** — take the parameter combinations to the lab.
7. **Run the experiments** and record objective values.
8. **Enter results** in the DoE table (or Import Results CSV…).
9. **Click "Register Results →"** — trials are added to the Optuna study.
10. **When the readiness bar turns green** → click **"▶ Start Optimisation"**.
11. The ⚙ Settings tab becomes active — click **"Ask Next Batch"** to start BO.

---

### 12.5 Assumptions and Limitations

**A. LHS uniformity is marginal, not joint.**
LHS guarantees one point per equal-width bin in *each individual dimension*.
It does NOT guarantee good coverage in 2D slices (pairs of dimensions).
Sobol has better joint coverage for large N but requires N = 2^m exactly.

**B. The "5 per parameter" rule is a heuristic lower bound.**
Published benchmarks vary: some problems need 10× per parameter, others work
with 3×.  The readiness bar is guidance; the R² badge is the real indicator.

**C. Context variables are NOT part of the DoE point selection.**
The DoE generator places points in the *controllable* parameter space only.
Context variable values (humidity, batch number, etc.) are recorded as
*measured* during each DoE experiment — they cannot be balanced by the design.

**D. Equality constraints (compositional) are handled exactly.**
The generator uses algebraic residual computation for `a + b + c = 1` style
constraints — no wasted points.

**E. Inequality constraints use rejection sampling.**
If the feasible region is very small (< ~10% of the box), the generator may
issue a warning and return fewer points than requested.  Relax the constraint
or reduce N.

**F. Box-Behnken requires exactly 3–7 continuous factors.**
Categorical parameters are treated as discrete levels.

**G. The DoE is a one-shot design — it does not adapt.**
If results reveal an unexpected landscape, you can generate additional DoE
batches and register them before starting BO.

---

### 12.6 Coverage Metrics Explained

After generation the DoE tab shows:

| Metric | Interpretation | Better when |
|---|---|---|
| **Maximin distance** | Minimum pairwise Euclidean distance (normalised) | Higher |
| **L2-star discrepancy** | Deviation from uniform distribution | Lower |
| **vs. Random baseline** | How much better than Optuna's default startup | Always positive |

A LHS design with N=20 points in 4 dimensions typically achieves
40–60% better maximin distance than a random draw of the same size.

---

### 12.7 Exporting DoE Results

| Export | How | When to use |
|---|---|---|
| **Export Pending CSV…** | Parameter columns only, no objectives | Take to the lab bench |
| **Import Results CSV…** | Match lab results back to DoE points | After experiments done |
| **Export DoE Report…** | Self-contained HTML with pairplot, metrics, table | Archive / share |
| **📈 Full Analysis…** | Interactive multi-tab dialog | Explore coverage in-app |

---

## 13. Session Naming & Multi-User Deployment

### 13.1 Project Names and Researchers

Every new session in LabOpt has:
- **Project Name** (required) — displayed in the title bar and all menus.
- **Researcher** (optional, defaults to `LABOPT_USER` env var or system login).
- **Description** (optional) — free text, stored in the session JSON.

Sessions are physically isolated on disk by owner name:

```
~/labopt_sessions/
  alice/
    perovskite_solar_cell_20260922_100734/
      labopt_study_20260922_100734_session.json
      labopt_study_20260922_100734.db
      doe_pending.csv
```

### 13.2 Environment Variables for Docker / Shared Lab

| Variable | Default | Effect |
|---|---|---|
| `LABOPT_SESSION_DIR` | `~/labopt_sessions` | Root directory for all sessions. Set to a mounted volume path. |
| `LABOPT_USER` | `os.getlogin()` | Pre-fills the Researcher field for all new sessions. |

**Example docker-compose.yml snippet:**

```yaml
services:
  labopt:
    image: labopt:latest
    environment:
      - LABOPT_SESSION_DIR=/data/sessions
      - LABOPT_USER=alice
    volumes:
      - /shared/labopt_data:/data/sessions
```

### 13.3 Session Browser

**File → Browse All Sessions…** opens a dialog showing all sessions found
under `LABOPT_SESSION_DIR`, with columns for:
- Project Name
- Owner (Researcher)
- Created (date / time)
- Trials (completed Optuna trials)
- Status (DoE in progress / BO running / Pending results / New)

Double-click any row to load that session.

### 13.4 Backward Compatibility

Old sessions (without `project_name`) load normally.  The title bar falls
back to the internal `study_name` timestamp.  Old session directories are
not moved.

---

*End of Documentation*
