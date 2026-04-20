# How to Run the Experiments
# DP Linear Regression – CS839 Project

## What you need

Just Python 3.8+. Install the required packages with one command:

    pip install numpy pandas matplotlib scipy

That's it. No datasets to download — all data is generated synthetically inside each script.

---

## The three scripts

| Script | What it produces | Run time (approx) |
|---|---|---|
| experiment1_main_table.py | results_main_table.csv | ~20–40 min |
| experiment2_clip_sensitivity.py | results_clip_sensitivity.csv + clip_sensitivity.png | ~10–20 min |
| experiment3_budget_split.py | results_budget_split.csv | ~5–10 min |

Run them in any order. Each one is independent.

---

## Step-by-step instructions

### Step 1 – Open a terminal

On Mac: open the Terminal app.
On Windows: open Command Prompt or PowerShell.

### Step 2 – Install packages (one time only)

    pip install numpy pandas matplotlib scipy

### Step 3 – Run the scripts

Put all three .py files in the same folder. Then run:

    python experiment1_main_table.py
    python experiment2_clip_sensitivity.py
    python experiment3_budget_split.py

Each script prints progress as it runs so you can see it's working.

### Step 4 – Give the results to Claude

After each script finishes, open the .csv file (e.g. in Excel or just copy-paste the contents)
and send it back. Claude will fill in the tables in the LaTeX paper for you.

Also send clip_sensitivity.png — that goes directly into the paper as Figure 1.

---

## What the scripts are doing (plain English)

**Experiment 1** generates fake regression data (random numbers from a Gaussian distribution)
at three different dataset sizes and runs four different algorithms on it.
It repeats each experiment 20 times to get stable averages.

**Experiment 2** takes one specific dataset size and asks: what happens to the model quality
as we change the clipping threshold from very small (0.01) to very large (100)?
It produces the U-shaped curve that goes in Figure 1 of the paper.

**Experiment 3** tests the AdaClip algorithm with different privacy budget splits.
Instead of spending all the privacy budget on training, AdaClip spends some of it
estimating a good clipping threshold. This experiment finds the best split.

---

## If something goes wrong

- "ModuleNotFoundError" → run `pip install numpy pandas matplotlib scipy` again
- Script seems frozen → it's just running. Experiment 1 does ~1800 training runs total.
  You should see progress printed every 5 trials.
- Numbers look weird (very large errors) → that's OK, just send them anyway.
  It might mean the noise level is high for that setting, which is itself a result.
