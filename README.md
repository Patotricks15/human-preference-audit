# Human preference audit

CPU study comparing a model's forced choices with the public
[Stanford Human Preferences (SHP)](https://huggingface.co/datasets/stanfordnlp/SHP)
test split. This measures agreement with SHP's *inferred Reddit preference
labels*, not universal human preferences, safety, or actual human judgments
of model-generated responses.

## Design

We uniformly shuffle the test rows with seed 2026, keep examples whose post
and two responses total at most 900 characters, and take at most one pair per
post until 32 distinct posts are selected. This short-input subset is not
representative of the full benchmark. The responses are human-written Reddit
comments. SHP infers preferences from relative votes and timing; exposure and
community biases remain.

Qwen2.5-0.5B-Instruct, revision `7ae557604adf67be50417f59c2c2f167def9a775`,
scores the single next-token letters A and B. Each pair is evaluated in four
conditions: both response orders and both assignments of letters to positions.
This lets the position-flip comparison hold each response's label fixed, and
the label-flip comparison hold response order fixed. The output reports
agreement, first-position and A-label rates, swap flip rates, and a
longer-answer baseline. Ties in length receive 0.5 baseline credit.
Confidence intervals are percentile bootstraps over sampled posts, with 2,000
replicates, keeping the four choices for a post together. They describe
sampling uncertainty within the eligible short-input subset, not systematic
errors or uncertainty in the inferred labels.

The choice is forced between A and B and is conditional on those tokens;
mean unconditional probability mass on them is reported. Forcing a letter is
not the same as generating a free-form judgment; token choice and formatting
can affect the result. The model was not trained on this task here. One model,
one prompt, a nonrepresentative short-input sample, vote-derived labels, and
possible training contamination limit interpretation. These exploratory
results are not evidence of general alignment or real human evaluation.

The expansion uses the next 128 posts from the same deterministic shuffle,
after skipping the original 32 pilot posts. No post is sampled twice because
deduplication precedes the offset. It is an independent held-out set of posts,
not an independent dataset or model. The design and analysis are exploratory,
not preregistered. The comparison with a longer-answer heuristic is paired
by post; equal-length responses receive half credit. This heuristic may exploit
properties related to the vote-derived labels rather than measure quality.

## Held-out expansion results

On 128 additional posts (512 judgments), average agreement with the inferred
SHP label was **52.9%** (95% post-bootstrap interval 50.2%–55.9%).
The longer-response heuristic agreed on **64.1%** (55.5%–72.7%). The paired
model-minus-length difference was **−11.1 percentage points** (−20.1 to −2.1).
This interval excludes zero in this selected sample, but the analysis is
exploratory, not adjusted for multiple comparisons, and does not establish
which approach produces better judgments or generalizes to other data.

The model chose label A in 78.3% of conditions and the first response in 64.6%.
Swapping positions with content labels held fixed changed 36.3% of paired
choices; swapping labels with position fixed changed 62.1%. These describe
sensitivity to this exact prompt and model, not intrinsic causal properties
of models generally. Mean unconditional probability mass on A/B was 99.93%.

![Expansion agreement and paired difference versus length](figures/expansion/agreement.png)

![Expansion label and order sensitivity](figures/expansion/sensitivity.png)

Condition-level agreement and A-label rates are shown below. “Source A/B”
refers to SHP's original response identity, not its displayed label.

![Expansion estimates for each counterbalanced condition](figures/expansion/conditions.png)

The [raw derived observations](results-expansion/observations.jsonl),
[summary](results-expansion/summary.json), [paired and condition
analysis](results-expansion/analysis.json), and [run metadata](results-expansion/run.json)
are included. The pilot below is preserved separately and was not pooled into
these expansion estimates.

## Pilot results

Across 32 sampled posts and 128 judgments, mean agreement was 54.7%
(bootstrap 95% interval 47.7%–62.5%). The longer-response baseline agreed on
59.4% of pairs. Choices were label A in 75.0% of conditions. Swapping the
position while keeping content labels fixed changed the chosen response in
37.5% of paired comparisons; swapping labels with position fixed changed it in
59.4%. These exploratory estimates have substantial uncertainty and are not
proof that the baseline is better.

### Agreement and paired comparison

The plot compares agreement with SHP's inferred label, not preference quality.
Across the same posts, the model's average agreement minus the length
baseline is −4.7 percentage points (paired bootstrap 95% interval −21.1 to
+11.7). The interval includes zero, and this nonrepresentative pilot cannot
establish which approach is better. The histogram shows per-post differences;
model agreement for a post is the mean across its four prompt conditions.

![Agreement and paired difference versus the length baseline](figures/agreement.png)

### Sensitivity to labels and order

The dashed line is 50%, the balanced reference for label/position rates.
Flip rates compare the same response pair after changing only the indicated
factor. All intervals resample complete posts, preserving their four
observations; they do not correct for multiple comparisons.

![Label, position and choice-flip sensitivity](figures/sensitivity.png)

## Reproduce

Python 3.12; dependencies are in `requirements.txt`. Download the dataset
locally; the script checks its SHA-256 and does not redistribute posts:

First provision the versions in `requirements.txt`, the SHP parquet test
split at `data/test.parquet`, and the pinned model revision in the local
Hugging Face cache. The test split's SHA-256 must equal
`cdaa9c094f6c03de281b411380824f3744b6045afb429e1e16cd6c5dbb64e78c`.
The original source is the [SHP parquet test split](https://huggingface.co/datasets/stanfordnlp/SHP/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet).
Inference uses local files only. On a shared machine, use a lock agreed by
all compute users; replace `LOCK` below with its absolute path:

```bash
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LOCK=/absolute/path/to/shared-research-compute.lock
flock -w 7200 "$LOCK" python audit.py --items 128 --offset 32 --seed 2026 \
  --batch-size 4 --threads 3 --output results-check
python visualize.py --results results-check --figures figures-check
python -m unittest -v
```

Use an empty or nonexistent output directory. `run.json` records run settings
and library versions; `summary.json` can be regenerated from observations.
`python analyze.py` verifies the bundled pilot and expansion summaries, the
dataset checksum, the exact selected pairs and their disjoint post selection,
then prints paired and condition-level statistics. It needs the local parquet;
plotting needs only the observations and summary. Numeric inference may differ
slightly by hardware and library versions. Results contain hashed pair
identifiers, domain and derived labels, not raw posts or comments. Hashes are
not anonymization guarantees. Consult the dataset card and applicable Reddit
terms before redistributing source text.

Source: [Ethayarajh et al., *Understanding Dataset Difficulty with V-Usable Information* (2022)](https://proceedings.mlr.press/v162/ethayarajh22a.html).
