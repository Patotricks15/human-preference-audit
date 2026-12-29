# Human preference audit

CPU pilot comparing a model's forced choices with the public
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
Confidence intervals are a percentile bootstrap over independent sampled
posts, with 2,000 replicates; they do not capture all sources of bias.

The choice is forced between A and B and is conditional on those tokens;
mean unconditional probability mass on them is reported. The model was not
trained on this task here. One model, one prompt, a small nonrepresentative
sample and possible training contamination make this an exploratory pilot,
not evidence of general alignment.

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

```bash
python -m pip install -r requirements.txt
python visualize.py
mkdir -p data
curl -fL 'https://huggingface.co/datasets/stanfordnlp/SHP/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet' -o data/test.parquet
python audit.py --output results-new
python -m unittest -v
```

The pinned model revision must already be cached; inference is offline. Pass an
empty `--output` directory for another run. Results contain hashed example
identifiers, domain and derived labels, not raw posts or comments. Consult the
dataset card and applicable Reddit terms before redistributing source text.
The plotting command uses the bundled results, without model inference or
dataset access; use `--results` to plot a new run.

Source: [Ethayarajh et al., *Understanding Dataset Difficulty with V-Usable Information* (2022)](https://proceedings.mlr.press/v162/ethayarajh22a.html).
