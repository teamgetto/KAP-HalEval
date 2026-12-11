# Evaluation policies

Run offline regression tests with Python 3.10 or newer:

```sh
python -m unittest -v test_regressions
```

These tests extract function definitions with `ast`, so importing the experiment
does not download models, generate summaries, or call paid APIs. Token-window
tests use a fake tokenizer/model to check coverage and limits without downloads.

The primary sentence-encoder comparison processes **all content tokens** in both
source and summary. Windows reserve each tokenizer's special-token budget within
`model.max_seq_length`; embeddings are pooled by window content-token count.
The sentence-aggregation experiment uses the same policy for each sentence.
This ensures that changes after character 512 remain visible to the encoder;
it does not guarantee that a pooled embedding will detect every change.

TF-IDF vocabulary and IDF use validation/calibration text only. Test text is
transformed with this frozen representation. Thresholds remain validation-only.

The LLM generation and detector source policy remains the first 1,500 characters;
detectors receive the full summary. BERTScore retains its model's input limit.
The explicit truncation and hierarchical ablations retain their own input
policies. Thus input coverage differs across methods; the encoder's full-input
results must not be described as using identical evidence to these baselines.
Previously generated scores must be regenerated after these fixes.

LLM detectors report successful-call coverage separately from the proportion of
examples accepted as grounded. A failed or unparseable verdict remains missing
after retries. Any missing verdict stops the comparison before its metrics and
paired significance tests, rather than publishing a random prediction or a
biased subset score. Fix the API issue and rerun the experiment.

Direction reversal deliberately matches only complete words, including `kar`
and `kâr`, with Unicode case-insensitive matching. Unsupported inflections fall
back to fabricated context. Composite errors require both numerical and
directional changes; otherwise the original summary is passed to that fallback.
