# Recognizing speech when speakers overlap

Does separating two voices help a recognizer recover the right words? I evaluated diarization on 99 recordings (12.26 hours), then compared recognition methods on a matched development set of 12 clips.

## Try it offline

From this folder in a fresh Python 3.11+ environment:

    python -m pip install -r requirements.txt
    python demo.py

The example counts overlap between distinct speakers in a synthetic timeline and compares the saved summary rows. It checks that adjacent turns and overlapping segments from a single speaker contribute zero overlap. It does not download audio or call an API.

```mermaid
flowchart LR
 A[Audio] --> B[Identify speaker turns]
 B --> C[Transcribe turns]
 B --> D[Separate overlapping regions]
 D --> E[Retranscribe changed segments]
 C --> F[Compare speaker transcripts]
 E --> F
```

## What changed

| Development pipeline | Pooled cpWER |
|---|---:|
| Community-1 + Saaras | 36.94% |
| DiariZen + Saaras | 40.72% |
| Selective SepFormer + Saaras | 36.61% |

Lower is better. Concatenated minimum-permutation word error rate matches speaker streams before scoring. All three rows exclude parenthesized text. Selective separation reduced pooled error by **0.33 percentage points**. Some clips got worse. On one Bengali clip the error fell from 22.82% to 18.79%, while another clip rose from 38.33% to 40.83%.

[Recognition results](results/results_summary.csv) · [Speaker evaluation](results/diarization_summary_99.csv)

## Explore the implementation

The [experiment pipeline](pipeline.py) retains research functions from the original notebook. Start with `overlap_seconds`, `run_saaras_merge_experiment` and `score_sepformer_subset`. The requirements cover the offline example. Full runs need the original segment annotations, a notebook runtime, speech models, FFmpeg and additional model-specific environments. Some setup helpers install dependencies. Sarvam functions use SARVAM_API_KEY and send audio to an external service. Review costs, permissions and individual model terms before use.

Raw recordings, transcripts, credentials and model weights are excluded. The development comparison is exploratory. Reference timestamp issues and the small sample limit generalization.

*Speech processing assignment · Tanish Kharbanda*
