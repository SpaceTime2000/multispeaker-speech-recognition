from __future__ import annotations
import json, re, shutil, subprocess, time, sys, os, math
from pathlib import Path
import numpy as np
import pandas as pd
try:
    import soundfile as sf
except ImportError:
    sf = None  # Only required when reading or writing audio.



import json, re, shutil, subprocess, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Mapping, NamedTuple

import numpy as np, pandas as pd
from tqdm.auto import tqdm

@dataclass(frozen=True)
class Config:
    root: Path
    sr: int = 16_000
    max_workers: int = 3        # keep low, YouTube rate-limits
    retries: int = 3
    duration_tol: float = 0.25  # s, allowed |actual - expected| for an extracted clip
    boundary_tol: float = 0.05  # s, allowed diar-vs-asr boundary mismatch in GT

    @property
    def data_dir(self): return self.root / "data"
    @property
    def audio_dir(self): return self.root / "audio"
    @property
    def csv_path(self): return self.root / "youtube_segments_final.csv"
    @property
    def gt_path(self): return self.data_dir / "ground_truth.json"
    @property
    def log_path(self): return self.data_dir / "extraction_log.csv"
    @property
    def cookies_path(self):
        p = self.data_dir / "cookies.txt"
        return p if p.exists() else None
    def clip_wav(self, clip_id): return self.audio_dir / f"{clip_id}.wav"
    def make_dirs(self):
        for d in (self.data_dir, self.audio_dir):
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def auto(cls, subdir="."):
        return cls(root=Path.cwd() / subdir)

def _fmt(x):
    x = float(x)
    return str(int(x)) if x.is_integer() else str(x)

def make_clip_id(video_id, start, end):
    return f"{video_id}_{_fmt(start)}_{_fmt(end)}"

@dataclass(frozen=True)
class Turn:
    speaker: str
    start: float          # seconds, relative to clip start
    end: float
    text: str = ""
    @property
    def duration(self): return self.end - self.start

@dataclass
class Clip:
    clip_id: str
    video_id: str
    url: str
    start_sec: float
    end_sec: float
    turns: list = field(default_factory=list)   # ground truth: eval only, never a pipeline input
    @property
    def duration(self): return self.end_sec - self.start_sec
    @property
    def speakers(self): return {t.speaker for t in self.turns}
    def to_dict(self): return asdict(self)
    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["turns"] = [Turn(**t) for t in d.get("turns", [])]
        return cls(**d)

# diarization_segments: "Speaker A [s-e] | Speaker B [s-e] | ..."
# asr_segments:         "[s-e] text | [s-e] text | ..."
# Regex, not split("|"), so a literal "|" inside a transcript can't break a turn.
_NUM = r"-?\d+(?:\.\d+)?"
_DIAR_RE = re.compile(rf"([^\[\]|]+?)\s*\[\s*({_NUM})\s*-\s*({_NUM})\s*\]")
_ASR_RE = re.compile(
    rf"\[\s*({_NUM})\s*-\s*({_NUM})\s*\]\s*(.*?)(?=\s*\|\s*\[\s*{_NUM}\s*-\s*{_NUM}\s*\]|\s*$)",
    re.DOTALL)

class DiarEntry(NamedTuple):
    speaker: str; start: float; end: float

class AsrEntry(NamedTuple):
    start: float; end: float; text: str

@dataclass
class ParsedRow:
    diar: list
    asr: list

def parse_diar(s):
    return [DiarEntry(m.group(1).strip(), float(m.group(2)), float(m.group(3)))
            for m in _DIAR_RE.finditer(str(s))]

def parse_asr(s):
    return [AsrEntry(float(m.group(1)), float(m.group(2)), m.group(3).strip())
            for m in _ASR_RE.finditer(str(s))]

def parse_row(row: Mapping) -> ParsedRow:
    return ParsedRow(parse_diar(row["diarization_segments"]), parse_asr(row["asr_segments"]))

def build_clip(row: Mapping, parsed: ParsedRow) -> Clip:
    """Join speaker to text by index; missing text (count mismatch) becomes ''."""
    turns = [Turn(d.speaker, d.start, d.end, parsed.asr[i].text if i < len(parsed.asr) else "")
             for i, d in enumerate(parsed.diar)]
    s, e = float(row["start_sec"]), float(row["end_sec"])
    return Clip(make_clip_id(row["video_id"], s, e), row["video_id"], row["youtube_link"], s, e, turns)

def wav_info(path):
    try:
        return sf.info(str(path))
    except Exception:
        return None

def wav_duration(path):
    info = wav_info(path)
    return info.duration if info else None

def wav_duration_if_valid(path, sr, expected, tol):
    """Duration if file exists, is mono at sr, and has the right length; else None."""
    if not Path(path).exists():
        return None
    info = wav_info(path)
    if info is None or info.samplerate != sr or info.channels != 1:
        return None
    return info.duration if abs(info.duration - expected) <= tol else None

def validate_parsed(parsed: ParsedRow, clip_duration: float, tol: float = 0.05):
    """Human-readable GT issues; empty list = clean."""
    issues, diar, asr = [], parsed.diar, parsed.asr
    if not diar:
        issues.append("no diarization turns parsed")
    if len(diar) != len(asr):
        issues.append(f"n_diar={len(diar)} != n_asr={len(asr)}")
    else:
        for i, (d, a) in enumerate(zip(diar, asr)):
            if abs(d.start - a.start) > tol or abs(d.end - a.end) > tol:
                issues.append(f"turn {i}: diar [{d.start}-{d.end}] vs asr [{a.start}-{a.end}] differ")
                break
    for i, d in enumerate(diar):
        if d.end <= d.start:
            issues.append(f"turn {i} ({d.speaker}): end<=start"); break
        if d.start < -tol or d.end > clip_duration + tol:
            issues.append(f"turn {i} ({d.speaker}): [{d.start}-{d.end}] outside clip {clip_duration:.2f}s"); break
    if any(not a.text.strip() for a in asr):
        issues.append("empty transcript text in some turn")
    return issues

def overlap_seconds(turns):
    """Seconds with >=2 distinct speakers active. Adjacent turns and self-overlap don't count."""
    turns = list(turns)
    events = sorted([(t.start, +1, t.speaker) for t in turns] +
                    [(t.end, -1, t.speaker) for t in turns], key=lambda e: (e[0], e[1]))
    active, last, total = Counter(), 0.0, 0.0
    for time_, delta, spk in events:
        if sum(1 for c in active.values() if c > 0) >= 2:
            total += time_ - last
        active[spk] += delta
        last = time_
    return total

def clip_stats(clips):
    rows = {}
    for c in clips:
        ov = overlap_seconds(c.turns)
        rows[c.clip_id] = {"dur": c.duration, "n_turns": len(c.turns), "n_spk": len(c.speakers),
                           "overlap_s": ov, "overlap_frac": ov / c.duration if c.duration else 0.0}
    return pd.DataFrame(rows).T

def gt_exceeds_audio(clips, cfg, tol=0.25):
    bad = []
    for c in clips:
        dur = wav_duration(cfg.clip_wav(c.clip_id))
        last_end = max((t.end for t in c.turns), default=0.0)
        if dur is not None and last_end > dur + tol:
            bad.append((c.clip_id, round(last_end, 2), round(dur, 2)))
    return bad


def ensure_csv(cfg):
    if not cfg.csv_path.exists():
        raise FileNotFoundError(cfg.csv_path)
    return cfg.csv_path

def load_rows(csv_path):
    return pd.read_csv(csv_path).to_dict("records")

def build_dataset(rows, boundary_tol=0.05):
    clips, issues, seen = [], {}, set()
    for row in rows:
        parsed = parse_row(row)
        clip = build_clip(row, parsed)
        if clip.clip_id in seen:
            raise ValueError(f"duplicate clip id {clip.clip_id}")
        seen.add(clip.clip_id)
        problems = validate_parsed(parsed, clip.duration, boundary_tol)
        if problems:
            issues[clip.clip_id] = problems
        clips.append(clip)
    return clips, issues

def save_clips(clips, path):
    Path(path).write_text(json.dumps({c.clip_id: c.to_dict() for c in clips},
                                     ensure_ascii=False, indent=1), encoding="utf-8")

def load_clips(path):
    return [Clip.from_dict(d) for d in json.loads(Path(path).read_text(encoding="utf-8")).values()]

def build_ytdlp_cmd(url, start, end, out_template, cookies=None):
    cmd = ["yt-dlp", "-q", "--no-warnings"]
    if cookies:
        cmd += ["--cookies", str(cookies)]
    # --force-keyframes-at-cuts: sample-accurate cut. Without it every timestamp shifts and DER inflates.
    return cmd + ["-f", "bestaudio/best", "--download-sections", f"*{start}-{end}",
                  "--force-keyframes-at-cuts", "-o", out_template, url]

def build_ffmpeg_cmd(src, dst, sr):
    return ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
            "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(dst)]

def extract_clip(clip, cfg, run=subprocess.run, sleep=time.sleep):
    """-> dict(clip_id, status in {ok, check, failed}, note, duration)"""
    out, expected = cfg.clip_wav(clip.clip_id), clip.duration
    cached = wav_duration_if_valid(out, cfg.sr, expected, cfg.duration_tol)
    if cached is not None:
        return dict(clip_id=clip.clip_id, status="ok", note="cached", duration=cached)
    out.unlink(missing_ok=True)

    tmp = cfg.audio_dir / f"_tmp_{clip.clip_id}"
    tmp.mkdir(parents=True, exist_ok=True)
    last_err = ""
    try:
        for attempt in range(1, cfg.retries + 1):
            r = run(build_ytdlp_cmd(clip.url, clip.start_sec, clip.end_sec,
                                    str(tmp / "raw.%(ext)s"), cfg.cookies_path),
                    capture_output=True, text=True)
            raws = list(tmp.glob("raw.*"))
            if r.returncode == 0 and raws:
                wav = tmp / "clip.wav"
                f = run(build_ffmpeg_cmd(raws[0], wav, cfg.sr), capture_output=True, text=True)
                if f.returncode == 0 and wav.exists():
                    dur = wav_duration(wav)
                    shutil.move(str(wav), out)
                    bad = dur is None or abs(dur - expected) > cfg.duration_tol
                    return dict(clip_id=clip.clip_id, status="check" if bad else "ok",
                                note=f"duration {dur} vs expected {expected:.2f}" if bad else "",
                                duration=dur if dur is not None else np.nan)
                last_err = (f.stderr or "")[-300:]
            else:
                last_err = (r.stderr or "")[-300:]
            for p in tmp.glob("*"):
                p.unlink()
            sleep(2 * attempt)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(clip_id=clip.clip_id, status="failed", note=last_err.strip().replace("\n", " "), duration=np.nan)

def extract_all(clips, cfg):
    results = []
    with ThreadPoolExecutor(cfg.max_workers) as ex:
        futs = [ex.submit(extract_clip, c, cfg) for c in clips]
        for f in tqdm(as_completed(futs), total=len(futs)):
            results.append(f.result())
    return sorted(results, key=lambda r: r["clip_id"])

def run_diarization_pilot():
    pilot_id = min(available_ids, key=lambda cid: sf.info(str(AUDIO_DIR / f'{cid}.wav')).duration)
    audio, sr = sf.read(str(AUDIO_DIR / f'{pilot_id}.wav'), dtype='float32', always_2d=True)
    assert sr == 16000 and audio.shape[1] == 1
    started = time.perf_counter()
    prediction = diar_pipeline({'waveform': torch.from_numpy(audio.T.copy()), 'sample_rate': sr})
    elapsed = time.perf_counter() - started
    turns = [{'speaker': str(speaker), 'start': float(segment.start), 'end': float(segment.end)} for segment, _, speaker in prediction.speaker_diarization.itertracks(yield_label=True)]
    payload = {'clip_id': pilot_id, 'model': 'pyannote/speaker-diarization-community-1', 'runtime_s': elapsed, 'turns': turns}
    output_path = RESULTS_DIR / f'{pilot_id}.community1.json'
    output_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    fs.makedirs('Sarvam_Assignment/results/community1', exist_ok=True)
    fs.put(str(output_path), f'Sarvam_Assignment/results/community1/{output_path.name}')
    print('Clip:', pilot_id)
    print(f'Audio: {len(audio) / sr:.1f}s | Inference: {elapsed:.1f}s')
    print('Predicted speakers:', len({t['speaker'] for t in turns}))
    print('Saved locally and to Drive')
    print('First turns:', turns[:5])

def evaluate_diarization(clip_id):
    duration = sf.info(str(AUDIO_DIR / f'{clip_id}.wav')).duration
    reference_turns = ground_truth[clip_id]['turns']
    prediction_path = RESULTS_DIR / f'{clip_id}.community1.json'
    predicted_turns = json.loads(prediction_path.read_text(encoding='utf-8'))['turns']

    def make_annotation(turns, strict=False):
        annotation = Annotation(uri=clip_id)
        invalid = 0
        for index, turn in enumerate(turns):
            start, end = (float(turn['start']), float(turn['end']))
            if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
                if strict:
                    raise ValueError(f'Invalid prediction: {turn}')
                invalid += 1
                continue
            start, end = (max(0.0, start), min(duration, end))
            if end > start:
                annotation[Segment(start, end), index] = turn['speaker']
        return (annotation.support(), invalid)
    reference, omitted = make_annotation(reference_turns)
    hypothesis, _ = make_annotation(predicted_turns, strict=True)
    uem = Timeline([Segment(0, duration)])
    der = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    jer = JaccardErrorRate(collar=0.0, skip_overlap=False)
    identity_der = DiarizationErrorRate(collar=0.0, skip_overlap=False)(reference, reference, uem=uem)
    identity_jer = JaccardErrorRate(collar=0.0, skip_overlap=False)(reference, reference, uem=uem)
    assert abs(identity_der) < 1e-10
    assert abs(identity_jer) < 1e-10
    details = der(reference, hypothesis, uem=uem, detailed=True)
    jer_value = jer(reference, hypothesis, uem=uem)
    print('Clip:', clip_id)
    print(f"DER: {100 * details['diarization error rate']:.2f}%")
    print(f'JER: {100 * jer_value:.2f}%')
    print('Speakers — reference:', len(reference.labels()), '| predicted:', len(hypothesis.labels()))
    print('Speaker-count correct:', len(reference.labels()) == len(hypothesis.labels()))
    print('DER components, in speaker-seconds:')
    for key in ('missed detection', 'false alarm', 'confusion', 'total'):
        print(f'  {key}: {details[key]:.3f}')
    print('Invalid reference turns omitted:', omitted)

def run_community1_batch():
    import traceback
    from importlib.metadata import version
    remote_dir = 'Sarvam_Assignment/results/community1'
    fs.makedirs(remote_dir, exist_ok=True)
    completed, failed = (0, [])
    environment = {name: version(name) for name in ('torch', 'torchaudio', 'pyannote.audio')}
    for index, clip_id in enumerate(available_ids, 1):
        output_path = RESULTS_DIR / f'{clip_id}.community1.json'
        remote_path = f'{remote_dir}/{output_path.name}'
        try:
            if not output_path.exists() and fs.exists(remote_path):
                fs.get(remote_path, str(output_path))
            if output_path.exists():
                cached = json.loads(output_path.read_text(encoding='utf-8'))
                if cached.get('clip_id') != clip_id or cached.get('model') != 'pyannote/speaker-diarization-community-1' or (not isinstance(cached.get('turns'), list)):
                    raise ValueError('Unexpected cached prediction format')
                fs.put(str(output_path), remote_path)
                completed += 1
                print(f'[{index}/99] cached: {clip_id}', flush=True)
                continue
            audio, sr = sf.read(str(AUDIO_DIR / f'{clip_id}.wav'), dtype='float32', always_2d=True)
            if sr != 16000 or audio.shape[1] != 1:
                raise ValueError(f'Expected 16 kHz mono, got {sr}, {audio.shape}')
            started = time.perf_counter()
            with torch.inference_mode():
                prediction = diar_pipeline({'waveform': torch.from_numpy(audio.T.copy()), 'sample_rate': sr})
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started

            def serialize(annotation):
                turns = []
                for segment, _, speaker in annotation.itertracks(yield_label=True):
                    start, end = (float(segment.start), float(segment.end))
                    if not (math.isfinite(start) and math.isfinite(end) and (end > start)):
                        raise ValueError('Invalid predicted interval')
                    turns.append({'speaker': str(speaker), 'start': start, 'end': end})
                return turns
            payload = {'clip_id': clip_id, 'model': 'pyannote/speaker-diarization-community-1', 'environment': environment, 'runtime_s': elapsed, 'audio_duration_s': len(audio) / sr, 'turns': serialize(prediction.speaker_diarization), 'exclusive_turns': serialize(prediction.exclusive_speaker_diarization)}
            temporary = output_path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
            temporary.replace(output_path)
            fs.put(str(output_path), remote_path)
            completed += 1
            print(f"[{index}/99] {clip_id}: {elapsed:.1f}s, {len({t['speaker'] for t in payload['turns']})} speakers; saved to Drive", flush=True)
        except Exception:
            failure = {'clip_id': clip_id, 'error': traceback.format_exc()}
            failed.append(failure)
            print(f"[{index}/99] FAILED: {clip_id}\n{failure['error']}", flush=True)
    failure_path = RESULTS_DIR / 'community1_failures.json'
    failure_path.write_text(json.dumps(failed, indent=2), encoding='utf-8')
    fs.put(str(failure_path), f'{remote_dir}/{failure_path.name}')
    print(f'\nCompleted and synced: {completed}/99')
    print(f'Failures: {len(failed)}')

def score_community1_batch():
    import pandas as pd
    der_metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    jer_metric = JaccardErrorRate(collar=0.0, skip_overlap=False)
    rows = []

    def annotation_from(turns, clip_id, duration, strict=False):
        ann = Annotation(uri=clip_id)
        invalid = outside = straddling = 0
        for index, turn in enumerate(turns):
            start, end = (float(turn['start']), float(turn['end']))
            if not math.isfinite(start) or not math.isfinite(end) or end <= start:
                if strict:
                    raise ValueError(f'{clip_id}: invalid prediction {turn}')
                invalid += 1
                continue
            if end <= 0 or start >= duration:
                outside += 1
            elif start < 0 or end > duration:
                straddling += 1
            start, end = (max(0.0, start), min(duration, end))
            if end > start:
                ann[Segment(start, end), index] = turn['speaker']
        return (ann.support(), invalid, outside, straddling)
    for clip_id in available_ids:
        duration = sf.info(str(AUDIO_DIR / f'{clip_id}.wav')).duration
        reference_turns = ground_truth[clip_id]['turns']
        payload = json.loads((RESULTS_DIR / f'{clip_id}.community1.json').read_text(encoding='utf-8'))
        ref, invalid, outside, straddling = annotation_from(reference_turns, clip_id, duration)
        hyp, _, _, _ = annotation_from(payload['turns'], clip_id, duration, strict=True)
        uem = Timeline([Segment(0, duration)])
        details = der_metric(ref, hyp, uem=uem, detailed=True)
        jer = jer_metric(ref, hyp, uem=uem)
        ref_count, hyp_count = (len(ref.labels()), len(hyp.labels()))
        rows.append({'clip_id': clip_id, 'model': 'community1', 'audio_s': duration, 'DER_pct': 100 * details['diarization error rate'], 'JER_pct': 100 * jer, 'reference_speakers': ref_count, 'predicted_speakers': hyp_count, 'speaker_count_correct': ref_count == hyp_count, 'speaker_count_abs_error': abs(ref_count - hyp_count), 'missed_s': details['missed detection'], 'false_alarm_s': details['false alarm'], 'confusion_s': details['confusion'], 'reference_speaker_s': details['total'], 'invalid_reference_turns': invalid, 'fully_outside_reference_turns': outside, 'boundary_crossing_reference_turns': straddling, 'known_reference_issue': invalid > 0 or clip_id == 'Cku_X_SL7qU_60_660', 'inference_s': payload.get('runtime_s')})
    table = pd.DataFrame(rows)
    summary = {'clips': len(table), 'pooled_DER_pct': 100 * abs(der_metric), 'speaker_weighted_JER_pct': 100 * abs(jer_metric), 'macro_DER_pct': float(table.DER_pct.mean()), 'macro_JER_pct': float(table.JER_pct.mean()), 'speaker_count_accuracy_pct': float(100 * table.speaker_count_correct.mean()), 'speaker_count_MAE': float(table.speaker_count_abs_error.mean()), 'collar_s': 0.0, 'skip_overlap': False, 'reference_policy': 'Crop to audio; omit malformed intervals; retain and flag affected clips'}
    csv_path = RESULTS_DIR / 'community1_diarization_scores.csv'
    summary_path = RESULTS_DIR / 'community1_diarization_summary.json'
    table.to_csv(csv_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    for path in (csv_path, summary_path):
        fs.put(str(path), f'Sarvam_Assignment/results/community1/{path.name}')
    print(json.dumps(summary, indent=2))
    print('\nWorst 10 clips by DER:')
    print(table.nlargest(10, 'DER_pct')[['clip_id', 'DER_pct', 'JER_pct', 'reference_speakers', 'predicted_speakers', 'known_reference_issue']].to_string(index=False))
    print('\nScores saved locally and to Drive.')

def inspect_community1_errors():
    import pandas as pd
    scores = pd.read_csv(RESULTS_DIR / 'community1_diarization_scores.csv')
    total = scores.reference_speaker_s.sum()
    print('Contributions to pooled DER:')
    for column, label in (('missed_s', 'Missed speech'), ('false_alarm_s', 'False alarm'), ('confusion_s', 'Speaker confusion')):
        print(f'  {label}: {100 * scores[column].sum() / total:.2f}%')
    difference = scores.predicted_speakers - scores.reference_speakers
    print('\nSpeaker count:')
    print('  Undercounted:', int((difference < 0).sum()))
    print('  Correct:', int((difference == 0).sum()))
    print('  Overcounted:', int((difference > 0).sum()))
    worst = scores.nlargest(10, 'DER_pct').copy()
    for column in ('missed_s', 'false_alarm_s', 'confusion_s'):
        worst[column.replace('_s', '_pct')] = 100 * worst[column] / worst.reference_speaker_s
    print('\nWorst clips: DER component percentages')
    print(worst[['clip_id', 'DER_pct', 'missed_pct', 'false_alarm_pct', 'confusion_pct', 'boundary_crossing_reference_turns', 'fully_outside_reference_turns']].round(2).to_string(index=False))

def inspect_bad_clip(clip_id='Kdi-ECuOaKg_2_78', start=0, end=25):
    from IPython.display import Audio, display
    audio, sr = sf.read(str(AUDIO_DIR / f'{clip_id}.wav'), start=round(start * 16000), stop=round(end * 16000), dtype='float32')
    print(f'{clip_id}: {start}–{end} seconds')
    display(Audio(audio, rate=sr))
    print('\nREFERENCE:')
    for turn in ground_truth[clip_id]['turns']:
        if turn['end'] > start and turn['start'] < end:
            print(f"{turn['speaker']} [{turn['start']:.2f}–{turn['end']:.2f}] {turn.get('text', '')}")
    payload = json.loads((RESULTS_DIR / f'{clip_id}.community1.json').read_text(encoding='utf-8'))
    print('\nPREDICTION:')
    for turn in payload['turns']:
        if turn['end'] > start and turn['start'] < end:
            print(f"{turn['speaker']} [{turn['start']:.2f}–{turn['end']:.2f}]")

def install_whisper_dependencies():
    result = subprocess.run([sys.executable, '-m', 'pip', 'install', 'faster-whisper', 'meeteval', 'jiwer'], capture_output=True, text=True)
    print(result.stdout[-4000:])
    if result.returncode:
        print(result.stderr[-6000:])
        raise RuntimeError('ASR dependency installation failed')

def install_whisper_cuda_libraries():
    result = subprocess.run([sys.executable, '-m', 'pip', 'install', 'nvidia-cublas-cu12', 'nvidia-cudnn-cu12>=9,<10'], capture_output=True, text=True)
    print(result.stdout[-3000:])
    if result.returncode:
        print(result.stderr[-5000:])
        raise RuntimeError('CUDA library installation failed')

def load_whisper_cuda_libraries():
    import ctypes
    from importlib.metadata import distribution
    libraries = [('nvidia-cublas-cu12', 'libcublasLt.so.12'), ('nvidia-cublas-cu12', 'libcublas.so.12'), ('nvidia-cudnn-cu12', 'libcudnn.so.9')]
    handles = []
    for package, filename in libraries:
        dist = distribution(package)
        matches = [entry for entry in dist.files if entry.name == filename]
        if not matches:
            raise FileNotFoundError(f'{filename} not found in {package}')
        path = dist.locate_file(matches[0])
        handles.append(ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL))
        print('Loaded:', filename)
    return handles

def run_whisper_turn_pilot():
    clip_id = 'T3I2T-cfhG4_160_210'
    output_path = RESULTS_DIR / f'{clip_id}.community1.whisper.json'
    remote_dir = 'Sarvam_Assignment/results/community1_whisper'
    fs.makedirs(remote_dir, exist_ok=True)
    if output_path.exists():
        fs.put(str(output_path), f'{remote_dir}/{output_path.name}')
        print('Pilot already cached and synced:', output_path.name)
        return
    diarization = json.loads((RESULTS_DIR / f'{clip_id}.community1.json').read_text(encoding='utf-8'))
    audio, sr = sf.read(str(AUDIO_DIR / f'{clip_id}.wav'), dtype='float32')
    assert sr == 16000 and audio.ndim == 1
    results = []
    started = time.perf_counter()
    for index, turn in enumerate(diarization['turns']):
        start = max(0.0, float(turn['start']))
        end = min(len(audio) / sr, float(turn['end']))
        first = round(start * sr)
        last = round(end * sr)
        if last <= first:
            continue
        segments, info = whisper_model.transcribe(audio[first:last], task='transcribe', language=None, beam_size=5, temperature=0.0, vad_filter=False, condition_on_previous_text=False)
        text = ' '.join((segment.text.strip() for segment in segments)).strip()
        results.append({'turn_index': index, 'speaker': turn['speaker'], 'start': start, 'end': end, 'text': text, 'detected_language': info.language, 'language_probability': float(info.language_probability)})
        print(f"{turn['speaker']} [{start:.2f}–{end:.2f}]: {text}", flush=True)
    payload = {'clip_id': clip_id, 'diarization_model': 'community1', 'asr_model': 'faster-whisper/large-v3', 'strategy': 'ASR independently on overlapping predicted turns', 'settings': {'beam_size': 5, 'temperature': 0.0, 'vad_filter': False, 'condition_on_previous_text': False, 'language': 'auto_per_turn'}, 'runtime_s': time.perf_counter() - started, 'turns': results}
    temporary = output_path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(output_path)
    fs.put(str(output_path), f'{remote_dir}/{output_path.name}')
    print(f"\nRuntime: {payload['runtime_s']:.1f}s")
    print('Saved locally and to Drive.')

def inspect_whisper_pilot_languages():
    payload = json.loads((RESULTS_DIR / 'T3I2T-cfhG4_160_210.community1.whisper.json').read_text(encoding='utf-8'))
    for turn in payload['turns']:
        print(f"{turn['start']:.2f}–{turn['end']:.2f}s | language={turn['detected_language']} | probability={turn['language_probability']:.3f}")

def score_whisper_pilot():
    import re
    import unicodedata
    from collections import defaultdict
    from meeteval.wer.wer.cp import cp_word_error_rate
    clip_id = 'T3I2T-cfhG4_160_210'
    payload = json.loads((RESULTS_DIR / f'{clip_id}.community1.whisper.json').read_text(encoding='utf-8'))

    def normalize(text, remove_parentheses=False):
        text = unicodedata.normalize('NFC', text).casefold()
        text = re.sub('<\\s*(?:noise|unintelligible)\\s*>', ' ', text, flags=re.IGNORECASE)
        if remove_parentheses:
            text = re.sub('\\([^()]*\\)', ' ', text)
        text = ''.join((' ' if unicodedata.category(char).startswith('P') else char for char in text))
        return ' '.join(text.split())

    def speaker_streams(turns, remove_parentheses):
        streams = defaultdict(list)
        for turn in sorted(turns, key=lambda t: (t['start'], t['end'])):
            text = normalize(turn.get('text', ''), remove_parentheses)
            if text:
                streams[turn['speaker']].append(text)
        return {speaker: ' '.join(parts) for speaker, parts in streams.items()}
    assert cp_word_error_rate({'A': 'one two', 'B': 'three'}, {'X': 'three', 'Y': 'one two'}).errors == 0
    assert cp_word_error_rate({'A': 'one two'}, {'X': 'one'}).deletions == 1
    results = []
    for policy, remove_parentheses in (('literal', False), ('without_parenthesized_text', True)):
        reference = speaker_streams(ground_truth[clip_id]['turns'], remove_parentheses)
        hypothesis = speaker_streams(payload['turns'], remove_parentheses)
        score = cp_word_error_rate(reference, hypothesis)
        row = {'clip_id': clip_id, 'normalization': policy, 'cpWER_pct': 100 * score.error_rate, 'reference_words': score.length, 'substitutions': score.substitutions, 'deletions': score.deletions, 'insertions': score.insertions}
        results.append(row)
        print(json.dumps(row, indent=2))
    output = RESULTS_DIR / f'{clip_id}.whisper_cpwer_pilot.json'
    output.write_text(json.dumps(results, indent=2), encoding='utf-8')
    fs.put(str(output), f'Sarvam_Assignment/results/community1_whisper/{output.name}')
    print('\nScores saved locally and to Drive.')

def inspect_pilot_reference_and_prediction():
    clip_id = 'T3I2T-cfhG4_160_210'
    print('REFERENCE — supplied labels and text:')
    for turn in sorted(ground_truth[clip_id]['turns'], key=lambda t: (t['start'], t['end'])):
        print(f"{turn['speaker']} [{turn['start']:.2f}–{turn['end']:.2f}]\n{turn.get('text', '')}\n")
    payload = json.loads((RESULTS_DIR / f'{clip_id}.community1.whisper.json').read_text(encoding='utf-8'))
    print('\nWHISPER — predicted turns and text:')
    for turn in payload['turns']:
        print(f"{turn['speaker']} [{turn['start']:.2f}–{turn['end']:.2f}]\n{turn['text']}\n")

def run_whisper_marathi_diagnostic():
    clip_id = 'T3I2T-cfhG4_160_210'
    output_path = RESULTS_DIR / f'{clip_id}.community1.whisper_mr.json'
    remote_dir = 'Sarvam_Assignment/results/community1_whisper'
    fs.makedirs(remote_dir, exist_ok=True)
    if output_path.exists():
        payload = json.loads(output_path.read_text(encoding='utf-8'))
    else:
        diarization = json.loads((RESULTS_DIR / f'{clip_id}.community1.json').read_text(encoding='utf-8'))
        audio, sr = sf.read(str(AUDIO_DIR / f'{clip_id}.wav'), dtype='float32')
        assert sr == 16000 and audio.ndim == 1
        turns = []
        started = time.perf_counter()
        for index, turn in enumerate(diarization['turns']):
            start = max(0.0, float(turn['start']))
            end = min(len(audio) / sr, float(turn['end']))
            first, last = (round(start * sr), round(end * sr))
            if last <= first:
                continue
            segments, info = whisper_model.transcribe(audio[first:last], task='transcribe', language='mr', beam_size=5, temperature=0.0, vad_filter=False, condition_on_previous_text=False)
            text = ' '.join((segment.text.strip() for segment in segments)).strip()
            turns.append({'turn_index': index, 'speaker': turn['speaker'], 'start': start, 'end': end, 'text': text})
        payload = {'clip_id': clip_id, 'diarization_model': 'community1', 'asr_model': 'faster-whisper/large-v3', 'experiment': 'forced_marathi_diagnostic', 'settings': {'language': 'mr', 'beam_size': 5, 'temperature': 0.0, 'vad_filter': False, 'condition_on_previous_text': False}, 'runtime_s': time.perf_counter() - started, 'turns': turns}
        temporary = output_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(output_path)
    fs.put(str(output_path), f'{remote_dir}/{output_path.name}')
    for turn in payload['turns']:
        print(f"{turn['speaker']} [{turn['start']:.2f}–{turn['end']:.2f}]: {turn['text']}")
    print(f"\nRuntime: {payload['runtime_s']:.1f}s")
    print('Saved separately; original baseline preserved.')

def run_sarvam_pilot():
    import io
    import requests
    clip_id = 'T3I2T-cfhG4_160_210'
    remote_dir = 'Sarvam_Assignment/results/community1_sarvam'
    fs.makedirs(remote_dir, exist_ok=True)
    output_path = RESULTS_DIR / f'{clip_id}.community1.sarvam.json'
    remote_path = f'{remote_dir}/{output_path.name}'
    if not output_path.exists() and fs.exists(remote_path):
        fs.get(remote_path, str(output_path))
    if output_path.exists():
        payload = json.loads(output_path.read_text(encoding='utf-8'))
    else:
        payload = {'clip_id': clip_id, 'diarization_model': 'community1', 'asr_model': 'saaras:v4', 'settings': {'mode': 'transcribe', 'language_code': 'unknown'}, 'turns': []}
    diarization = json.loads((RESULTS_DIR / f'{clip_id}.community1.json').read_text(encoding='utf-8'))
    audio, sr = sf.read(str(AUDIO_DIR / f'{clip_id}.wav'), dtype='float32')
    assert sr == 16000 and audio.ndim == 1
    completed = {t['turn_index'] for t in payload['turns']}
    for index, turn in enumerate(diarization['turns']):
        if index not in completed:
            start = max(0.0, float(turn['start']))
            end = min(len(audio) / sr, float(turn['end']))
            if end <= start:
                raise ValueError('Invalid predicted turn')
            if end - start >= 30:
                raise ValueError('Long turn needs splitting before REST ASR')
            wav_buffer = io.BytesIO()
            sf.write(wav_buffer, audio[round(start * sr):round(end * sr)], sr, format='WAV', subtype='PCM_16')
            wav_buffer.seek(0)
            response = requests.post('https://api.sarvam.ai/speech-to-text', headers={'api-subscription-key': os.environ['SARVAM_API_KEY']}, data={'model': 'saaras:v4', 'mode': 'transcribe', 'language_code': 'unknown'}, files={'file': ('turn.wav', wav_buffer, 'audio/wav')}, timeout=(15, 120))
            if not response.ok:
                raise RuntimeError(f'Sarvam HTTP {response.status_code}: {response.text[:1500]}')
            result = response.json()
            if not isinstance(result.get('transcript'), str):
                raise ValueError('API response missing transcript')
            payload['turns'].append({'turn_index': index, 'speaker': turn['speaker'], 'start': start, 'end': end, 'text': result['transcript'], 'detected_language': result.get('language_code'), 'raw_response': result})
            payload['turns'].sort(key=lambda t: t['turn_index'])
            temporary = output_path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            temporary.replace(output_path)
        fs.put(str(output_path), remote_path)
        saved_turn = next((t for t in payload['turns'] if t['turn_index'] == index))
        print(f"{saved_turn['speaker']} [{saved_turn['start']:.2f}–{saved_turn['end']:.2f}] ({saved_turn['detected_language']}): {saved_turn['text']}", flush=True)
    print('\nSarvam pilot completed and saved to Drive.')

def compare_asr_pilot():
    import re
    import unicodedata
    from collections import defaultdict
    from meeteval.wer.wer.cp import cp_word_error_rate
    clip_id = 'T3I2T-cfhG4_160_210'

    def normalize(text, remove_parentheses):
        text = unicodedata.normalize('NFC', text).casefold()
        text = re.sub('<\\s*(?:noise|unintelligible)\\s*>', ' ', text, flags=re.IGNORECASE)
        if remove_parentheses:
            text = re.sub('\\([^()]*\\)', ' ', text)
        text = ''.join((' ' if unicodedata.category(char).startswith('P') else char for char in text))
        return ' '.join(text.split())

    def streams(turns, remove_parentheses):
        grouped = defaultdict(list)
        for turn in sorted(turns, key=lambda t: (t['start'], t['end'])):
            text = normalize(turn.get('text', ''), remove_parentheses)
            if text:
                grouped[turn['speaker']].append(text)
        return {speaker: ' '.join(parts) for speaker, parts in grouped.items()}
    results = []
    for model, suffix in (('Whisper large-v3', 'whisper'), ('Saaras v4', 'sarvam')):
        payload = json.loads((RESULTS_DIR / f'{clip_id}.community1.{suffix}.json').read_text(encoding='utf-8'))
        for policy, remove_parentheses in (('literal', False), ('without_parenthesized_text', True)):
            reference = streams(ground_truth[clip_id]['turns'], remove_parentheses)
            hypothesis = streams(payload['turns'], remove_parentheses)
            score = cp_word_error_rate(reference, hypothesis, reference_sort=False, hypothesis_sort=False)
            row = {'model': model, 'normalization': policy, 'cpWER_pct': 100 * score.error_rate, 'reference_words': score.length, 'substitutions': score.substitutions, 'deletions': score.deletions, 'insertions': score.insertions}
            results.append(row)
            print(json.dumps(row, indent=2))
    output = RESULTS_DIR / f'{clip_id}.asr_comparison.json'
    output.write_text(json.dumps(results, indent=2), encoding='utf-8')
    fs.put(str(output), f'Sarvam_Assignment/results/{output.name}')
    print('\nComparison saved to Drive.')

def estimate_asr_workload():
    import math
    audio_seconds = 0.0
    turn_seconds = 0.0
    turn_count = 0
    request_count = 0
    long_turn_count = 0
    for clip_id in available_ids:
        duration = sf.info(str(AUDIO_DIR / f'{clip_id}.wav')).duration
        audio_seconds += duration
        prediction = json.loads((RESULTS_DIR / f'{clip_id}.community1.json').read_text(encoding='utf-8'))
        for turn in prediction['turns']:
            start = max(0.0, float(turn['start']))
            end = min(duration, float(turn['end']))
            length = end - start
            if length <= 0:
                continue
            turn_count += 1
            turn_seconds += length
            long_turn_count += length > 25
            request_count += math.ceil(length / 25)
    print(f'Clips: {len(available_ids)}')
    print(f'Source audio: {audio_seconds / 3600:.2f} hours')
    print(f'Predicted speaker turns: {turn_count}')
    print(f'Turn audio to transcribe: {turn_seconds / 3600:.2f} hours')
    print(f'Turns requiring splitting at 25 seconds: {long_turn_count}')
    print(f'Estimated Sarvam requests: {request_count}')
    print('No API calls made.')

def create_asr_manifest():
    chunks = []
    for clip_id in available_ids:
        duration = sf.info(str(AUDIO_DIR / f'{clip_id}.wav')).duration
        prediction = json.loads((RESULTS_DIR / f'{clip_id}.community1.json').read_text(encoding='utf-8'))
        for turn_index, turn in enumerate(prediction['turns']):
            first = max(0, round(float(turn['start']) * 16000))
            last = min(round(duration * 16000), round(float(turn['end']) * 16000))
            for chunk_index, start_sample in enumerate(range(first, last, 25 * 16000)):
                end_sample = min(start_sample + 25 * 16000, last)
                chunks.append({'chunk_id': f'{clip_id}.t{turn_index:05d}.c{chunk_index:03d}', 'clip_id': clip_id, 'turn_index': turn_index, 'chunk_index': chunk_index, 'speaker': turn['speaker'], 'start_sample': start_sample, 'end_sample': end_sample, 'start': start_sample / 16000, 'end': end_sample / 16000})
    assert len({c['chunk_id'] for c in chunks}) == len(chunks)
    manifest_path = RESULTS_DIR / 'asr_chunk_manifest.json'
    manifest_path.write_text(json.dumps(chunks, indent=2), encoding='utf-8')
    fs.put(str(manifest_path), 'Sarvam_Assignment/results/asr_chunk_manifest.json')
    billed_seconds = sum((max(1.0, c['end'] - c['start']) for c in chunks))
    print('Chunks:', len(chunks))
    print(f'Duration with 1-second minimum: {billed_seconds / 3600:.2f} hours')
    print(f'Estimated cost at ₹30/hour: ₹{billed_seconds / 3600 * 30:.2f}')
    print('Manifest saved locally and to Drive. No API calls made.')

def run_whisper_baseline_batch():
    import traceback
    from importlib.metadata import version
    manifest = json.loads((RESULTS_DIR / 'asr_chunk_manifest.json').read_text(encoding='utf-8'))
    remote_dir = 'Sarvam_Assignment/results/whisper_chunked_v1'
    local_dir = RESULTS_DIR / 'whisper_chunked_v1'
    local_dir.mkdir(parents=True, exist_ok=True)
    fs.makedirs(remote_dir, exist_ok=True)
    grouped = {}
    for chunk in manifest:
        grouped.setdefault(chunk['clip_id'], []).append(chunk)

    def checkpoint(payload, path, remote_path):
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)
        fs.put(str(path), remote_path)
    failures = []
    completed_clips = 0
    for clip_number, (clip_id, chunks) in enumerate(grouped.items(), 1):
        path = local_dir / f'{clip_id}.json'
        remote_path = f'{remote_dir}/{path.name}'
        try:
            if not path.exists() and fs.exists(remote_path):
                fs.get(remote_path, str(path))
            if path.exists():
                payload = json.loads(path.read_text(encoding='utf-8'))
            else:
                payload = {'clip_id': clip_id, 'model': 'faster-whisper/large-v3', 'strategy': 'predicted_turns_max25s_v1', 'environment': {name: version(name) for name in ('faster-whisper', 'ctranslate2')}, 'settings': {'language': 'auto_per_chunk', 'beam_size': 5, 'temperature': 0.0, 'vad_filter': False, 'condition_on_previous_text': False}, 'chunks': [], 'complete': False}
            if payload.get('clip_id') != clip_id or payload.get('strategy') != 'predicted_turns_max25s_v1':
                raise ValueError('Unexpected checkpoint format')
            expected = {c['chunk_id'] for c in chunks}
            done = {c['chunk_id'] for c in payload['chunks']}
            if not done <= expected:
                raise ValueError('Checkpoint does not match manifest')
            if done == expected:
                checkpoint(payload, path, remote_path)
                completed_clips += 1
                print(f'[{clip_number}/99] cached: {clip_id}', flush=True)
                continue
            audio, sr = sf.read(str(AUDIO_DIR / f'{clip_id}.wav'), dtype='float32')
            assert sr == 16000 and audio.ndim == 1
            pending_since_save = 0
            for chunk in chunks:
                if chunk['chunk_id'] in done:
                    continue
                waveform = audio[chunk['start_sample']:chunk['end_sample']]
                if not len(waveform):
                    raise ValueError('Empty audio chunk')
                started = time.perf_counter()
                segments, info = whisper_model.transcribe(waveform, task='transcribe', language=None, beam_size=5, temperature=0.0, vad_filter=False, condition_on_previous_text=False)
                text = ' '.join((segment.text.strip() for segment in segments)).strip()
                payload['chunks'].append({**chunk, 'text': text, 'detected_language': info.language, 'language_probability': float(info.language_probability), 'runtime_s': time.perf_counter() - started})
                done.add(chunk['chunk_id'])
                pending_since_save += 1
                if pending_since_save >= 10 or done == expected:
                    payload['complete'] = done == expected
                    checkpoint(payload, path, remote_path)
                    pending_since_save = 0
                    print(f'[{clip_number}/99] {clip_id}: {len(done)}/{len(chunks)} chunks saved', flush=True)
            completed_clips += 1
        except Exception:
            error = traceback.format_exc()
            failures.append({'clip_id': clip_id, 'error': error})
            print(f'FAILED: {clip_id}\n{error}', flush=True)
    failure_path = local_dir / 'failures.json'
    failure_path.write_text(json.dumps(failures, indent=2), encoding='utf-8')
    fs.put(str(failure_path), f'{remote_dir}/failures.json')
    print(f'\nComplete clips: {completed_clips}/99')
    print(f'Failed clips: {len(failures)}')
    print('Rerunning resumes saved chunks.')

def restore_scoring_files():
    import zipfile
    from pathlib import Path
    root = Path('/content/Sarvam_Work')
    root.mkdir(parents=True, exist_ok=True)
    results = root / 'results'
    results.mkdir(exist_ok=True)
    predictions = results / 'whisper_chunked_v1'
    predictions.mkdir(exist_ok=True)
    archive_path = root / 'data.zip'
    fs.get('Sarvam_Assignment/data.zip', str(archive_path))
    with zipfile.ZipFile(archive_path) as archive:
        matches = [name for name in archive.namelist() if Path(name).name == 'ground_truth.json' and (not name.startswith('__MACOSX/'))]
        if len(matches) != 1:
            raise ValueError(f'Expected one ground-truth file: {matches}')
        data_dir = root / 'data'
        data_dir.mkdir(exist_ok=True)
        (data_dir / 'ground_truth.json').write_bytes(archive.read(matches[0]))
    fs.get('Sarvam_Assignment/results/asr_chunk_manifest.json', str(results / 'asr_chunk_manifest.json'))
    import json
    manifest = json.loads((results / 'asr_chunk_manifest.json').read_text(encoding='utf-8'))
    clip_ids = sorted({chunk['clip_id'] for chunk in manifest})
    for index, clip_id in enumerate(clip_ids, 1):
        destination = predictions / f'{clip_id}.json'
        fs.get(f'Sarvam_Assignment/results/whisper_chunked_v1/{clip_id}.json', str(destination))
        if index % 10 == 0 or index == len(clip_ids):
            print(f'Restored {index}/{len(clip_ids)} predictions', flush=True)
    print('Restored references, manifest, and predictions.')
    print('Now rerun the standalone scoring cell.')

def score_whisper_full_baseline():
    import json
    import re
    import unicodedata
    from pathlib import Path
    from collections import defaultdict
    import pandas as pd
    from meeteval.wer.wer.cp import cp_word_error_rate
    root = Path('/content/Sarvam_Work')
    results_dir = root / 'results'
    prediction_dir = results_dir / 'whisper_chunked_v1'
    gt_path = root / 'data' / 'ground_truth.json'
    manifest_path = results_dir / 'asr_chunk_manifest.json'
    for required in (gt_path, manifest_path, prediction_dir):
        if not required.exists():
            raise FileNotFoundError(f'Missing local file/folder: {required}\nRestore it from Drive; inference does not need rerunning.')
    ground_truth = json.loads(gt_path.read_text(encoding='utf-8'))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    expected = defaultdict(set)
    for chunk in manifest:
        expected[chunk['clip_id']].add(chunk['chunk_id'])

    def normalize(text, remove_parentheses):
        text = unicodedata.normalize('NFC', text).casefold()
        text = re.sub('<\\s*(?:noise|unintelligible)\\s*>', ' ', text, flags=re.IGNORECASE)
        if remove_parentheses:
            text = re.sub('\\([^()]*\\)', ' ', text)
        text = ''.join((' ' if unicodedata.category(char).startswith('P') else char for char in text))
        return ' '.join(text.split())

    def speaker_streams(turns, remove_parentheses):
        streams = defaultdict(list)
        for turn in sorted(turns, key=lambda t: (t['start'], t['end'], t.get('turn_index', 0), t.get('chunk_index', 0))):
            text = normalize(turn.get('text', ''), remove_parentheses)
            if text:
                streams[turn['speaker']].append(text)
        return {speaker: ' '.join(parts) for speaker, parts in streams.items()}
    predictions = {}
    for clip_id, expected_ids in expected.items():
        path = prediction_dir / f'{clip_id}.json'
        if not path.exists():
            raise FileNotFoundError(f'Missing prediction: {path}\nRestore this JSON from Drive; do not rerun inference.')
        payload = json.loads(path.read_text(encoding='utf-8'))
        chunks = payload['chunks']
        actual_ids = [c['chunk_id'] for c in chunks]
        if payload.get('clip_id') != clip_id or len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != expected_ids:
            raise ValueError(f'Incomplete/inconsistent cache: {clip_id}')
        predictions[clip_id] = chunks
    print(f'Verified {len(predictions)} clips and {sum((len(c) for c in predictions.values()))} chunks.', flush=True)
    assert cp_word_error_rate({'A': 'one two', 'B': 'three'}, {'X': 'three', 'Y': 'one two'}, reference_sort=False, hypothesis_sort=False).errors == 0
    rows = []
    for index, (clip_id, chunks) in enumerate(predictions.items(), 1):
        for policy, remove_parentheses in (('literal', False), ('without_parenthesized_text', True)):
            reference = speaker_streams(ground_truth[clip_id]['turns'], remove_parentheses)
            hypothesis = speaker_streams(chunks, remove_parentheses)
            score = cp_word_error_rate(reference, hypothesis, reference_sort=False, hypothesis_sort=False)
            rows.append({'clip_id': clip_id, 'diarization_model': 'community1', 'asr_model': 'whisper-large-v3', 'normalization': policy, 'cpWER_pct': 100 * score.errors / score.length if score.length else None, 'reference_words': score.length, 'errors': score.errors, 'substitutions': score.substitutions, 'deletions': score.deletions, 'insertions': score.insertions})
        if index % 10 == 0 or index == len(predictions):
            print(f'Scored {index}/{len(predictions)}', flush=True)
    table = pd.DataFrame(rows)
    summaries = []
    for policy, subset in table.groupby('normalization'):
        word_count = int(subset.reference_words.sum())
        summaries.append({'normalization': policy, 'clips': len(subset), 'pooled_cpWER_pct': 100 * subset.errors.sum() / word_count if word_count else None, 'macro_cpWER_pct': float(subset.cpWER_pct.mean()), 'reference_words': word_count, 'substitutions': int(subset.substitutions.sum()), 'deletions': int(subset.deletions.sum()), 'insertions': int(subset.insertions.sum())})
    summary = pd.DataFrame(summaries)
    table.to_csv(prediction_dir / 'cpwer_per_clip.csv', index=False)
    summary.to_csv(prediction_dir / 'cpwer_summary.csv', index=False)
    print('\nSUMMARY:')
    print(summary.round(2).to_string(index=False))
    print('\nWorst 10 — without parenthesized text:')
    print(table[table.normalization.eq('without_parenthesized_text')].nlargest(10, 'cpWER_pct')[['clip_id', 'cpWER_pct', 'reference_words']].round(2).to_string(index=False))
    print(f'\nSaved locally in: {prediction_dir}')
    print('Drive upload is separate; no model inference was run.')

def inspect_whisper_dataset():
    import json
    from pathlib import Path
    from collections import Counter
    root = Path('/content/Sarvam_Work')
    gt = json.loads((root / 'data/ground_truth.json').read_text(encoding='utf-8'))
    prediction_dir = root / 'results/whisper_chunked_v1'
    manifest = json.loads((root / 'results/asr_chunk_manifest.json').read_text(encoding='utf-8'))
    clip_ids = sorted({c['clip_id'] for c in manifest})
    languages = Counter()
    empty = total = short = 0
    for clip_id in clip_ids:
        payload = json.loads((prediction_dir / f'{clip_id}.json').read_text(encoding='utf-8'))
        for chunk in payload['chunks']:
            total += 1
            languages[chunk.get('detected_language', 'missing')] += 1
            empty += not chunk.get('text', '').strip()
            short += chunk['end'] - chunk['start'] < 2
    print('Language detections by chunk:', languages)
    print(f'Empty transcripts: {empty}/{total}')
    print(f'Chunks shorter than 2 seconds: {short}/{total}')
    positions = sorted({0, len(clip_ids) // 4, len(clip_ids) // 2, 3 * len(clip_ids) // 4, len(clip_ids) - 1})
    for position in positions:
        clip_id = clip_ids[position]
        payload = json.loads((prediction_dir / f'{clip_id}.json').read_text(encoding='utf-8'))
        print(f"\n{'=' * 50}\n{clip_id}")
        print('REFERENCE:')
        for turn in sorted(gt[clip_id]['turns'], key=lambda t: t['start'])[:3]:
            print(turn.get('text', ''))
        print('\nPREDICTION:')
        for chunk in sorted(payload['chunks'], key=lambda c: c['start'])[:3]:
            print(f"[{chunk.get('detected_language')}] {chunk.get('text', '')}")

def sync_whisper_scores():
    from pathlib import Path
    directory = Path('/content/Sarvam_Work/results/whisper_chunked_v1')
    for name in ('cpwer_per_clip.csv', 'cpwer_summary.csv'):
        fs.put(str(directory / name), f'Sarvam_Assignment/results/whisper_chunked_v1/{name}')
    print('Score tables saved to Drive.')

def repair_whisper_cuda():
    import sys
    import subprocess
    import ctypes
    from importlib.metadata import distribution, PackageNotFoundError
    for package, requirement in (('nvidia-cublas-cu12', 'nvidia-cublas-cu12'), ('nvidia-cudnn-cu12', 'nvidia-cudnn-cu12>=9,<10')):
        try:
            distribution(package)
        except PackageNotFoundError:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', requirement])
    handles = []
    for package, filename in (('nvidia-cublas-cu12', 'libcublasLt.so.12'), ('nvidia-cublas-cu12', 'libcublas.so.12'), ('nvidia-cudnn-cu12', 'libcudnn.so.9')):
        dist = distribution(package)
        matches = [entry for entry in dist.files or [] if entry.name == filename]
        if not matches:
            raise FileNotFoundError(f'{filename} missing from {package}')
        handles.append(ctypes.CDLL(str(dist.locate_file(matches[0])), mode=ctypes.RTLD_GLOBAL))
        print('Loaded:', filename)
    return handles

def run_context_experiment(fs, whisper_model):
    import json
    import zipfile
    import time
    import re
    import unicodedata
    from pathlib import Path
    from collections import defaultdict
    import pandas as pd
    import soundfile as sf
    from meeteval.wer.wer.cp import cp_word_error_rate
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    experiment = results / 'whisper_context_v1'
    experiment.mkdir(parents=True, exist_ok=True)
    remote = 'Sarvam_Assignment/results/whisper_context_v1'
    fs.makedirs(remote, exist_ok=True)

    def restore_if_missing(local_path, remote_path):
        if not local_path.exists():
            local_path.parent.mkdir(parents=True, exist_ok=True)
            fs.get(remote_path, str(local_path))
    gt_path = root / 'data/ground_truth.json'
    if not gt_path.exists():
        archive_path = root / 'data.zip'
        restore_if_missing(archive_path, 'Sarvam_Assignment/data.zip')
        with zipfile.ZipFile(archive_path) as archive:
            matches = [name for name in archive.namelist() if Path(name).name == 'ground_truth.json' and (not name.startswith('__MACOSX/'))]
            if len(matches) != 1:
                raise ValueError('Cannot locate ground_truth.json')
            gt_path.parent.mkdir(parents=True, exist_ok=True)
            gt_path.write_bytes(archive.read(matches[0]))
    gt = json.loads(gt_path.read_text(encoding='utf-8'))
    scores_path = results / 'whisper_chunked_v1/cpwer_per_clip.csv'
    restore_if_missing(scores_path, 'Sarvam_Assignment/results/whisper_chunked_v1/cpwer_per_clip.csv')
    scores = pd.read_csv(scores_path)
    candidates = scores[scores.normalization.eq('without_parenthesized_text')].copy()
    candidates['duration_s'] = candidates.clip_id.map(lambda cid: float(gt[cid]['end_sec']) - float(gt[cid]['start_sec']))
    candidates = candidates[candidates.duration_s.le(180) & candidates.cpWER_pct.notna()].sort_values(['cpWER_pct', 'clip_id']).reset_index(drop=True)
    if len(candidates) < 12:
        raise ValueError('Need at least twelve eligible clips')
    selection_path = experiment / 'selection_12.json'
    remote_selection = f'{remote}/selection_12.json'
    if not selection_path.exists() and fs.exists(remote_selection):
        fs.get(remote_selection, str(selection_path))
    if selection_path.exists():
        selected = json.loads(selection_path.read_text(encoding='utf-8'))
    else:
        middle = len(candidates) // 2
        chosen = [('good', candidates.iloc[i]) for i in range(4)] + [('middle', candidates.iloc[i]) for i in range(middle - 2, middle + 2)] + [('poor', candidates.iloc[i]) for i in range(len(candidates) - 4, len(candidates))]
        selected = [{'group': group, 'clip_id': row.clip_id, 'baseline_cpWER_pct': float(row.cpWER_pct), 'duration_s': float(row.duration_s)} for group, row in chosen]
        selection_path.write_text(json.dumps(selected, indent=2), encoding='utf-8')
        fs.put(str(selection_path), remote_selection)
    assert len(selected) == 12
    assert len({item['clip_id'] for item in selected}) == 12
    print(pd.DataFrame(selected).to_string(index=False), flush=True)
    print(f"\nSelected audio: {sum((item['duration_s'] for item in selected)) / 60:.1f} minutes", flush=True)
    audio_dir = root / 'audio'
    audio_dir.mkdir(exist_ok=True)
    missing = [item['clip_id'] for item in selected if not (audio_dir / f"{item['clip_id']}.wav").exists()]
    if missing:
        archive_path = root / 'audio.zip'
        if not archive_path.exists():
            print('Downloading saved audio.zip...', flush=True)
            fs.get('Sarvam_Assignment/audio.zip', str(archive_path))
        with zipfile.ZipFile(archive_path) as archive:
            for cid in missing:
                matches = [name for name in archive.namelist() if Path(name).name == f'{cid}.wav' and (not name.startswith('__MACOSX/'))]
                if len(matches) != 1:
                    raise ValueError(f'Cannot locate WAV: {cid}')
                (audio_dir / f'{cid}.wav').write_bytes(archive.read(matches[0]))

    def streams(turns):
        grouped = defaultdict(list)
        for turn in sorted(turns, key=lambda item: (item['start'], item['end'])):
            text = unicodedata.normalize('NFC', turn.get('text', '')).casefold()
            text = re.sub('<\\s*(?:noise|unintelligible)\\s*>', ' ', text, flags=re.IGNORECASE)
            text = re.sub('\\([^()]*\\)', ' ', text)
            text = ''.join((' ' if unicodedata.category(char).startswith('P') else char for char in text))
            text = ' '.join(text.split())
            if text:
                grouped[turn['speaker']].append(text)
        return {speaker: ' '.join(parts) for speaker, parts in grouped.items()}
    comparisons = []
    for number, item in enumerate(selected, 1):
        cid = item['clip_id']
        path = experiment / f'{cid}.json'
        remote_path = f'{remote}/{path.name}'
        if not path.exists() and fs.exists(remote_path):
            fs.get(remote_path, str(path))
        if path.exists():
            payload = json.loads(path.read_text(encoding='utf-8'))
            if payload.get('clip_id') != cid or payload.get('experiment') != 'continuous_asr_word_assignment_v1':
                raise ValueError(f'Unexpected cached result: {cid}')
            print(f'[{number}/12] Using cached result: {cid}', flush=True)
        else:
            diar_path = results / f'{cid}.community1.json'
            restore_if_missing(diar_path, f'Sarvam_Assignment/results/community1/{diar_path.name}')
            turns = json.loads(diar_path.read_text(encoding='utf-8'))['turns']
            if not turns:
                raise ValueError(f'No predicted speaker turns: {cid}')
            audio, sr = sf.read(str(audio_dir / f'{cid}.wav'), dtype='float32')
            if sr != 16000 or audio.ndim != 1:
                raise ValueError(f'Expected 16 kHz mono: {cid}')
            print(f'[{number}/12] Transcribing {cid} ({len(audio) / sr:.1f}s)...', flush=True)
            started = time.perf_counter()
            segments, info = whisper_model.transcribe(audio, task='transcribe', language=None, beam_size=5, temperature=0.0, vad_filter=False, condition_on_previous_text=False, word_timestamps=True)
            words = []
            for segment in segments:
                for word in segment.words or []:
                    start = float(word.start)
                    end = float(word.end)

                    def match_key(turn):
                        overlap = max(0.0, min(end, turn['end']) - max(start, turn['start']))
                        distance = max(turn['start'] - end, start - turn['end'], 0.0)
                        return (overlap, -distance)
                    matched = max(turns, key=match_key)
                    overlap = match_key(matched)[0]
                    words.append({'start': start, 'end': end, 'speaker': matched['speaker'], 'text': word.word, 'speaker_assignment': 'overlap' if overlap > 0 else 'nearest_turn', 'word_probability': float(word.probability)})
            payload = {'clip_id': cid, 'experiment': 'continuous_asr_word_assignment_v1', 'language': info.language, 'language_probability': float(info.language_probability), 'runtime_s': time.perf_counter() - started, 'settings': {'beam_size': 5, 'temperature': 0.0, 'vad_filter': False, 'condition_on_previous_text': False, 'word_timestamps': True, 'language': 'auto_clip'}, 'words': words}
            temporary = path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            temporary.replace(path)
        fs.put(str(path), remote_path)
        score = cp_word_error_rate(streams(gt[cid]['turns']), streams(payload['words']), reference_sort=False, hypothesis_sort=False)
        if not score.length:
            raise ValueError(f'No reference words: {cid}')
        current = 100 * score.errors / score.length
        comparisons.append({**item, 'context_cpWER_pct': current, 'delta_pp': current - item['baseline_cpWER_pct'], 'detected_language': payload['language'], 'reference_words': score.length, 'context_errors': score.errors})
        table = pd.DataFrame(comparisons)
        comparison_path = experiment / 'comparison_12.csv'
        table.to_csv(comparison_path, index=False)
        fs.put(str(comparison_path), f'{remote}/comparison_12.csv')
        print(f"[{number}/12] {cid}: {item['baseline_cpWER_pct']:.2f}% → {current:.2f}% cpWER", flush=True)
    table = pd.DataFrame(comparisons)
    reference_words = table.reference_words.sum()
    baseline_pooled = (table.baseline_cpWER_pct * table.reference_words).sum() / reference_words
    context_pooled = 100 * table.context_errors.sum() / reference_words
    print('\nFINAL COMPARISON:')
    print(table.round(2).to_string(index=False))
    print(f'\nSubset pooled baseline cpWER: {baseline_pooled:.2f}%')
    print(f'Subset pooled context cpWER:  {context_pooled:.2f}%')
    print('Clips improved:', int((table.delta_pp < 0).sum()), '/ 12')
    print('Negative delta_pp means improvement.')
    print('All results saved locally and to Drive.')
    print('Exploratory subset; not a held-out performance estimate.')

def inspect_context_outputs():
    import json
    from pathlib import Path
    import pandas as pd
    folder = Path('/content/Sarvam_Work/results/whisper_context_v1')
    selected = json.loads((folder / 'selection_12.json').read_text())
    rows = []
    for item in selected:
        payload = json.loads((folder / f"{item['clip_id']}.json").read_text(encoding='utf-8'))
        words = payload['words']
        text = ' '.join((w['text'].strip() for w in words))
        rows.append({'clip_id': item['clip_id'], 'language': payload['language'], 'word_entries': len(words), 'nearest_turn_assignments': sum((w['speaker_assignment'] == 'nearest_turn' for w in words))})
        print(f"\n{item['clip_id']} ({payload['language']}):")
        print(text[:900] if text.strip() else '[EMPTY TRANSCRIPT]')
    print('\n', pd.DataFrame(rows).to_string(index=False))

def inspect_loaded_whisper(model):
    from importlib.metadata import version
    print('faster-whisper:', version('faster-whisper'))
    print('ctranslate2:', version('ctranslate2'))
    print('Multilingual:', model.model.is_multilingual)
    filters = getattr(model.feature_extractor, 'mel_filters', None)
    if filters is not None:
        print('Mel filter shape:', filters.shape)
    for name in ('model_path', 'device', 'device_index', 'compute_type', 'num_languages'):
        value = getattr(model.model, name, None)
        if value is not None:
            print(f'{name}: {value}')

def run_sarvam_subset(fs):
    import io
    import os
    import json
    import math
    import time
    from pathlib import Path
    from concurrent.futures import ThreadPoolExecutor
    import requests
    import soundfile as sf
    import pandas as pd
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    folder = results / 'sarvam_subset12_v1'
    folder.mkdir(parents=True, exist_ok=True)
    remote = 'Sarvam_Assignment/results/sarvam_subset12_v1'
    fs.makedirs(remote, exist_ok=True)
    key = os.environ.get('SARVAM_API_KEY')
    if not key:
        raise RuntimeError('Add SARVAM_API_KEY in Molab Secrets before running.')
    selection_path = results / 'whisper_context_v1/selection_12.json'
    manifest_path = results / 'asr_chunk_manifest.json'
    for local, source in ((selection_path, 'Sarvam_Assignment/results/whisper_context_v1/selection_12.json'), (manifest_path, 'Sarvam_Assignment/results/asr_chunk_manifest.json')):
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            fs.get(source, str(local))
    selected = json.loads(selection_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    selected_ids = [item['clip_id'] for item in selected]
    assert len(set(selected_ids)) == 12
    grouped = {cid: [] for cid in selected_ids}
    for chunk in manifest:
        if chunk['clip_id'] in grouped:
            grouped[chunk['clip_id']].append(chunk)
    rate_per_hour = 30.0
    estimate = sum((max(1, math.ceil(c['end'] - c['start'])) for chunks in grouped.values() for c in chunks)) / 3600 * rate_per_hour
    print('Selected clips:', len(grouped))
    print('Chunks:', sum(map(len, grouped.values())))
    print(f'Conservative duration estimate: ₹{estimate:.2f}')
    print('Assumed rate: ₹30/hour; excludes taxes and retries.')
    if estimate > 25:
        raise RuntimeError('Estimate exceeds ₹25. No API calls made.')

    def save(payload, path, remote_path):
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)
        fs.put(str(path), remote_path)
    for number, (cid, chunks) in enumerate(grouped.items(), 1):
        path = folder / f'{cid}.json'
        remote_path = f'{remote}/{path.name}'
        if not path.exists() and fs.exists(remote_path):
            fs.get(remote_path, str(path))
        payload = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'clip_id': cid, 'model': 'saaras:v4', 'strategy': 'predicted_turns_max25s_v1', 'settings': {'mode': 'transcribe', 'language_code': 'unknown'}, 'chunks': [], 'complete': False}
        if payload.get('clip_id') != cid or payload.get('model') != 'saaras:v4':
            raise ValueError(f'Unexpected cache: {cid}')
        done = {c['chunk_id'] for c in payload['chunks']}
        expected = {c['chunk_id'] for c in chunks}
        if not done <= expected:
            raise ValueError('Checkpoint does not match manifest')
        pending = [c for c in chunks if c['chunk_id'] not in done]
        if not pending:
            print(f'[{number}/12] cached: {cid}', flush=True)
            continue
        wav_path = root / 'audio' / f'{cid}.wav'
        if not wav_path.exists():
            raise FileNotFoundError(f'{wav_path}: restore selected audio first.')
        audio, sr = sf.read(str(wav_path), dtype='float32')
        assert sr == 16000 and audio.ndim == 1

        def transcribe(chunk):
            buffer = io.BytesIO()
            waveform = audio[chunk['start_sample']:chunk['end_sample']]
            if not len(waveform):
                return (None, 'Empty audio chunk')
            sf.write(buffer, waveform, sr, format='WAV', subtype='PCM_16')
            buffer.seek(0)
            started = time.perf_counter()
            try:
                response = requests.post('https://api.sarvam.ai/speech-to-text', headers={'api-subscription-key': key}, data={'model': 'saaras:v4', 'mode': 'transcribe', 'language_code': 'unknown'}, files={'file': ('chunk.wav', buffer, 'audio/wav')}, timeout=(15, 120))
                if not response.ok:
                    return (None, f'HTTP {response.status_code}: {response.text[:800]}')
                result = response.json()
                if not isinstance(result.get('transcript'), str):
                    return (None, 'Response missing transcript')
                return ({**chunk, 'text': result['transcript'], 'detected_language': result.get('language_code'), 'runtime_s': time.perf_counter() - started, 'raw_response': result}, None)
            except requests.RequestException as error:
                return (None, str(error))
        with ThreadPoolExecutor(max_workers=2) as pool:
            for offset in range(0, len(pending), 2):
                batch = pending[offset:offset + 2]
                responses = list(pool.map(transcribe, batch))
                errors = []
                for result, error in responses:
                    if error:
                        errors.append(error)
                    else:
                        payload['chunks'].append(result)
                        done.add(result['chunk_id'])
                payload['chunks'].sort(key=lambda c: (c['turn_index'], c['chunk_index']))
                payload['complete'] = done == expected
                save(payload, path, remote_path)
                if errors:
                    raise RuntimeError('Stopped; successful calls were saved. No automatic retries.\n' + '\n'.join(errors))
                if offset % 20 == 0 or payload['complete']:
                    print(f'[{number}/12] {cid}: {len(done)}/{len(chunks)} chunks saved', flush=True)
    print('\nSaaras baseline completed for all 12 clips.')
    print('Predictions saved locally and to Drive.')
    print('Check actual credit usage in the Sarvam dashboard.')

def compare_subset_asr(fs):
    import json
    import re
    import unicodedata
    from pathlib import Path
    from collections import defaultdict
    import pandas as pd
    from meeteval.wer.wer.cp import cp_word_error_rate
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    gt = json.loads((root / 'data/ground_truth.json').read_text(encoding='utf-8'))
    selected = json.loads((results / 'whisper_context_v1/selection_12.json').read_text(encoding='utf-8'))
    manifest = json.loads((results / 'asr_chunk_manifest.json').read_text(encoding='utf-8'))
    expected = defaultdict(set)
    for chunk in manifest:
        expected[chunk['clip_id']].add(chunk['chunk_id'])

    def streams(turns, remove_parentheses):
        grouped = defaultdict(list)
        for turn in sorted(turns, key=lambda t: (t['start'], t['end'], t.get('turn_index', 0), t.get('chunk_index', 0))):
            text = unicodedata.normalize('NFC', turn.get('text', '')).casefold()
            text = re.sub('<\\s*(?:noise|unintelligible)\\s*>', ' ', text, flags=re.IGNORECASE)
            if remove_parentheses:
                text = re.sub('\\([^()]*\\)', ' ', text)
            text = ''.join((' ' if unicodedata.category(c).startswith('P') else c for c in text))
            text = ' '.join(text.split())
            if text:
                grouped[turn['speaker']].append(text)
        return {speaker: ' '.join(parts) for speaker, parts in grouped.items()}
    variants = (('Whisper turn baseline', 'whisper_chunked_v1', 'chunks'), ('Whisper continuous', 'whisper_context_v1', 'words'), ('Saaras turn baseline', 'sarvam_subset12_v1', 'chunks'))
    rows = []
    for item in selected:
        cid = item['clip_id']
        for label, directory, field in variants:
            path = results / directory / f'{cid}.json'
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                fs.get(f'Sarvam_Assignment/results/{directory}/{cid}.json', str(path))
            payload = json.loads(path.read_text(encoding='utf-8'))
            assert payload['clip_id'] == cid
            if field == 'chunks':
                ids = [c['chunk_id'] for c in payload[field]]
                assert len(ids) == len(set(ids))
                assert set(ids) == expected[cid], f'Incomplete predictions: {label}, {cid}'
            for policy, remove_parentheses in (('literal', False), ('without_parenthesized_text', True)):
                score = cp_word_error_rate(streams(gt[cid]['turns'], remove_parentheses), streams(payload[field], remove_parentheses), reference_sort=False, hypothesis_sort=False)
                rows.append({'clip_id': cid, 'group': item['group'], 'model': label, 'normalization': policy, 'reference_words': score.length, 'errors': score.errors, 'substitutions': score.substitutions, 'deletions': score.deletions, 'insertions': score.insertions, 'cpWER_pct': 100 * score.errors / score.length if score.length else None})
    table = pd.DataFrame(rows)
    summaries = []
    for (model, policy), subset in table.groupby(['model', 'normalization']):
        total_words = int(subset.reference_words.sum())
        summaries.append({'model': model, 'normalization': policy, 'clips': len(subset), 'pooled_cpWER_pct': 100 * subset.errors.sum() / total_words if total_words else None, 'macro_cpWER_pct': float(subset.cpWER_pct.mean())})
    summary = pd.DataFrame(summaries)
    output = results / 'asr_subset12_comparison'
    output.mkdir(exist_ok=True)
    remote = 'Sarvam_Assignment/results/asr_subset12_comparison'
    fs.makedirs(remote, exist_ok=True)
    for name, frame in (('per_clip.csv', table), ('summary.csv', summary)):
        path = output / name
        frame.to_csv(path, index=False)
        fs.put(str(path), f'{remote}/{name}')
    print('MATCHED-SUBSET SUMMARY:')
    print(summary.round(2).to_string(index=False))
    print('\nPER CLIP — without parenthesized text:')
    print(table[table.normalization.eq('without_parenthesized_text')].pivot(index='clip_id', columns='model', values='cpWER_pct').round(2).to_string())
    print('\nSaved locally and to Drive.')
    print('Exploratory 12-clip subset; selected using Whisper baseline scores.')

def audit_improvement_opportunities(fs):
    import json
    from pathlib import Path
    from collections import Counter
    import pandas as pd
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    selected = json.loads((results / 'whisper_context_v1/selection_12.json').read_text())
    rows = []

    def overlaps(a, b):
        return min(a['end'], b['end']) > max(a['start'], b['start'])
    for item in selected:
        cid = item['clip_id']
        path = results / f'{cid}.community1.json'
        if not path.exists():
            fs.get(f'Sarvam_Assignment/results/community1/{path.name}', str(path))
        turns = sorted(json.loads(path.read_text())['turns'], key=lambda t: (t['start'], t['end']))
        involved = [any((other['speaker'] != turn['speaker'] and overlaps(turn, other) for other in turns)) for turn in turns]
        eligible_pairs = 0
        merged_windows = []
        current = None
        current_safe = False
        for index, turn in enumerate(turns):
            safe = not involved[index]
            can_merge = current is not None and current_safe and safe and (current['speaker'] == turn['speaker']) and (0 <= turn['start'] - current['end'] <= 0.5) and (turn['end'] - current['start'] <= 25)
            if can_merge:
                current['end'] = turn['end']
                eligible_pairs += 1
            else:
                if current is not None:
                    merged_windows.append(current)
                current = dict(turn)
                current_safe = safe
        if current is not None:
            merged_windows.append(current)
        events = []
        for turn in turns:
            events.extend([(turn['start'], 1, turn['speaker']), (turn['end'], -1, turn['speaker'])])
        active = Counter()
        previous = 0.0
        overlap_seconds = 0.0
        for timestamp, delta, speaker in sorted(events):
            if sum((count > 0 for count in active.values())) >= 2:
                overlap_seconds += timestamp - previous
            active[speaker] += delta
            previous = timestamp

        def request_count(windows):
            import math
            return sum((math.ceil((t['end'] - t['start']) / 25) for t in windows if t['end'] > t['start']))
        before = request_count(turns)
        after = request_count(merged_windows)
        rows.append({'clip_id': cid, 'turns': len(turns), 'turns_under_2s': sum((t['end'] - t['start'] < 2 for t in turns)), 'eligible_merges': eligible_pairs, 'requests_before': before, 'requests_after': after, 'request_reduction_pct': 100 * (before - after) / before if before else 0, 'predicted_overlap_s': overlap_seconds, 'predicted_overlap_pct': 100 * overlap_seconds / item['duration_s']})
    table = pd.DataFrame(rows)
    print(table.round(2).to_string(index=False))
    print('\nTotal eligible merges:', int(table.eligible_merges.sum()))
    print('Requests:', int(table.requests_before.sum()), '→', int(table.requests_after.sum()))
    print('Predicted overlap:', round(table.predicted_overlap_s.sum(), 2), 'seconds')
    output = results / 'improvement_opportunity_audit.csv'
    table.to_csv(output, index=False)
    fs.put(str(output), 'Sarvam_Assignment/results/improvement_opportunity_audit.csv')

def run_saaras_merge_experiment(fs):
    import io
    import os
    import re
    import json
    import math
    import time
    import unicodedata
    from pathlib import Path
    from collections import defaultdict
    import requests
    import pandas as pd
    import soundfile as sf
    from meeteval.wer.wer.cp import cp_word_error_rate
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    folder = results / 'sarvam_merged_v1'
    folder.mkdir(parents=True, exist_ok=True)
    remote = 'Sarvam_Assignment/results/sarvam_merged_v1'
    fs.makedirs(remote, exist_ok=True)
    selected = json.loads((results / 'whisper_context_v1/selection_12.json').read_text())
    gt = json.loads((root / 'data/ground_truth.json').read_text(encoding='utf-8'))

    def save(payload, path):
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)
        fs.put(str(path), f'{remote}/{path.name}')

    def overlap(a, b):
        return min(a['end'], b['end']) > max(a['start'], b['start'])

    def audio_key(speaker, start_sample, end_sample):
        return (str(speaker), int(start_sample), int(end_sample))
    plans = []
    for item in selected:
        cid = item['clip_id']
        turns = sorted(json.loads((results / f'{cid}.community1.json').read_text())['turns'], key=lambda t: (t['start'], t['end']))
        baseline = json.loads((results / 'sarvam_subset12_v1' / f'{cid}.json').read_text(encoding='utf-8'))
        assert baseline.get('complete'), f'Incomplete baseline: {cid}'
        audio_path = root / 'audio' / f'{cid}.wav'
        info = sf.info(str(audio_path))
        assert info.samplerate == 16000 and info.channels == 1
        sample_count = info.frames
        involved = [any((other['speaker'] != turn['speaker'] and overlap(turn, other) for other in turns)) for turn in turns]
        windows = []
        current = None
        current_safe = False
        for index, turn in enumerate(turns):
            safe = not involved[index]
            can_merge = current is not None and current_safe and safe and (current['speaker'] == turn['speaker']) and (0 <= turn['start'] - current['end'] <= 0.5) and (turn['end'] - current['start'] <= 25)
            if can_merge:
                current['end'] = turn['end']
            else:
                if current is not None:
                    windows.append(current)
                current = dict(turn)
                current_safe = safe
        if current is not None:
            windows.append(current)
        chunks = []
        for window in windows:
            first = max(0, round(window['start'] * 16000))
            last = min(sample_count, round(window['end'] * 16000))
            for start_sample in range(first, last, 25 * 16000):
                end_sample = min(start_sample + 25 * 16000, last)
                chunks.append({'speaker': window['speaker'], 'start_sample': start_sample, 'end_sample': end_sample, 'start': start_sample / 16000, 'end': end_sample / 16000})
        baseline_cache = {audio_key(chunk['speaker'], chunk['start_sample'], chunk['end_sample']): chunk for chunk in baseline['chunks']}
        path = folder / f'{cid}.json'
        if not path.exists() and fs.exists(f'{remote}/{path.name}'):
            fs.get(f'{remote}/{path.name}', str(path))
        payload = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'clip_id': cid, 'model': 'saaras:v4', 'strategy': 'same_speaker_merge_gap05_max25_v1', 'settings': {'gap_s': 0.5, 'maximum_window_s': 25, 'exclude_cross_speaker_overlap': True, 'mode': 'transcribe', 'language_code': 'unknown'}, 'chunks': [], 'complete': False}
        assert payload['strategy'] == 'same_speaker_merge_gap05_max25_v1'
        done = {audio_key(c['speaker'], c['start_sample'], c['end_sample']) for c in payload['chunks']}
        plans.append({'clip_id': cid, 'chunks': chunks, 'baseline': baseline, 'cache': baseline_cache, 'payload': payload, 'path': path, 'done': done})
    new_chunks = [chunk for plan in plans for chunk in plan['chunks'] if audio_key(chunk['speaker'], chunk['start_sample'], chunk['end_sample']) not in plan['cache'] and audio_key(chunk['speaker'], chunk['start_sample'], chunk['end_sample']) not in plan['done']]
    estimated_cost = sum((max(1, math.ceil(c['end'] - c['start'])) for c in new_chunks)) / 3600 * 30
    print('New API requests:', len(new_chunks), flush=True)
    print(f'Estimated new-call cost: ₹{estimated_cost:.2f}', flush=True)
    print('Assumes ₹30/hour; excludes taxes and retries.', flush=True)
    if estimated_cost > 10:
        raise RuntimeError('Estimate exceeds ₹10. No API calls made.')
    key = os.environ.get('SARVAM_API_KEY')
    if new_chunks and (not key):
        raise RuntimeError('SARVAM_API_KEY is missing from Secrets.')

    def streams(turns):
        grouped = defaultdict(list)
        for turn in sorted(turns, key=lambda t: (t['start'], t['end'])):
            text = unicodedata.normalize('NFC', turn.get('text', '')).casefold()
            text = re.sub('<\\s*(?:noise|unintelligible)\\s*>', ' ', text, flags=re.IGNORECASE)
            text = re.sub('\\([^()]*\\)', ' ', text)
            text = ''.join((' ' if unicodedata.category(c).startswith('P') else c for c in text))
            text = ' '.join(text.split())
            if text:
                grouped[turn['speaker']].append(text)
        return {speaker: ' '.join(parts) for speaker, parts in grouped.items()}
    comparisons = []
    for number, plan in enumerate(plans, 1):
        cid = plan['clip_id']
        payload = plan['payload']
        audio = None
        for index, chunk in enumerate(plan['chunks'], 1):
            identity = audio_key(chunk['speaker'], chunk['start_sample'], chunk['end_sample'])
            if identity in plan['done']:
                continue
            if identity in plan['cache']:
                cached = plan['cache'][identity]
                result = {**chunk, 'text': cached['text'], 'detected_language': cached.get('detected_language'), 'source': 'reused_baseline'}
            else:
                if audio is None:
                    audio, sr = sf.read(str(root / 'audio' / f'{cid}.wav'), dtype='float32')
                    assert sr == 16000 and audio.ndim == 1
                buffer = io.BytesIO()
                sf.write(buffer, audio[chunk['start_sample']:chunk['end_sample']], 16000, format='WAV', subtype='PCM_16')
                buffer.seek(0)
                response = requests.post('https://api.sarvam.ai/speech-to-text', headers={'api-subscription-key': key}, data={'model': 'saaras:v4', 'mode': 'transcribe', 'language_code': 'unknown'}, files={'file': ('window.wav', buffer, 'audio/wav')}, timeout=(15, 120))
                if not response.ok:
                    raise RuntimeError(f'HTTP {response.status_code}: {response.text[:800]}\nPrevious successful responses were saved.')
                api_result = response.json()
                if not isinstance(api_result.get('transcript'), str):
                    raise ValueError('API response missing transcript')
                result = {**chunk, 'text': api_result['transcript'], 'detected_language': api_result.get('language_code'), 'source': 'merged_window_api', 'raw_response': api_result}
            payload['chunks'].append(result)
            plan['done'].add(identity)
            payload['chunks'].sort(key=lambda c: (c['start'], c['end']))
            if result['source'] == 'merged_window_api':
                save(payload, plan['path'])
        payload['complete'] = True
        save(payload, plan['path'])
        reference = streams(gt[cid]['turns'])
        baseline_score = cp_word_error_rate(reference, streams(plan['baseline']['chunks']), reference_sort=False, hypothesis_sort=False)
        merged_score = cp_word_error_rate(reference, streams(payload['chunks']), reference_sort=False, hypothesis_sort=False)
        baseline_pct = 100 * baseline_score.errors / baseline_score.length
        merged_pct = 100 * merged_score.errors / merged_score.length
        comparisons.append({'clip_id': cid, 'reference_words': baseline_score.length, 'baseline_errors': baseline_score.errors, 'merged_errors': merged_score.errors, 'baseline_cpWER_pct': baseline_pct, 'merged_cpWER_pct': merged_pct, 'delta_pp': merged_pct - baseline_pct})
        table = pd.DataFrame(comparisons)
        comparison_path = folder / 'comparison.csv'
        table.to_csv(comparison_path, index=False)
        fs.put(str(comparison_path), f'{remote}/comparison.csv')
        print(f'[{number}/12] {cid}: {baseline_pct:.2f}% → {merged_pct:.2f}%', flush=True)
    total_words = table.reference_words.sum()
    print('\n', table.round(2).to_string(index=False))
    print('\nPooled baseline cpWER:', round(100 * table.baseline_errors.sum() / total_words, 2))
    print('Pooled merged cpWER:', round(100 * table.merged_errors.sum() / total_words, 2))
    print('Clips improved:', int((table.delta_pp < 0).sum()), '/ 12')
    print('Saved locally and to Drive.')
    print('Exploratory result; no reference labels used in merging.')

def setup_diarizen_environment():
    import sys
    import shutil
    import subprocess
    from pathlib import Path
    base = Path('/content/Sarvam_Work')
    base.mkdir(parents=True, exist_ok=True)
    repo = base / 'DiariZen'
    environment = base / 'diarizen_env'

    def run(command, cwd=None):
        print('\nRunning:', ' '.join(map(str, command)), flush=True)
        subprocess.run(list(map(str, command)), cwd=str(cwd) if cwd else None, check=True)
    uv = shutil.which('uv')
    if uv:
        uv_command = [uv]
    else:
        run([sys.executable, '-m', 'pip', 'install', 'uv'])
        uv_command = [sys.executable, '-m', 'uv']
    if not repo.exists():
        run(['git', 'clone', '--recurse-submodules', 'https://github.com/BUTSpeechFIT/DiariZen.git', repo])
    run(['git', 'submodule', 'update', '--init', '--recursive'], cwd=repo)
    if not (environment / 'bin/python').exists():
        run(uv_command + ['venv', '--python', '3.11', '--seed', environment])
    python = environment / 'bin/python'
    run([python, '-m', 'pip', 'install', 'torch==2.8.0', 'torchaudio==2.8.0', 'torchvision==0.23.0', '--index-url', 'https://download.pytorch.org/whl/cu128'])
    constraints = base / 'diarizen_constraints.txt'
    constraints.write_text('torch==2.8.0\ntorchaudio==2.8.0\ntorchvision==0.23.0\nnumpy==1.26.4\n', encoding='utf-8')
    excluded = {'jupyterlab', 'pre-commit', 'pesq', 'pystoi', 'onnxruntime-gpu', 'openpyxl', 'flit'}
    requirements = []
    for line in (repo / 'requirements.txt').read_text().splitlines():
        requirement = line.split('#', 1)[0].strip()
        if not requirement:
            continue
        name = requirement.split('==')[0].strip().lower()
        if name not in excluded and requirement not in requirements:
            requirements.append(requirement)
    run([python, '-m', 'pip', 'install', '-c', constraints, *requirements])
    run([python, '-m', 'pip', 'install', '-c', constraints, '-e', repo / 'pyannote-audio', '-e', repo])
    run([python, '-c', "import torch, torchaudio; print('Torch:', torch.__version__); print('TorchAudio:', torchaudio.__version__); assert torch.cuda.is_available(); x = torch.ones((32,32), device='cuda'); print('GPU computation:', (x @ x)[0,0].item()); from diarizen.pipelines.inference import DiariZenPipeline; print('DiariZen import OK')"])
    print('\nDiariZen environment ready.')
    print('Python:', python)

def repair_diarizen_isolation():
    import os
    import subprocess
    from pathlib import Path
    base = Path('/content/Sarvam_Work')
    repo = base / 'DiariZen'
    python = base / 'diarizen_env/bin/python'
    constraints = base / 'diarizen_constraints.txt'
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME', 'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'

    def run(arguments):
        subprocess.run([str(python), '-I', *map(str, arguments)], env=env, cwd=str(base), check=True)
    excluded = {'jupyterlab', 'pre-commit', 'pesq', 'pystoi', 'onnxruntime-gpu', 'openpyxl', 'flit'}
    requirements = []
    for line in (repo / 'requirements.txt').read_text().splitlines():
        requirement = line.split('#', 1)[0].strip()
        if not requirement:
            continue
        name = requirement.split('==')[0].strip().lower()
        if name not in excluded and requirement not in requirements:
            requirements.append(requirement)
    run(['-m', 'pip', 'install', '-c', constraints, *requirements, '-e', repo / 'pyannote-audio', '-e', repo])
    run(['-c', '\n    import sys\n    import torch\n    import torchaudio\n\n    foreign = [\n        p for p in sys.path\n        if "python3.13/site-packages" in p\n    ]\n    assert not foreign, f"Foreign package paths remain: {foreign}"\n\n    print("Python:", sys.version)\n    print("Torch:", torch.__version__)\n    print("TorchAudio:", torchaudio.__version__)\n\n    x = torch.ones((32, 32), device="cuda")\n    print("GPU computation:", (x @ x)[0, 0].item())\n\n    from diarizen.pipelines.inference import DiariZenPipeline\n    print("DiariZen import OK")\n    '])
    print('\nRepair complete. No inference has run yet.')

def run_diarizen_subset(fs):
    import os
    import json
    import subprocess
    import textwrap
    from pathlib import Path
    root = Path('/content/Sarvam_Work')
    folder = root / 'results/diarizen_v2'
    folder.mkdir(parents=True, exist_ok=True)
    remote = 'Sarvam_Assignment/results/diarizen_v2'
    fs.makedirs(remote, exist_ok=True)
    selection_path = root / 'results/whisper_context_v1/selection_12.json'
    selected = json.loads(selection_path.read_text())
    clip_ids = [item['clip_id'] for item in selected]
    for cid in clip_ids:
        path = folder / f'{cid}.json'
        if not path.exists() and fs.exists(f'{remote}/{path.name}'):
            fs.get(f'{remote}/{path.name}', str(path))
        if not (root / 'audio' / f'{cid}.wav').exists():
            raise FileNotFoundError(f'Selected audio missing: {cid}')
    script = root / 'run_diarizen_subset.py'
    script.write_text(textwrap.dedent('\n                import json\n                import time\n                import math\n                import subprocess\n                from pathlib import Path\n                from importlib.metadata import version\n\n                import torch\n                from diarizen.pipelines.inference import DiariZenPipeline\n\n                root = Path("/content/Sarvam_Work")\n                folder = root / "results/diarizen_v2"\n                selected = json.loads(\n                    (root / "results/whisper_context_v1/selection_12.json")\n                    .read_text()\n                )\n                model_id = "BUT-FIT/diarizen-wavlm-large-s80-md-v2"\n\n                revision = subprocess.check_output(\n                    ["git", "rev-parse", "HEAD"],\n                    cwd=root / "DiariZen",\n                    text=True,\n                ).strip()\n\n                pending = []\n                for item in selected:\n                    cid = item["clip_id"]\n                    path = folder / f"{cid}.json"\n                    if path.exists():\n                        cached = json.loads(path.read_text())\n                        if (\n                            cached.get("clip_id") != cid\n                            or cached.get("model") != model_id\n                            or not isinstance(cached.get("turns"), list)\n                        ):\n                            raise ValueError(f"Unexpected cache: {cid}")\n                        print("SYNC_RESULT:" + cid, flush=True)\n                    else:\n                        pending.append(cid)\n\n                if pending:\n                    print("Loading DiariZen v2...", flush=True)\n                    pipeline = DiariZenPipeline.from_pretrained(model_id)\n\n                    for number, cid in enumerate(pending, 1):\n                        print(\n                            f"Running {number}/{len(pending)}: {cid}",\n                            flush=True,\n                        )\n                        started = time.perf_counter()\n                        with torch.inference_mode():\n                            prediction = pipeline(\n                                str(root / "audio" / f"{cid}.wav"),\n                                sess_name=cid,\n                            )\n                        torch.cuda.synchronize()\n                        elapsed = time.perf_counter() - started\n\n                        turns = []\n                        for segment, _, speaker in prediction.itertracks(\n                            yield_label=True\n                        ):\n                            start, end = float(segment.start), float(segment.end)\n                            if not (\n                                math.isfinite(start)\n                                and math.isfinite(end)\n                                and end > start\n                            ):\n                                raise ValueError("Invalid predicted interval")\n                            turns.append({\n                                "speaker": str(speaker),\n                                "start": start,\n                                "end": end,\n                            })\n\n                        payload = {\n                            "clip_id": cid,\n                            "model": model_id,\n                            "diarizen_code_revision": revision,\n                            "torch_version": torch.__version__,\n                            "pyannote_audio_version": version("pyannote.audio"),\n                            "runtime_s": elapsed,\n                            "speaker_count_source": "model_defaults",\n                            "turns": turns,\n                        }\n                        path = folder / f"{cid}.json"\n                        temporary = path.with_suffix(".json.tmp")\n                        temporary.write_text(\n                            json.dumps(payload, indent=2),\n                            encoding="utf-8",\n                        )\n                        temporary.replace(path)\n\n                        print(\n                            f"{cid}: {elapsed:.1f}s, "\n                            f"{len({t[\'speaker\'] for t in turns})} speakers",\n                            flush=True,\n                        )\n                        print("SYNC_RESULT:" + cid, flush=True)\n\n                print("DIARIZEN_SUBSET_COMPLETE", flush=True)\n            '), encoding='utf-8')
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    python = root / 'diarizen_env/bin/python'
    synced = set()
    with subprocess.Popen([str(python), '-I', '-u', str(script)], cwd=str(root), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        try:
            for line in process.stdout:
                message = line.rstrip()
                if message.startswith('SYNC_RESULT:'):
                    cid = message.split(':', 1)[1]
                    if cid not in clip_ids:
                        raise ValueError('Unexpected result identifier')
                    path = folder / f'{cid}.json'
                    fs.put(str(path), f'{remote}/{path.name}')
                    synced.add(cid)
                    print(f'Saved to Drive: {cid} ({len(synced)}/12)', flush=True)
                else:
                    print(message, flush=True)
            return_code = process.wait()
            if return_code:
                raise RuntimeError('DiariZen stopped. Completed predictions are saved; paste the error printed above.')
        except BaseException:
            if process.poll() is None:
                process.terminate()
            raise
    print(f'\nCompleted and synced: {len(synced)}/12')

def resume_diarizen_with_metadata_fix(fs):
    import os
    import json
    import subprocess
    from pathlib import Path
    root = Path('/content/Sarvam_Work')
    python = root / 'diarizen_env/bin/python'
    folder = root / 'results/diarizen_v2'
    remote = 'Sarvam_Assignment/results/diarizen_v2'
    fs.makedirs(remote, exist_ok=True)
    selected = json.loads((root / 'results/whisper_context_v1/selection_12.json').read_text())
    allowed_ids = {item['clip_id'] for item in selected}
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    launcher = '\n    import runpy\n    import torch\n    from torch.torch_version import TorchVersion\n    from pyannote.audio.core.task import Specifications, Problem, Resolution\n\n    torch.serialization.add_safe_globals([\n        TorchVersion,\n        Specifications,\n        Problem,\n        Resolution,\n    ])\n\n    runpy.run_path(\n        "/content/Sarvam_Work/run_diarizen_subset.py",\n        run_name="__main__",\n    )\n    '
    with subprocess.Popen([str(python), '-I', '-u', '-c', launcher], cwd=str(root), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        try:
            for line in process.stdout:
                message = line.rstrip()
                print(message, flush=True)
                if message.startswith('SYNC_RESULT:'):
                    cid = message.split(':', 1)[1]
                    if cid not in allowed_ids:
                        raise ValueError('Unexpected clip identifier')
                    path = folder / f'{cid}.json'
                    fs.put(str(path), f'{remote}/{path.name}')
                    print('Synced to Drive:', cid, flush=True)
            return_code = process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
            for cid in allowed_ids:
                path = folder / f'{cid}.json'
                if path.exists():
                    payload = json.loads(path.read_text())
                    if payload.get('model') == 'BUT-FIT/diarizen-wavlm-large-s80-md-v2':
                        fs.put(str(path), f'{remote}/{path.name}')
    if return_code:
        raise RuntimeError('DiariZen stopped; paste the underlying error above.')
    print('\nDiariZen subset completed and synced.')

def score_diarization_subset(fs):
    import os
    import json
    import subprocess
    import textwrap
    from pathlib import Path
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    output = results / 'diarization_subset12'
    output.mkdir(parents=True, exist_ok=True)
    selected = json.loads((results / 'whisper_context_v1/selection_12.json').read_text())
    for item in selected:
        cid = item['clip_id']
        for local, remote_path in ((results / f'{cid}.community1.json', f'Sarvam_Assignment/results/community1/{cid}.community1.json'), (results / 'diarizen_v2' / f'{cid}.json', f'Sarvam_Assignment/results/diarizen_v2/{cid}.json')):
            if not local.exists():
                local.parent.mkdir(parents=True, exist_ok=True)
                fs.get(remote_path, str(local))
    script = root / 'score_diarization_subset12.py'
    script.write_text(textwrap.dedent('\n                import json\n                import math\n                from pathlib import Path\n\n                import pandas as pd\n                import soundfile as sf\n                from pyannote.core import Annotation, Segment, Timeline\n                from pyannote.metrics.diarization import (\n                    DiarizationErrorRate, JaccardErrorRate,\n                )\n\n                root = Path("/content/Sarvam_Work")\n                results = root / "results"\n                output = results / "diarization_subset12"\n                selected = json.loads(\n                    (results / "whisper_context_v1/selection_12.json")\n                    .read_text()\n                )\n                gt = json.loads(\n                    (root / "data/ground_truth.json")\n                    .read_text(encoding="utf-8")\n                )\n\n                def annotation(turns, cid, duration, strict=False):\n                    result = Annotation(uri=cid)\n                    invalid = 0\n                    for index, turn in enumerate(turns):\n                        start = float(turn["start"])\n                        end = float(turn["end"])\n                        if not (\n                            math.isfinite(start)\n                            and math.isfinite(end)\n                            and end > start\n                        ):\n                            if strict:\n                                raise ValueError(f"Invalid prediction: {cid}")\n                            invalid += 1\n                            continue\n                        start = max(0.0, start)\n                        end = min(duration, end)\n                        if end > start:\n                            result[Segment(start, end), index] = str(\n                                turn["speaker"]\n                            )\n                    return result.support(), invalid\n\n                rows = []\n                summaries = []\n\n                for model in ("community1", "diarizen_v2"):\n                    der = DiarizationErrorRate(\n                        collar=0.0, skip_overlap=False\n                    )\n                    jer = JaccardErrorRate(\n                        collar=0.0, skip_overlap=False\n                    )\n                    model_rows = []\n\n                    for item in selected:\n                        cid = item["clip_id"]\n                        duration = sf.info(\n                            str(root / "audio" / f"{cid}.wav")\n                        ).duration\n                        ref, invalid = annotation(\n                            gt[cid]["turns"], cid, duration\n                        )\n                        path = (\n                            results / f"{cid}.community1.json"\n                            if model == "community1"\n                            else results / "diarizen_v2" / f"{cid}.json"\n                        )\n                        payload = json.loads(path.read_text())\n                        hyp, _ = annotation(\n                            payload["turns"], cid, duration, strict=True\n                        )\n                        uem = Timeline([Segment(0, duration)])\n\n                        details = der(\n                            ref, hyp, uem=uem, detailed=True\n                        )\n                        jer_value = jer(ref, hyp, uem=uem)\n                        row = {\n                            "clip_id": cid,\n                            "model": model,\n                            "DER_pct": 100 * details[\n                                "diarization error rate"\n                            ],\n                            "JER_pct": 100 * jer_value,\n                            "reference_speakers": len(ref.labels()),\n                            "predicted_speakers": len(hyp.labels()),\n                            "speaker_count_correct": (\n                                len(ref.labels()) == len(hyp.labels())\n                            ),\n                            "speaker_count_abs_error": abs(\n                                len(ref.labels()) - len(hyp.labels())\n                            ),\n                            "missed_s": details["missed detection"],\n                            "false_alarm_s": details["false alarm"],\n                            "confusion_s": details["confusion"],\n                            "reference_speaker_s": details["total"],\n                            "invalid_reference_turns": invalid,\n                        }\n                        rows.append(row)\n                        model_rows.append(row)\n\n                    frame = pd.DataFrame(model_rows)\n                    total = frame.reference_speaker_s.sum()\n                    summaries.append({\n                        "model": model,\n                        "clips": len(frame),\n                        "pooled_DER_pct": 100 * abs(der),\n                        "speaker_weighted_JER_pct": 100 * abs(jer),\n                        "macro_DER_pct": frame.DER_pct.mean(),\n                        "macro_JER_pct": frame.JER_pct.mean(),\n                        "speaker_count_accuracy_pct": (\n                            100 * frame.speaker_count_correct.mean()\n                        ),\n                        "speaker_count_MAE": (\n                            frame.speaker_count_abs_error.mean()\n                        ),\n                        "missed_contribution_pct": (\n                            100 * frame.missed_s.sum() / total\n                        ),\n                        "false_alarm_contribution_pct": (\n                            100 * frame.false_alarm_s.sum() / total\n                        ),\n                        "confusion_contribution_pct": (\n                            100 * frame.confusion_s.sum() / total\n                        ),\n                    })\n\n                table = pd.DataFrame(rows)\n                summary = pd.DataFrame(summaries)\n                table.to_csv(output / "per_clip.csv", index=False)\n                summary.to_csv(output / "summary.csv", index=False)\n\n                print("\\nMATCHED-SUBSET SUMMARY:")\n                print(summary.round(2).to_string(index=False))\n                print("\\nPER-CLIP DER:")\n                print(table.pivot(\n                    index="clip_id", columns="model", values="DER_pct"\n                ).round(2).to_string())\n                print("\\nZero collar; overlap included.")\n                print("References cropped to audio; malformed intervals omitted.")\n            '), encoding='utf-8')
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    subprocess.run([str(root / 'diarizen_env/bin/python'), '-I', '-u', str(script)], env=env, cwd=str(root), check=True)
    remote = 'Sarvam_Assignment/results/diarization_subset12'
    fs.makedirs(remote, exist_ok=True)
    for name in ('per_clip.csv', 'summary.csv'):
        fs.put(str(output / name), f'{remote}/{name}')
    print('\nComparison saved locally and to Drive.')

def complete_diarizen_benchmark(fs):
    import os
    import json
    import zipfile
    import subprocess
    from pathlib import Path
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    folder = results / 'diarizen_v2'
    folder.mkdir(parents=True, exist_ok=True)
    remote = 'Sarvam_Assignment/results/diarizen_v2'
    fs.makedirs(remote, exist_ok=True)
    python = root / 'diarizen_env/bin/python'

    def restore(local, source):
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            fs.get(source, str(local))
    manifest_path = results / 'asr_chunk_manifest.json'
    restore(manifest_path, 'Sarvam_Assignment/results/asr_chunk_manifest.json')
    manifest = json.loads(manifest_path.read_text())
    clip_ids = sorted({chunk['clip_id'] for chunk in manifest})
    assert len(clip_ids) == 99, f'Expected 99 clips, got {len(clip_ids)}'
    for cid in clip_ids:
        path = folder / f'{cid}.json'
        if not path.exists() and fs.exists(f'{remote}/{path.name}'):
            fs.get(f'{remote}/{path.name}', str(path))
        restore(results / f'{cid}.community1.json', f'Sarvam_Assignment/results/community1/{cid}.community1.json')
    audio_dir = root / 'audio'
    audio_dir.mkdir(exist_ok=True)
    missing = [cid for cid in clip_ids if not (audio_dir / f'{cid}.wav').exists()]
    if missing:
        archive_path = root / 'audio.zip'
        restore(archive_path, 'Sarvam_Assignment/audio.zip')
        with zipfile.ZipFile(archive_path) as archive:
            by_name = {}
            for name in archive.namelist():
                if name.startswith('__MACOSX/') or name.endswith('/'):
                    continue
                by_name.setdefault(Path(name).name, []).append(name)
            for cid in missing:
                matches = by_name.get(f'{cid}.wav', [])
                if len(matches) != 1:
                    raise ValueError(f'Missing/ambiguous WAV: {cid}')
                (audio_dir / f'{cid}.wav').write_bytes(archive.read(matches[0]))
    selection = [{'clip_id': cid} for cid in clip_ids]
    selection_path = folder / 'selection_99.json'
    selection_path.write_text(json.dumps(selection, indent=2), encoding='utf-8')
    fs.put(str(selection_path), f'{remote}/selection_99.json')
    original_runner = root / 'run_diarizen_subset.py'
    original_scorer = root / 'score_diarization_subset12.py'
    for path in (python, original_runner, original_scorer):
        if not path.exists():
            raise FileNotFoundError(f'Required setup file missing: {path}')
    old_selection = 'whisper_context_v1/selection_12.json'
    new_selection = 'diarizen_v2/selection_99.json'
    runner_source = original_runner.read_text(encoding='utf-8')
    if old_selection not in runner_source:
        raise ValueError('Unexpected inference script; stopping safely.')
    full_runner = root / 'run_diarizen_all99.py'
    full_runner.write_text(runner_source.replace(old_selection, new_selection), encoding='utf-8')
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    launcher = f'\n    import runpy\n    import torch\n    from torch.torch_version import TorchVersion\n    from pyannote.audio.core.task import Specifications, Problem, Resolution\n\n    torch.serialization.add_safe_globals([\n        TorchVersion, Specifications, Problem, Resolution,\n    ])\n    runpy.run_path({str(full_runner)!r}, run_name="__main__")\n    '
    completed = set()
    print('Running DiariZen on 99 clips; completed predictions are reused.', flush=True)
    with subprocess.Popen([str(python), '-I', '-u', '-c', launcher], cwd=str(root), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        try:
            for line in process.stdout:
                message = line.rstrip()
                if message.startswith('SYNC_RESULT:'):
                    cid = message.split(':', 1)[1]
                    if cid not in clip_ids:
                        raise ValueError('Unexpected clip identifier')
                    path = folder / f'{cid}.json'
                    fs.put(str(path), f'{remote}/{path.name}')
                    completed.add(cid)
                    print(f'Saved to Drive: {len(completed)}/99 — {cid}', flush=True)
                else:
                    print(message, flush=True)
            return_code = process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
            for cid in clip_ids:
                path = folder / f'{cid}.json'
                if path.exists():
                    fs.put(str(path), f'{remote}/{path.name}')
    if return_code:
        raise RuntimeError('Inference stopped; completed predictions are saved. Paste the underlying error.')
    for cid in clip_ids:
        payload = json.loads((folder / f'{cid}.json').read_text(encoding='utf-8'))
        assert payload['clip_id'] == cid
        assert payload['model'] == 'BUT-FIT/diarizen-wavlm-large-s80-md-v2'
    print('\nAll 99 DiariZen predictions verified. Scoring both models...', flush=True)
    scorer_source = original_scorer.read_text(encoding='utf-8')
    if old_selection not in scorer_source:
        raise ValueError('Unexpected scoring script; stopping safely.')
    scoring_dir = results / 'diarization_all99'
    scoring_dir.mkdir(exist_ok=True)
    full_scorer = root / 'score_diarization_all99.py'
    full_scorer.write_text(scorer_source.replace(old_selection, new_selection).replace('diarization_subset12', 'diarization_all99'), encoding='utf-8')
    subprocess.run([str(python), '-I', '-u', str(full_scorer)], cwd=str(root), env=env, check=True)
    score_remote = 'Sarvam_Assignment/results/diarization_all99'
    fs.makedirs(score_remote, exist_ok=True)
    for name in ('per_clip.csv', 'summary.csv'):
        fs.put(str(scoring_dir / name), f'{score_remote}/{name}')
    print('\nDONE: both diarizers scored on 99 clips.')
    print('Predictions and comparison tables saved to Drive.')

def run_diarizen_saaras_subset(fs):
    import io
    import os
    import re
    import json
    import math
    import time
    import unicodedata
    from pathlib import Path
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor
    import requests
    import soundfile as sf
    import pandas as pd
    from meeteval.wer.wer.cp import cp_word_error_rate
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    folder = results / 'diarizen_sarvam_subset12_v1'
    folder.mkdir(parents=True, exist_ok=True)
    remote = 'Sarvam_Assignment/results/diarizen_sarvam_subset12_v1'
    fs.makedirs(remote, exist_ok=True)

    def restore(local, source):
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            fs.get(source, str(local))

    def save(payload, path):
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)
        fs.put(str(path), f'{remote}/{path.name}')
    selection_path = results / 'whisper_context_v1/selection_12.json'
    restore(selection_path, 'Sarvam_Assignment/results/whisper_context_v1/selection_12.json')
    selected = json.loads(selection_path.read_text())
    assert len({item['clip_id'] for item in selected}) == 12
    gt = json.loads((root / 'data/ground_truth.json').read_text(encoding='utf-8'))

    def identity(chunk):
        return (int(chunk['start_sample']), int(chunk['end_sample']))
    plans = []
    new_requests = []
    for item in selected:
        cid = item['clip_id']
        diar_path = results / 'diarizen_v2' / f'{cid}.json'
        baseline_path = results / 'sarvam_subset12_v1' / f'{cid}.json'
        restore(diar_path, f'Sarvam_Assignment/results/diarizen_v2/{cid}.json')
        restore(baseline_path, f'Sarvam_Assignment/results/sarvam_subset12_v1/{cid}.json')
        diar = json.loads(diar_path.read_text())
        baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
        assert baseline['complete'], f'Incomplete baseline: {cid}'
        wav_path = root / 'audio' / f'{cid}.wav'
        info = sf.info(str(wav_path))
        assert info.samplerate == 16000 and info.channels == 1
        chunks = []
        for turn_index, turn in enumerate(diar['turns']):
            first = max(0, round(float(turn['start']) * 16000))
            last = min(info.frames, round(float(turn['end']) * 16000))
            for chunk_index, start in enumerate(range(first, last, 25 * 16000)):
                end = min(start + 25 * 16000, last)
                chunks.append({'chunk_id': f'{cid}.dz.t{turn_index:05d}.c{chunk_index:03d}', 'clip_id': cid, 'turn_index': turn_index, 'chunk_index': chunk_index, 'speaker': turn['speaker'], 'start_sample': start, 'end_sample': end, 'start': start / 16000, 'end': end / 16000})
        reusable = {identity(chunk): chunk for chunk in baseline['chunks']}
        path = folder / f'{cid}.json'
        restore_source = f'{remote}/{path.name}'
        if not path.exists() and fs.exists(restore_source):
            fs.get(restore_source, str(path))
        payload = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'clip_id': cid, 'diarization_model': 'BUT-FIT/diarizen-wavlm-large-s80-md-v2', 'asr_model': 'saaras:v4', 'strategy': 'diarizen_turns_max25s_v1', 'settings': {'mode': 'transcribe', 'language_code': 'unknown'}, 'chunks': [], 'complete': False}
        assert payload['strategy'] == 'diarizen_turns_max25s_v1'
        assert payload['clip_id'] == cid
        expected = {c['chunk_id'] for c in chunks}
        completed_ids = [c['chunk_id'] for c in payload['chunks']]
        assert len(completed_ids) == len(set(completed_ids))
        done = set(completed_ids)
        assert done <= expected
        pending = []
        for chunk in chunks:
            if chunk['chunk_id'] in done:
                continue
            cached = reusable.get(identity(chunk))
            if cached is not None:
                payload['chunks'].append({**chunk, 'text': cached['text'], 'detected_language': cached.get('detected_language'), 'source': 'identical_audio_reused'})
                done.add(chunk['chunk_id'])
            else:
                pending.append(chunk)
                new_requests.append(chunk)
        plans.append({'cid': cid, 'path': path, 'payload': payload, 'pending': pending, 'expected': expected, 'baseline': baseline})
    estimate = sum((max(1, math.ceil(c['end'] - c['start'])) for c in new_requests)) / 3600 * 30
    print('New API requests:', len(new_requests), flush=True)
    print(f'Estimated new-call cost: ₹{estimate:.2f}', flush=True)
    print('Assumes ₹30/hour; excludes taxes/retries.', flush=True)
    if estimate > 15:
        raise RuntimeError('Estimate exceeds ₹15. No API calls made.')
    key = os.environ.get('SARVAM_API_KEY')
    if new_requests and (not key):
        raise RuntimeError('SARVAM_API_KEY is missing from Secrets.')
    for number, plan in enumerate(plans, 1):
        cid = plan['cid']
        payload = plan['payload']
        pending = plan['pending']
        if pending:
            audio, sr = sf.read(str(root / 'audio' / f'{cid}.wav'), dtype='float32')
            assert sr == 16000 and audio.ndim == 1

            def transcribe(chunk):
                try:
                    buffer = io.BytesIO()
                    sf.write(buffer, audio[chunk['start_sample']:chunk['end_sample']], sr, format='WAV', subtype='PCM_16')
                    buffer.seek(0)
                    started = time.perf_counter()
                    response = requests.post('https://api.sarvam.ai/speech-to-text', headers={'api-subscription-key': key}, data={'model': 'saaras:v4', 'mode': 'transcribe', 'language_code': 'unknown'}, files={'file': ('chunk.wav', buffer, 'audio/wav')}, timeout=(15, 120))
                    if not response.ok:
                        return (None, f'HTTP {response.status_code}: {response.text[:800]}')
                    answer = response.json()
                    if not isinstance(answer.get('transcript'), str):
                        return (None, 'Missing transcript')
                    return ({**chunk, 'text': answer['transcript'], 'detected_language': answer.get('language_code'), 'runtime_s': time.perf_counter() - started, 'source': 'new_api_call', 'raw_response': answer}, None)
                except Exception as error:
                    return (None, f'{type(error).__name__}: {error}')
            with ThreadPoolExecutor(max_workers=2) as pool:
                for offset in range(0, len(pending), 2):
                    responses = list(pool.map(transcribe, pending[offset:offset + 2]))
                    errors = []
                    for answer, error in responses:
                        if error:
                            errors.append(error)
                        else:
                            payload['chunks'].append(answer)
                    payload['chunks'].sort(key=lambda c: (c['turn_index'], c['chunk_index']))
                    save(payload, plan['path'])
                    if errors:
                        raise RuntimeError('Successful calls saved; stopped without retries.\n' + '\n'.join(errors))
                    if offset % 20 == 0:
                        print(f"[{number}/12] {cid}: {len(payload['chunks'])}/{len(plan['expected'])} chunks saved", flush=True)
        actual = [c['chunk_id'] for c in payload['chunks']]
        assert len(actual) == len(set(actual))
        assert set(actual) == plan['expected']
        payload['complete'] = True
        save(payload, plan['path'])
        print(f'[{number}/12] Complete: {cid}', flush=True)

    def streams(turns, remove_parentheses):
        grouped = defaultdict(list)
        for turn in sorted(turns, key=lambda t: (t['start'], t['end'])):
            text = unicodedata.normalize('NFC', turn.get('text', '')).casefold()
            text = re.sub('<\\s*(?:noise|unintelligible)\\s*>', ' ', text, flags=re.IGNORECASE)
            if remove_parentheses:
                text = re.sub('\\([^()]*\\)', ' ', text)
            text = ''.join((' ' if unicodedata.category(c).startswith('P') else c for c in text))
            text = ' '.join(text.split())
            if text:
                grouped[turn['speaker']].append(text)
        return {speaker: ' '.join(parts) for speaker, parts in grouped.items()}
    rows = []
    for plan in plans:
        cid = plan['cid']
        for model, turns in (('Community1 + Saaras', plan['baseline']['chunks']), ('DiariZen + Saaras', plan['payload']['chunks'])):
            for policy, remove_parentheses in (('literal', False), ('without_parenthesized_text', True)):
                score = cp_word_error_rate(streams(gt[cid]['turns'], remove_parentheses), streams(turns, remove_parentheses), reference_sort=False, hypothesis_sort=False)
                rows.append({'clip_id': cid, 'model': model, 'normalization': policy, 'reference_words': score.length, 'errors': score.errors, 'substitutions': score.substitutions, 'deletions': score.deletions, 'insertions': score.insertions, 'cpWER_pct': 100 * score.errors / score.length if score.length else None})
    table = pd.DataFrame(rows)
    summaries = []
    for (model, policy), group in table.groupby(['model', 'normalization']):
        summaries.append({'model': model, 'normalization': policy, 'clips': len(group), 'pooled_cpWER_pct': 100 * group.errors.sum() / group.reference_words.sum(), 'macro_cpWER_pct': group.cpWER_pct.mean()})
    summary = pd.DataFrame(summaries)
    for name, frame in (('comparison_per_clip.csv', table), ('comparison_summary.csv', summary)):
        path = folder / name
        frame.to_csv(path, index=False)
        fs.put(str(path), f'{remote}/{name}')
    print('\nSUMMARY:')
    print(summary.round(2).to_string(index=False))
    print('\nPER CLIP — without parenthesized text:')
    print(table[table.normalization.eq('without_parenthesized_text')].pivot(index='clip_id', columns='model', values='cpWER_pct').round(2).to_string())
    print('\nAll predictions and scores saved to Drive.')

def compute_cached_wder(fs):
    import json
    import re
    import unicodedata
    from pathlib import Path
    from collections import defaultdict
    import numpy as np
    import pandas as pd
    from scipy.optimize import linear_sum_assignment
    from jiwer import process_words
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    output = results / 'wder_results'
    output.mkdir(parents=True, exist_ok=True)
    remote = 'Sarvam_Assignment/results/wder_results'
    fs.makedirs(remote, exist_ok=True)

    def read_json(path, remote_path=None):
        if not path.exists():
            if remote_path is None:
                raise FileNotFoundError(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fs.get(remote_path, str(path))
        return json.loads(path.read_text(encoding='utf-8'))
    gt = read_json(root / 'data/ground_truth.json')
    selection = read_json(results / 'whisper_context_v1/selection_12.json', 'Sarvam_Assignment/results/whisper_context_v1/selection_12.json')
    subset_ids = [item['clip_id'] for item in selection]
    manifest = read_json(results / 'asr_chunk_manifest.json', 'Sarvam_Assignment/results/asr_chunk_manifest.json')
    full_ids = sorted({chunk['clip_id'] for chunk in manifest})

    def tokens_and_speakers(turns, remove_parentheses):
        words, speakers = ([], [])
        for turn in sorted(turns, key=lambda t: (t['start'], t['end'], t.get('turn_index', 0), t.get('chunk_index', 0))):
            text = unicodedata.normalize('NFC', turn.get('text', '')).casefold()
            text = re.sub('<\\s*(?:noise|unintelligible)\\s*>', ' ', text, flags=re.IGNORECASE)
            if remove_parentheses:
                text = re.sub('\\([^()]*\\)', ' ', text)
            text = ''.join((' ' if unicodedata.category(c).startswith('P') else c for c in text))
            tokens = text.split()
            words.extend(tokens)
            speakers.extend([str(turn['speaker'])] * len(tokens))
        return (words, speakers)

    def measure(ref_words, ref_speakers, hyp_words, hyp_speakers):
        assert len(ref_words) == len(ref_speakers)
        assert len(hyp_words) == len(hyp_speakers)
        if not ref_words:
            raise ValueError('No reference words')
        if not hyp_words:
            return {'reference_words': len(ref_words), 'hypothesis_words': 0, 'aligned_correct_words': 0, 'wrong_speaker_words': 0, 'WDER_pct': None, 'alignment_coverage_pct': 0.0, 'chronological_WER_pct': 100.0}
        alignment = process_words(' '.join(ref_words), ' '.join(hyp_words))
        matching_pairs = []
        for block in alignment.alignments[0]:
            if block.type == 'equal':
                for ri, hi in zip(range(block.ref_start_idx, block.ref_end_idx), range(block.hyp_start_idx, block.hyp_end_idx)):
                    matching_pairs.append((ref_speakers[ri], hyp_speakers[hi]))
        correct_words = len(matching_pairs)
        correctly_attributed = 0
        if correct_words:
            ref_labels = sorted({r for r, _ in matching_pairs})
            hyp_labels = sorted({h for _, h in matching_pairs})
            ref_index = {s: i for i, s in enumerate(ref_labels)}
            hyp_index = {s: i for i, s in enumerate(hyp_labels)}
            counts = np.zeros((len(ref_labels), len(hyp_labels)), dtype=np.int64)
            for ref_label, hyp_label in matching_pairs:
                counts[ref_index[ref_label], hyp_index[hyp_label]] += 1
            row_indices, col_indices = linear_sum_assignment(-counts)
            correctly_attributed = int(counts[row_indices, col_indices].sum())
        wrong = correct_words - correctly_attributed
        return {'reference_words': len(ref_words), 'hypothesis_words': len(hyp_words), 'aligned_correct_words': correct_words, 'wrong_speaker_words': wrong, 'WDER_pct': 100 * wrong / correct_words if correct_words else None, 'alignment_coverage_pct': 100 * correct_words / len(ref_words), 'chronological_WER_pct': 100 * alignment.wer}
    test = measure(['one', 'two', 'three', 'four'], ['A', 'A', 'B', 'B'], ['one', 'two', 'three', 'four'], ['Y', 'Y', 'X', 'X'])
    assert test['WDER_pct'] == 0
    test = measure(['one', 'two', 'three', 'four'], ['A', 'A', 'B', 'B'], ['one', 'two', 'three', 'four'], ['X', 'Y', 'Y', 'Y'])
    assert test['WDER_pct'] == 25
    test = measure(['one'], ['A'], [], [])
    assert test['WDER_pct'] is None
    print('WDER checks passed.', flush=True)
    variants = [('Community1 + Whisper', 'whisper_chunked_v1', 'chunks', full_ids), ('Community1 + Saaras', 'sarvam_subset12_v1', 'chunks', subset_ids), ('DiariZen + Saaras', 'diarizen_sarvam_subset12_v1', 'chunks', subset_ids), ('Whisper continuous', 'whisper_context_v1', 'words', subset_ids), ('Community1 + Saaras merged', 'sarvam_merged_v1', 'chunks', subset_ids)]
    rows = []
    for model, directory, field, clip_ids in variants:
        print(f'\nScoring {model}: {len(clip_ids)} clips', flush=True)
        for index, cid in enumerate(clip_ids, 1):
            payload = read_json(results / directory / f'{cid}.json', f'Sarvam_Assignment/results/{directory}/{cid}.json')
            assert payload['clip_id'] == cid
            if 'complete' in payload:
                assert payload['complete'], f'Incomplete cache: {cid}'
            for policy, remove_parentheses in (('literal', False), ('without_parenthesized_text', True)):
                rw, rs = tokens_and_speakers(gt[cid]['turns'], remove_parentheses)
                hw, hs = tokens_and_speakers(payload[field], remove_parentheses)
                metrics = measure(rw, rs, hw, hs)
                scopes = ['all99'] if len(clip_ids) == 99 else ['matched12']
                if len(clip_ids) == 99 and cid in subset_ids:
                    scopes.append('matched12')
                for scope in scopes:
                    rows.append({'clip_id': cid, 'model': model, 'scope': scope, 'normalization': policy, **metrics})
            if index % 10 == 0 or index == len(clip_ids):
                print(f'  {index}/{len(clip_ids)} scored', flush=True)
    table = pd.DataFrame(rows)
    summaries = []
    for (model, scope, policy), group in table.groupby(['model', 'scope', 'normalization']):
        aligned = int(group.aligned_correct_words.sum())
        wrong = int(group.wrong_speaker_words.sum())
        reference_words = int(group.reference_words.sum())
        summaries.append({'model': model, 'scope': scope, 'normalization': policy, 'clips': len(group), 'pooled_WDER_pct': 100 * wrong / aligned if aligned else None, 'macro_WDER_pct': group.WDER_pct.mean() if group.WDER_pct.notna().any() else None, 'alignment_coverage_pct': 100 * aligned / reference_words, 'aligned_correct_words': aligned, 'wrong_speaker_words': wrong, 'clips_without_aligned_words': int(group.aligned_correct_words.eq(0).sum())})
    summary = pd.DataFrame(summaries)
    for name, frame in (('per_clip.csv', table), ('summary.csv', summary)):
        path = output / name
        frame.to_csv(path, index=False)
        fs.put(str(path), f'{remote}/{name}')
    definition = {'metric': 'WDER_correctly_recognized_words', 'alignment': 'Speaker-independent Levenshtein alignment of chronologically concatenated text', 'mapping': 'Per-recording one-to-one speaker mapping maximizing correctly attributed equal-word alignments', 'numerator': 'Equal-aligned words with wrong mapped speaker', 'denominator': 'All equal-aligned words', 'zero_denominator': 'Undefined, not zero', 'limitations': ['Turn order during overlap is ambiguous without reference word times', 'Repeated words may have multiple equally valid alignments', 'Recognition errors excluded; report cpWER and alignment coverage', 'Full supplied reference text retained, including boundary overruns']}
    definition_path = output / 'metric_definition.json'
    definition_path.write_text(json.dumps(definition, indent=2), encoding='utf-8')
    fs.put(str(definition_path), f'{remote}/{definition_path.name}')
    print('\nSUMMARY — without parenthesized text:')
    print(summary[summary.normalization.eq('without_parenthesized_text')].round(2).to_string(index=False))
    print('\nBoth normalization policies saved locally and to Drive.')
    print('WDER is undefined when no words align correctly.')

def repair_pixit_import():
    import os
    import subprocess
    from pathlib import Path
    root = Path('/content/Sarvam_Work')
    python = root / 'pixit_env/bin/python'
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    subprocess.run([str(python), '-I', '-m', 'pip', 'install', 'setuptools==80.9.0'], env=env, check=True)
    subprocess.run([str(python), '-I', '-c', '\n    import pkg_resources\n    import torch\n    from pyannote.audio.pipelines.speech_separation import SpeechSeparation\n    print("PixIT import OK")\n    print("GPU:", torch.cuda.get_device_name(0))\n    '], env=env, check=True)

def setup_pixit():
    import os
    import sys
    import shutil
    import subprocess
    from pathlib import Path
    import requests
    token = os.environ.get('HF_TOKEN')
    if not token:
        raise RuntimeError('HF_TOKEN is missing from Molab Secrets.')
    checks = (('pipeline', 'https://huggingface.co/pyannote/speech-separation-ami-1.0/resolve/main/config.yaml'), ('separation model', 'https://huggingface.co/pyannote/separation-ami-1.0/resolve/main/pytorch_model.bin'))
    for label, url in checks:
        response = requests.head(url, headers={'Authorization': f'Bearer {token}'}, allow_redirects=True, timeout=30)
        if response.status_code != 200:
            raise RuntimeError(f'Cannot access {label}: HTTP {response.status_code}. Check the model access conditions and token permissions.')
        print(f'Access confirmed: {label}', flush=True)
    root = Path('/content/Sarvam_Work')
    environment = root / 'pixit_env'
    python = environment / 'bin/python'
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME', 'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'

    def run(command):
        print('\n', ' '.join(map(str, command)), flush=True)
        subprocess.run(list(map(str, command)), env=env, cwd=str(root), check=True)
    uv = shutil.which('uv')
    if uv:
        uv_command = [uv]
    else:
        run([sys.executable, '-m', 'pip', 'install', 'uv'])
        uv_command = [sys.executable, '-m', 'uv']
    if not python.exists():
        run(uv_command + ['venv', '--python', '3.11', '--seed', environment])
    constraints = root / 'pixit_constraints.txt'
    constraints.write_text('torch==2.8.0\ntorchaudio==2.8.0\ntorchvision==0.23.0\nnumpy==1.26.4\npyannote.core==5.0.0\npyannote.database==5.1.3\npyannote.metrics==3.2.1\npyannote.pipeline==3.0.1\nhuggingface-hub==0.36.0\n', encoding='utf-8')
    run([python, '-I', '-m', 'pip', 'install', 'torch==2.8.0', 'torchaudio==2.8.0', 'torchvision==0.23.0', '--index-url', 'https://download.pytorch.org/whl/cu128'])
    run([python, '-I', '-m', 'pip', 'install', '-c', constraints, 'pyannote.audio[separation]==3.3.2', 'soundfile'])
    run([python, '-I', '-c', '\n    import sys\n    import torch\n    from importlib.metadata import version\n\n    assert not any(\n        "python3.13/site-packages" in p for p in sys.path\n    )\n    x = torch.ones((32, 32), device="cuda")\n    print("GPU computation:", (x @ x)[0, 0].item())\n\n    from pyannote.audio.pipelines.speech_separation import SpeechSeparation\n    print("pyannote.audio:", version("pyannote.audio"))\n    print("PixIT separation import OK")\n    '])
    print('\nSetup passed. No separation or API calls have run yet.')

def repair_pixit_speechbrain():
    import os
    import subprocess
    from pathlib import Path
    python = Path('/content/Sarvam_Work/pixit_env/bin/python')
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    subprocess.run([str(python), '-I', '-m', 'pip', 'install', '--no-deps', 'speechbrain==1.0.3'], env=env, check=True)
    print('SpeechBrain pinned. Rerun test_pixit_separation(fs).')

def fix_pixit_empty_gaps():
    import os
    import subprocess
    from pathlib import Path
    python = Path('/content/Sarvam_Work/pixit_env/bin/python')
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    patch = '\n    from importlib.metadata import distribution\n\n    path = distribution("pyannote.audio").locate_file(\n        "pyannote/audio/pipelines/speech_separation.py"\n    )\n    source = path.read_text()\n    old = "np.concatenate(remaining_zeros)"\n    new = (\n        "(np.concatenate(remaining_zeros) if remaining_zeros "\n        "else np.empty(0, dtype=np.intp))"\n    )\n\n    if new in source:\n        print("Empty-gap patch already applied.")\n    else:\n        if source.count(old) != 1:\n            raise RuntimeError("Unexpected source; patch not applied.")\n        updated = source.replace(old, new)\n        compile(updated, str(path), "exec")\n        backup = path.with_suffix(".py.original")\n        if not backup.exists():\n            backup.write_text(source)\n        path.write_text(updated)\n        print("Empty-gap patch applied.")\n    '
    subprocess.run([str(python), '-I', '-c', patch], env=env, check=True)

def test_pixit_separation(fs):
    import os
    import json
    import subprocess
    import textwrap
    from pathlib import Path
    import soundfile as sf
    from IPython.display import Audio, display
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    folder = results / 'pixit_smoke'
    folder.mkdir(parents=True, exist_ok=True)
    selected = json.loads((results / 'whisper_context_v1/selection_12.json').read_text())
    regions = []
    for item in selected:
        cid = item['clip_id']
        turns = json.loads((results / f'{cid}.community1.json').read_text())['turns']
        duration = sf.info(str(root / 'audio' / f'{cid}.wav')).duration
        bounds = sorted({max(0.0, min(duration, float(value))) for turn in turns for value in (turn['start'], turn['end'])})
        local_regions = []
        for start, end in zip(bounds, bounds[1:]):
            midpoint = (start + end) / 2
            active = {turn['speaker'] for turn in turns if turn['start'] <= midpoint < turn['end']}
            if len(active) >= 2:
                if local_regions and abs(local_regions[-1][1] - start) < 1e-06:
                    local_regions[-1][1] = end
                else:
                    local_regions.append([start, end])
        regions.extend(((end - start, cid, start, end, duration) for start, end in local_regions))
    if not regions:
        raise RuntimeError('No predicted overlap found in the 12 clips.')
    _, cid, overlap_start, overlap_end, duration = max(regions)
    center = (overlap_start + overlap_end) / 2
    window_start = max(0.0, center - 10)
    window_end = min(duration, window_start + 20)
    audio, sr = sf.read(str(root / 'audio' / f'{cid}.wav'), start=round(window_start * 16000), stop=round(window_end * 16000), dtype='float32')
    assert sr == 16000 and audio.ndim == 1
    sf.write(folder / 'mixture.wav', audio, sr, subtype='PCM_16')
    selection = {'clip_id': cid, 'window_start': window_start, 'window_end': window_end, 'predicted_overlap_start': overlap_start, 'predicted_overlap_end': overlap_end, 'selection': 'longest predicted overlap in exploratory subset'}
    (folder / 'selection.json').write_text(json.dumps(selection, indent=2))
    print(json.dumps(selection, indent=2), flush=True)
    script = folder / 'separate.py'
    script.write_text(textwrap.dedent('\n            import os\n            import json\n            import time\n            from pathlib import Path\n\n            import numpy as np\n            import soundfile as sf\n            import torch\n            from torch.torch_version import TorchVersion\n            from pyannote.audio import Pipeline\n            from pyannote.audio.core.task import (\n                Specifications, Problem, Resolution,\n            )\n\n            torch.serialization.add_safe_globals([\n                TorchVersion, Specifications, Problem, Resolution,\n            ])\n\n            folder = Path("/content/Sarvam_Work/results/pixit_smoke")\n            print("Loading PixIT...", flush=True)\n            pipeline = Pipeline.from_pretrained(\n                "pyannote/speech-separation-ami-1.0",\n                use_auth_token=os.environ["HF_TOKEN"],\n            )\n            if pipeline is None:\n                raise RuntimeError("Pipeline access/loading failed")\n            pipeline.to(torch.device("cuda"))\n\n            started = time.perf_counter()\n            with torch.inference_mode():\n                diarization, sources = pipeline(str(folder / "mixture.wav"))\n            torch.cuda.synchronize()\n\n            data = np.asarray(sources.data)\n            labels = list(diarization.labels())\n            print("Source shape:", data.shape, flush=True)\n            print("PixIT speaker labels:", labels, flush=True)\n\n            if data.ndim != 2 or data.shape[1] != len(labels):\n                raise ValueError("Unexpected source/label dimensions")\n            if not np.isfinite(data).all():\n                raise ValueError("Non-finite separated audio")\n\n            # A shared gain prevents clipping without changing source balance.\n            peak = float(np.max(np.abs(data))) if data.size else 0.0\n            gain = min(1.0, 0.99 / peak) if peak > 0 else 1.0\n\n            files = []\n            for index, label in enumerate(labels):\n                name = f"source_{index:02d}.wav"\n                sf.write(\n                    folder / name,\n                    data[:, index] * gain,\n                    16000,\n                    subtype="PCM_16",\n                )\n                files.append({"file": name, "pixit_speaker": str(label)})\n\n            metadata = {\n                "model": "pyannote/speech-separation-ami-1.0",\n                "runtime_s": time.perf_counter() - started,\n                "shared_output_gain": gain,\n                "sources": files,\n                "turns": [\n                    {\n                        "speaker": str(speaker),\n                        "start": float(segment.start),\n                        "end": float(segment.end),\n                    }\n                    for segment, _, speaker\n                    in diarization.itertracks(yield_label=True)\n                ],\n            }\n            (folder / "prediction.json").write_text(\n                json.dumps(metadata, indent=2)\n            )\n            print("Separation complete:", metadata["runtime_s"], "seconds",\n                  flush=True)\n        '), encoding='utf-8')
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    subprocess.run([str(root / 'pixit_env/bin/python'), '-I', '-u', str(script)], env=env, cwd=str(root), check=True)
    metadata = json.loads((folder / 'prediction.json').read_text())
    remote = 'Sarvam_Assignment/results/pixit_smoke'
    fs.makedirs(remote, exist_ok=True)
    filenames = ['selection.json', 'prediction.json', 'mixture.wav', *[source['file'] for source in metadata['sources']]]
    for name in filenames:
        fs.put(str(folder / name), f'{remote}/{name}')
    print('\nMIXTURE:')
    display(Audio(filename=str(folder / 'mixture.wav')))
    for source in metadata['sources']:
        print(f"\n{source['file']} — {source['pixit_speaker']}:")
        display(Audio(filename=str(folder / source['file'])))
    print('\nSaved to Drive.')
    print('Source labels are PixIT-local; not yet mapped to Community-1.')

def compare_pixit_transcripts(fs):
    import os
    import json
    import math
    import hashlib
    from pathlib import Path
    import requests
    import soundfile as sf
    root = Path('/content/Sarvam_Work')
    folder = root / 'results/pixit_smoke'
    remote = 'Sarvam_Assignment/results/pixit_smoke'
    fs.makedirs(remote, exist_ok=True)
    selection = json.loads((folder / 'selection.json').read_text())
    prediction = json.loads((folder / 'prediction.json').read_text())
    files = [('MIXTURE', 'mixture.wav'), *[(f"SEPARATED {source['pixit_speaker']}", source['file']) for source in prediction['sources']]]
    cache_path = folder / 'saaras_comparison.json'
    remote_cache = f'{remote}/{cache_path.name}'
    if not cache_path.exists() and fs.exists(remote_cache):
        fs.get(remote_cache, str(cache_path))
    cache = json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {'selection': selection, 'model': 'saaras:v4', 'settings': {'mode': 'transcribe', 'language_code': 'unknown'}, 'responses': {}}
    pending = []
    for label, filename in files:
        path = folder / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        info = sf.info(str(path))
        if not 0 < info.duration < 30:
            raise ValueError(f'Unexpected audio duration: {filename}')
        cached = cache['responses'].get(filename)
        if not cached or cached.get('sha256') != digest:
            pending.append((label, filename, digest, info.duration))
    estimate = sum((max(1, math.ceil(duration)) for _, _, _, duration in pending)) / 3600 * 30
    print(f'New calls: {len(pending)} | Estimated cost at ₹30/hour: ₹{estimate:.2f}', flush=True)
    if estimate > 2:
        raise RuntimeError('Estimate exceeds ₹2; no API calls made.')
    key = os.environ.get('SARVAM_API_KEY')
    if pending and (not key):
        raise RuntimeError('SARVAM_API_KEY is missing.')
    for label, filename, digest, duration in pending:
        print('Transcribing:', label, flush=True)
        with (folder / filename).open('rb') as audio_file:
            response = requests.post('https://api.sarvam.ai/speech-to-text', headers={'api-subscription-key': key}, data={'model': 'saaras:v4', 'mode': 'transcribe', 'language_code': 'unknown'}, files={'file': (filename, audio_file, 'audio/wav')}, timeout=(15, 120))
        if not response.ok:
            raise RuntimeError(f'HTTP {response.status_code}: {response.text[:800]}')
        result = response.json()
        if not isinstance(result.get('transcript'), str):
            raise ValueError('Response missing transcript')
        cache['responses'][filename] = {'sha256': digest, 'duration_s': duration, 'label': label, 'transcript': result['transcript'], 'language_code': result.get('language_code'), 'raw_response': result}
        temporary = cache_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(cache_path)
        fs.put(str(cache_path), remote_cache)
    print(f"\nCLIP: {selection['clip_id']}\nWINDOW: {selection['window_start']:.2f}–{selection['window_end']:.2f}s")
    for label, filename in files:
        answer = cache['responses'][filename]
        print(f"\n{label} ({answer['language_code']}):")
        print(answer['transcript'] or '[EMPTY]')
    gt = json.loads((root / 'data/ground_truth.json').read_text(encoding='utf-8'))
    print('\nREFERENCE TURNS INTERSECTING THIS WINDOW:')
    print('Boundary turns may contain words outside the test audio.')
    for turn in sorted(gt[selection['clip_id']]['turns'], key=lambda t: t['start']):
        if turn['end'] > selection['window_start'] and turn['start'] < selection['window_end']:
            print(f"\n{turn['speaker']} [{turn['start']:.2f}–{turn['end']:.2f}]:\n{turn.get('text', '')}")
    print('\nSaved locally and to Drive.')
    print('Separated speaker labels are not yet mapped to Community-1.')

def test_pixit_full_context(fs):
    import os
    import json
    import subprocess
    import textwrap
    from pathlib import Path
    import soundfile as sf
    from IPython.display import Audio, display
    root = Path('/content/Sarvam_Work')
    smoke = root / 'results/pixit_smoke'
    folder = root / 'results/pixit_fullcontext'
    folder.mkdir(parents=True, exist_ok=True)
    selection = json.loads((smoke / 'selection.json').read_text())
    cid = selection['clip_id']
    audio_path = root / 'audio' / f'{cid}.wav'
    if not audio_path.exists():
        raise FileNotFoundError(audio_path)
    (folder / 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    script = folder / 'separate_full.py'
    script.write_text(textwrap.dedent('\n                import os\n                import json\n                import time\n                from pathlib import Path\n\n                import numpy as np\n                import soundfile as sf\n                import torch\n                from torch.torch_version import TorchVersion\n                from pyannote.audio import Pipeline\n                from pyannote.audio.core.task import (\n                    Specifications, Problem, Resolution,\n                )\n\n                torch.serialization.add_safe_globals([\n                    TorchVersion, Specifications, Problem, Resolution,\n                ])\n\n                root = Path("/content/Sarvam_Work")\n                folder = root / "results/pixit_fullcontext"\n                selection = json.loads(\n                    (folder / "selection.json").read_text()\n                )\n                cid = selection["clip_id"]\n                audio_path = root / "audio" / f"{cid}.wav"\n\n                print("Loading PixIT...", flush=True)\n                pipeline = Pipeline.from_pretrained(\n                    "pyannote/speech-separation-ami-1.0",\n                    use_auth_token=os.environ["HF_TOKEN"],\n                )\n                if pipeline is None:\n                    raise RuntimeError("Pipeline could not be loaded")\n                pipeline.to(torch.device("cuda"))\n\n                print("Separating full clip:", cid, flush=True)\n                started = time.perf_counter()\n                with torch.inference_mode():\n                    diarization, sources = pipeline(str(audio_path))\n                torch.cuda.synchronize()\n                elapsed = time.perf_counter() - started\n\n                if sources is None:\n                    raise RuntimeError("PixIT returned no sources")\n\n                data = np.asarray(sources.data)\n                labels = list(diarization.labels())\n                if data.ndim != 2 or data.shape[1] != len(labels):\n                    raise ValueError(\n                        f"Unexpected source dimensions: {data.shape}, {labels}"\n                    )\n                if not np.isfinite(data).all():\n                    raise ValueError("Non-finite source audio")\n\n                peak = float(np.max(np.abs(data))) if data.size else 0.0\n                gain = min(1.0, 0.99 / peak) if peak > 0 else 1.0\n\n                files = []\n                for index, label in enumerate(labels):\n                    name = f"source_{index:02d}.wav"\n                    sf.write(\n                        folder / name,\n                        data[:, index] * gain,\n                        16000,\n                        subtype="PCM_16",\n                    )\n                    files.append({\n                        "file": name,\n                        "pixit_speaker": str(label),\n                    })\n\n                metadata = {\n                    "clip_id": cid,\n                    "model": "pyannote/speech-separation-ami-1.0",\n                    "context": "full_clip",\n                    "runtime_s": elapsed,\n                    "shared_output_gain": gain,\n                    "source_samples": int(data.shape[0]),\n                    "sources": files,\n                    "turns": [\n                        {\n                            "speaker": str(speaker),\n                            "start": float(segment.start),\n                            "end": float(segment.end),\n                        }\n                        for segment, _, speaker\n                        in diarization.itertracks(yield_label=True)\n                    ],\n                }\n                path = folder / "prediction.json"\n                temporary = path.with_suffix(".json.tmp")\n                temporary.write_text(\n                    json.dumps(metadata, indent=2), encoding="utf-8"\n                )\n                temporary.replace(path)\n\n                print(\n                    f"Complete: {elapsed:.1f}s, {len(labels)} speakers",\n                    flush=True,\n                )\n            '), encoding='utf-8')
    prediction_path = folder / 'prediction.json'
    use_cache = False
    if prediction_path.exists():
        cached = json.loads(prediction_path.read_text())
        use_cache = cached.get('clip_id') == cid and cached.get('context') == 'full_clip' and all(((folder / source['file']).exists() for source in cached['sources']))
    if not use_cache:
        env = os.environ.copy()
        for name in ('PYTHONPATH', 'PYTHONHOME'):
            env.pop(name, None)
        env['PYTHONNOUSERSITE'] = '1'
        subprocess.run([str(root / 'pixit_env/bin/python'), '-I', '-u', str(script)], cwd=str(root), env=env, check=True)
    else:
        print('Using cached full-context separation.')
    metadata = json.loads(prediction_path.read_text())
    remote = 'Sarvam_Assignment/results/pixit_fullcontext'
    fs.makedirs(remote, exist_ok=True)
    for name in ('selection.json', 'prediction.json', *[source['file'] for source in metadata['sources']]):
        fs.put(str(folder / name), f'{remote}/{name}')
    start = selection['window_start']
    end = selection['window_end']

    def play_window(path):
        audio, sr = sf.read(str(path), start=round(start * 16000), stop=round(end * 16000), dtype='float32')
        if len(audio):
            display(Audio(audio, rate=sr, normalize=False))
        else:
            print('[No audio in this interval]')
    print(f'\nSame listening window: {start:.2f}–{end:.2f}s')
    print('\nORIGINAL MIXTURE:')
    play_window(audio_path)
    for source in metadata['sources']:
        print(f"\nFULL-CONTEXT {source['file']} — {source['pixit_speaker']}:")
        play_window(folder / source['file'])
    print('\nSaved full tracks and predictions to Drive.')
    print('Speaker labels remain PixIT-local.')

def evaluate_pixit_fullclip(fs):
    import io
    import os
    import re
    import json
    import math
    import subprocess
    import unicodedata
    from pathlib import Path
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import pandas as pd
    import requests
    import soundfile as sf
    from scipy.optimize import linear_sum_assignment
    from jiwer import process_words
    from meeteval.wer.wer.cp import cp_word_error_rate
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    folder = results / 'pixit_fullcontext'
    remote = 'Sarvam_Assignment/results/pixit_fullcontext'
    fs.makedirs(remote, exist_ok=True)
    pixit = json.loads((folder / 'prediction.json').read_text())
    cid = pixit['clip_id']
    baseline = json.loads((results / 'sarvam_subset12_v1' / f'{cid}.json').read_text(encoding='utf-8'))
    gt = json.loads((root / 'data/ground_truth.json').read_text(encoding='utf-8'))
    source_files = {source['pixit_speaker']: source['file'] for source in pixit['sources']}
    chunks = []
    for turn_index, turn in enumerate(pixit['turns']):
        filename = source_files[turn['speaker']]
        info = sf.info(str(folder / filename))
        assert info.samplerate == 16000 and info.channels == 1
        first = max(0, round(turn['start'] * 16000))
        last = min(info.frames, round(turn['end'] * 16000))
        for chunk_index, start in enumerate(range(first, last, 25 * 16000)):
            end = min(start + 25 * 16000, last)
            chunks.append({'chunk_id': f't{turn_index:05d}.c{chunk_index:03d}', 'speaker': turn['speaker'], 'source_file': filename, 'start_sample': start, 'end_sample': end, 'start': start / 16000, 'end': end / 16000})
    path = folder / 'saaras_fullclip.json'
    if not path.exists() and fs.exists(f'{remote}/{path.name}'):
        fs.get(f'{remote}/{path.name}', str(path))
    payload = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'clip_id': cid, 'strategy': 'pixit_fullclip_separated_turns_v1', 'asr_model': 'saaras:v4', 'settings': {'mode': 'transcribe', 'language_code': 'unknown'}, 'chunks': [], 'complete': False}
    assert payload['clip_id'] == cid
    assert payload['strategy'] == 'pixit_fullclip_separated_turns_v1'
    expected = {c['chunk_id'] for c in chunks}
    done = {c['chunk_id'] for c in payload['chunks']}
    assert len(done) == len(payload['chunks'])
    assert done <= expected
    pending = [c for c in chunks if c['chunk_id'] not in done]
    cost = sum((max(1, math.ceil(c['end'] - c['start'])) for c in pending)) / 3600 * 30
    print('Clip:', cid, flush=True)
    print('New Saaras calls:', len(pending), flush=True)
    print(f'Estimated cost at ₹30/hour: ₹{cost:.2f}', flush=True)
    if cost > 5:
        raise RuntimeError('Estimate exceeds ₹5; no API calls made.')
    key = os.environ.get('SARVAM_API_KEY')
    if pending and (not key):
        raise RuntimeError('SARVAM_API_KEY is missing.')

    def save():
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)
        fs.put(str(path), f'{remote}/{path.name}')

    def transcribe(chunk):
        try:
            audio, sr = sf.read(str(folder / chunk['source_file']), start=chunk['start_sample'], stop=chunk['end_sample'], dtype='float32')
            if not len(audio):
                return (None, 'Empty source audio')
            buffer = io.BytesIO()
            sf.write(buffer, audio, sr, format='WAV', subtype='PCM_16')
            buffer.seek(0)
            response = requests.post('https://api.sarvam.ai/speech-to-text', headers={'api-subscription-key': key}, data={'model': 'saaras:v4', 'mode': 'transcribe', 'language_code': 'unknown'}, files={'file': ('source.wav', buffer, 'audio/wav')}, timeout=(15, 120))
            if not response.ok:
                return (None, f'HTTP {response.status_code}: {response.text[:800]}')
            answer = response.json()
            if not isinstance(answer.get('transcript'), str):
                return (None, 'Missing transcript')
            return ({**chunk, 'text': answer['transcript'], 'detected_language': answer.get('language_code'), 'raw_response': answer}, None)
        except Exception as error:
            return (None, f'{type(error).__name__}: {error}')
    with ThreadPoolExecutor(max_workers=2) as executor:
        for offset in range(0, len(pending), 2):
            answers = list(executor.map(transcribe, pending[offset:offset + 2]))
            errors = []
            for answer, error in answers:
                if error:
                    errors.append(error)
                else:
                    payload['chunks'].append(answer)
            payload['chunks'].sort(key=lambda c: (c['start'], c['end'], c['chunk_id']))
            save()
            print(f"Saved {len(payload['chunks'])}/{len(chunks)} chunks", flush=True)
            if errors:
                raise RuntimeError('Successful responses saved; no automatic retries.\n' + '\n'.join(errors))
    assert {c['chunk_id'] for c in payload['chunks']} == expected
    payload['complete'] = True
    save()

    def normalized_turns(turns, remove_parentheses):
        output = []
        for turn in sorted(turns, key=lambda t: (t['start'], t['end'])):
            text = unicodedata.normalize('NFC', turn.get('text', '')).casefold()
            text = re.sub('<\\s*(?:noise|unintelligible)\\s*>', ' ', text, flags=re.IGNORECASE)
            if remove_parentheses:
                text = re.sub('\\([^()]*\\)', ' ', text)
            text = ''.join((' ' if unicodedata.category(c).startswith('P') else c for c in text))
            output.append((str(turn['speaker']), text.split()))
        return output

    def streams(turns):
        grouped = defaultdict(list)
        for speaker, words in turns:
            grouped[speaker].extend(words)
        return {speaker: ' '.join(words) for speaker, words in grouped.items() if words}

    def wder(reference, hypothesis):
        rw = [w for _, words in reference for w in words]
        rs = [s for s, words in reference for _ in words]
        hw = [w for _, words in hypothesis for w in words]
        hs = [s for s, words in hypothesis for _ in words]
        if not rw:
            raise ValueError('Empty reference')
        if not hw:
            return (None, 0.0, 0, 0)
        alignment = process_words(' '.join(rw), ' '.join(hw))
        pairs = []
        for block in alignment.alignments[0]:
            if block.type == 'equal':
                pairs.extend(((rs[r], hs[h]) for r, h in zip(range(block.ref_start_idx, block.ref_end_idx), range(block.hyp_start_idx, block.hyp_end_idx))))
        if not pairs:
            return (None, 0.0, 0, 0)
        ref_labels = sorted({r for r, _ in pairs})
        hyp_labels = sorted({h for _, h in pairs})
        ri = {s: i for i, s in enumerate(ref_labels)}
        hi = {s: i for i, s in enumerate(hyp_labels)}
        counts = np.zeros((len(ref_labels), len(hyp_labels)), dtype=np.int64)
        for r, h in pairs:
            counts[ri[r], hi[h]] += 1
        rows, columns = linear_sum_assignment(-counts)
        wrong = len(pairs) - int(counts[rows, columns].sum())
        return (100 * wrong / len(pairs), 100 * len(pairs) / len(rw), len(pairs), wrong)
    text_rows = []
    for model, turns in (('Community1 + Saaras', baseline['chunks']), ('PixIT fullclip + Saaras', payload['chunks'])):
        for policy, remove_parentheses in (('literal', False), ('without_parenthesized_text', True)):
            reference = normalized_turns(gt[cid]['turns'], remove_parentheses)
            hypothesis = normalized_turns(turns, remove_parentheses)
            score = cp_word_error_rate(streams(reference), streams(hypothesis), reference_sort=False, hypothesis_sort=False)
            wd, coverage, aligned, wrong = wder(reference, hypothesis)
            text_rows.append({'clip_id': cid, 'model': model, 'normalization': policy, 'cpWER_pct': 100 * score.errors / score.length, 'WDER_pct': wd, 'alignment_coverage_pct': coverage, 'reference_words': score.length, 'substitutions': score.substitutions, 'deletions': score.deletions, 'insertions': score.insertions, 'aligned_correct_words': aligned, 'wrong_speaker_words': wrong})
    text_table = pd.DataFrame(text_rows)
    text_path = folder / 'fullclip_text_comparison.csv'
    text_table.to_csv(text_path, index=False)
    fs.put(str(text_path), f'{remote}/{text_path.name}')
    scoring_code = '\n    import json\n    from pathlib import Path\n    import soundfile as sf\n    import pandas as pd\n    from pyannote.core import Annotation, Segment, Timeline\n    from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate\n\n    root = Path("/content/Sarvam_Work")\n    folder = root / "results/pixit_fullcontext"\n    pixit = json.loads((folder / "prediction.json").read_text())\n    cid = pixit["clip_id"]\n    gt = json.loads((root / "data/ground_truth.json").read_text())\n    community = json.loads(\n        (root / "results" / f"{cid}.community1.json").read_text()\n    )\n    duration = sf.info(str(root / "audio" / f"{cid}.wav")).duration\n    uem = Timeline([Segment(0, duration)])\n\n    def ann(turns):\n        result = Annotation(uri=cid)\n        for i, t in enumerate(turns):\n            start = max(0.0, float(t["start"]))\n            end = min(duration, float(t["end"]))\n            if end > start:\n                result[Segment(start, end), i] = str(t["speaker"])\n        return result.support()\n\n    reference = ann(gt[cid]["turns"])\n    rows = []\n    for model, turns in (\n        ("Community1", community["turns"]),\n        ("PixIT fullclip", pixit["turns"]),\n    ):\n        hypothesis = ann(turns)\n        details = DiarizationErrorRate(\n            collar=0, skip_overlap=False\n        )(reference, hypothesis, uem=uem, detailed=True)\n        jer = JaccardErrorRate(\n            collar=0, skip_overlap=False\n        )(reference, hypothesis, uem=uem)\n\n        rows.append({\n            "clip_id": cid,\n            "model": model,\n            "DER_pct": 100 * details["diarization error rate"],\n            "JER_pct": 100 * jer,\n            "reference_speakers": len(reference.labels()),\n            "predicted_speakers": len(hypothesis.labels()),\n            "missed_s": details["missed detection"],\n            "false_alarm_s": details["false alarm"],\n            "confusion_s": details["confusion"],\n        })\n\n    table = pd.DataFrame(rows)\n    table.to_csv(folder / "fullclip_diarization_comparison.csv", index=False)\n    print("\\nDIARIZATION:")\n    print(table.round(2).to_string(index=False))\n    '
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    subprocess.run([str(root / 'diarizen_env/bin/python'), '-I', '-u', '-c', scoring_code], env=env, check=True)
    diar_path = folder / 'fullclip_diarization_comparison.csv'
    fs.put(str(diar_path), f'{remote}/{diar_path.name}')
    print('\nTEXT METRICS:')
    print(text_table.round(2).to_string(index=False))
    print('\nSaved predictions and comparisons to Drive.')
    print('Single development clip; not a validated general improvement.')

def test_selective_separation(fs):
    import io
    import os
    import json
    import math
    import re
    import hashlib
    import unicodedata
    from pathlib import Path
    from collections import defaultdict
    import numpy as np
    import pandas as pd
    import soundfile as sf
    import requests
    from scipy.optimize import linear_sum_assignment
    from jiwer import process_words
    from meeteval.wer.wer.cp import cp_word_error_rate
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    source_dir = results / 'pixit_fullcontext'
    folder = results / 'pixit_selective_v1'
    folder.mkdir(parents=True, exist_ok=True)
    remote = 'Sarvam_Assignment/results/pixit_selective_v1'
    fs.makedirs(remote, exist_ok=True)
    pixit = json.loads((source_dir / 'prediction.json').read_text())
    cid = pixit['clip_id']
    community = json.loads((results / f'{cid}.community1.json').read_text())
    baseline = json.loads((results / 'sarvam_subset12_v1' / f'{cid}.json').read_text(encoding='utf-8'))
    gt = json.loads((root / 'data/ground_truth.json').read_text(encoding='utf-8'))
    audio, sr = sf.read(str(root / 'audio' / f'{cid}.wav'), dtype='float32')
    assert sr == 16000 and audio.ndim == 1
    duration = len(audio) / sr
    community_turns = community['turns']
    pixit_turns = pixit['turns']
    community_labels = sorted({t['speaker'] for t in community_turns})
    pixit_labels = sorted({t['speaker'] for t in pixit_turns})
    bounds = sorted({0.0, duration, *[max(0.0, min(duration, float(v))) for t in community_turns + pixit_turns for v in (t['start'], t['end'])]})
    evidence = np.zeros((len(community_labels), len(pixit_labels)))
    overlap_regions = []
    for start, end in zip(bounds, bounds[1:]):
        midpoint = (start + end) / 2
        c_active = {t['speaker'] for t in community_turns if t['start'] <= midpoint < t['end']}
        p_active = {t['speaker'] for t in pixit_turns if t['start'] <= midpoint < t['end']}
        if len(c_active) == 1 and len(p_active) == 1:
            c = next(iter(c_active))
            p = next(iter(p_active))
            evidence[community_labels.index(c), pixit_labels.index(p)] += end - start
        if len(c_active) >= 2:
            overlap_regions.append((start, end, c_active))
    rows, columns = linear_sum_assignment(-evidence)
    mapping = {}
    mapping_report = []
    for row, column in zip(rows, columns):
        matched_s = float(evidence[row, column])
        alternatives = np.delete(evidence[row], column)
        alternative_s = float(alternatives.max()) if alternatives.size else 0.0
        accepted = matched_s >= 1.0 and matched_s > alternative_s
        if accepted:
            mapping[community_labels[row]] = pixit_labels[column]
        mapping_report.append({'community_speaker': community_labels[row], 'pixit_speaker': pixit_labels[column], 'clean_agreement_s': matched_s, 'best_alternative_s': alternative_s, 'accepted': accepted})
    print('PREDICTION-ONLY SPEAKER MAPPING:')
    print(pd.DataFrame(mapping_report).to_string(index=False))
    source_paths = {s['pixit_speaker']: source_dir / s['file'] for s in pixit['sources']}
    sources = {}
    for speaker in set(mapping.values()):
        wave, source_sr = sf.read(str(source_paths[speaker]), dtype='float32')
        assert source_sr == sr and wave.ndim == 1
        sources[speaker] = wave
    cache_path = folder / f'{cid}.json'
    if not cache_path.exists() and fs.exists(f'{remote}/{cache_path.name}'):
        fs.get(f'{remote}/{cache_path.name}', str(cache_path))
    payload = json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {'clip_id': cid, 'strategy': 'overlap_only_audio_splice_v1', 'mapping': mapping_report, 'responses': {}}
    assert payload['strategy'] == 'overlap_only_audio_splice_v1'

    def save():
        temporary = cache_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(cache_path)
        fs.put(str(cache_path), f'{remote}/{cache_path.name}')
    plans = []
    for chunk in baseline['chunks']:
        first, last = (chunk['start_sample'], chunk['end_sample'])
        speaker = chunk['speaker']
        relevant = [(max(first, round(start * sr)), min(last, round(end * sr))) for start, end, active in overlap_regions if speaker in active and end > first / sr and (start < last / sr)]
        relevant = [(a, b) for a, b in relevant if b > a]
        if speaker not in mapping or not relevant:
            plans.append({'baseline': chunk, 'changed': False})
            continue
        source = sources[mapping[speaker]]
        if len(source) < last:
            plans.append({'baseline': chunk, 'changed': False})
            continue
        mixed = audio[first:last].copy()
        mask = np.zeros(len(mixed), dtype=np.float32)
        for start, end in relevant:
            mask[start - first:end - first] = 1.0
        width = min(161, len(mask))
        if width > 1:
            smoothed = np.convolve(mask, np.ones(width) / width, mode='same')
            mask *= smoothed.astype(np.float32)
        hybrid = (mixed * (1 - mask) + source[first:last] * mask).astype(np.float32)
        buffer = io.BytesIO()
        sf.write(buffer, hybrid, sr, format='WAV', subtype='PCM_16')
        wav_bytes = buffer.getvalue()
        digest = hashlib.sha256(wav_bytes).hexdigest()
        plans.append({'baseline': chunk, 'changed': True, 'audio': wav_bytes, 'digest': digest})
    pending = [p for p in plans if p['changed'] and p['digest'] not in payload['responses']]
    estimate = sum((max(1, math.ceil(p['baseline']['end'] - p['baseline']['start'])) for p in pending)) / 3600 * 30
    print(f"\nAffected chunks: {sum((p['changed'] for p in plans))}")
    print(f'New calls: {len(pending)} | Estimated cost: ₹{estimate:.2f}')
    if estimate > 3:
        raise RuntimeError('Estimate exceeds ₹3; no calls made.')
    key = os.environ.get('SARVAM_API_KEY')
    if pending and (not key):
        raise RuntimeError('SARVAM_API_KEY missing')
    for index, plan in enumerate(pending, 1):
        response = requests.post('https://api.sarvam.ai/speech-to-text', headers={'api-subscription-key': key}, data={'model': 'saaras:v4', 'mode': 'transcribe', 'language_code': 'unknown'}, files={'file': ('hybrid.wav', plan['audio'], 'audio/wav')}, timeout=(15, 120))
        if not response.ok:
            raise RuntimeError(f'HTTP {response.status_code}: {response.text[:800]}')
        answer = response.json()
        if not isinstance(answer.get('transcript'), str):
            raise ValueError('Response missing transcript')
        payload['responses'][plan['digest']] = answer
        save()
        print(f'Saved new call {index}/{len(pending)}', flush=True)
    improved = []
    for plan in plans:
        chunk = dict(plan['baseline'])
        if plan['changed']:
            chunk['text'] = payload['responses'][plan['digest']]['transcript']
            chunk['audio_strategy'] = 'overlap_splice'
        else:
            chunk['audio_strategy'] = 'original'
        improved.append(chunk)
    payload['chunks'] = improved
    payload['complete'] = True
    save()

    def normalized(turns, remove_parentheses):
        grouped = defaultdict(list)
        words, speakers = ([], [])
        for turn in sorted(turns, key=lambda t: (t['start'], t['end'])):
            text = unicodedata.normalize('NFC', turn.get('text', '')).casefold()
            text = re.sub('<\\s*(?:noise|unintelligible)\\s*>', ' ', text, flags=re.I)
            if remove_parentheses:
                text = re.sub('\\([^()]*\\)', ' ', text)
            text = ''.join((' ' if unicodedata.category(c).startswith('P') else c for c in text))
            tokens = text.split()
            speaker = str(turn['speaker'])
            grouped[speaker].extend(tokens)
            words.extend(tokens)
            speakers.extend([speaker] * len(tokens))
        return ({s: ' '.join(w) for s, w in grouped.items() if w}, words, speakers)

    def wder(rw, rs, hw, hs):
        if not hw:
            return (None, 0.0)
        alignment = process_words(' '.join(rw), ' '.join(hw))
        pairs = []
        for block in alignment.alignments[0]:
            if block.type == 'equal':
                pairs.extend(((rs[r], hs[h]) for r, h in zip(range(block.ref_start_idx, block.ref_end_idx), range(block.hyp_start_idx, block.hyp_end_idx))))
        if not pairs:
            return (None, 0.0)
        rlabels = sorted({r for r, _ in pairs})
        hlabels = sorted({h for _, h in pairs})
        counts = np.zeros((len(rlabels), len(hlabels)), dtype=int)
        for r, h in pairs:
            counts[rlabels.index(r), hlabels.index(h)] += 1
        ri, hi = linear_sum_assignment(-counts)
        wrong = len(pairs) - int(counts[ri, hi].sum())
        return (100 * wrong / len(pairs), 100 * len(pairs) / len(rw))
    comparison = []
    for policy, remove in (('literal', False), ('without_parenthesized_text', True)):
        reference, rw, rs = normalized(gt[cid]['turns'], remove)
        for model, turns in (('Community1 + Saaras', baseline['chunks']), ('Selective PixIT + Saaras', improved)):
            hypothesis, hw, hs = normalized(turns, remove)
            score = cp_word_error_rate(reference, hypothesis, reference_sort=False, hypothesis_sort=False)
            wd, coverage = wder(rw, rs, hw, hs)
            comparison.append({'model': model, 'normalization': policy, 'cpWER_pct': 100 * score.errors / score.length, 'WDER_pct': wd, 'alignment_coverage_pct': coverage, 'substitutions': score.substitutions, 'deletions': score.deletions, 'insertions': score.insertions})
    table = pd.DataFrame(comparison)
    path = folder / 'comparison.csv'
    table.to_csv(path, index=False)
    fs.put(str(path), f'{remote}/{path.name}')
    print('\n', table.round(2).to_string(index=False))
    print('\nDER/JER unchanged: Community-1 timeline preserved.')
    print('Single development clip; all outputs saved to Drive.')

def run_selective_pixit_subset(fs):
    import os
    import io
    import re
    import json
    import math
    import time
    import shutil
    import subprocess
    import textwrap
    import unicodedata
    import hashlib
    from pathlib import Path
    from collections import defaultdict
    import numpy as np
    import pandas as pd
    import soundfile as sf
    import requests
    from scipy.optimize import linear_sum_assignment
    from jiwer import process_words
    from meeteval.wer.wer.cp import cp_word_error_rate
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    folder = results / 'pixit_selective12'
    folder.mkdir(parents=True, exist_ok=True)
    remote = 'Sarvam_Assignment/results/pixit_selective12'
    fs.makedirs(remote, exist_ok=True)
    selection = json.loads((results / 'whisper_context_v1/selection_12.json').read_text())
    gt = json.loads((root / 'data/ground_truth.json').read_text(encoding='utf-8'))
    ids = [item['clip_id'] for item in selection]
    assert len(set(ids)) == 12
    old = results / 'pixit_fullcontext'
    if (old / 'prediction.json').exists():
        metadata = json.loads((old / 'prediction.json').read_text())
        destination = folder / metadata['clip_id']
        destination.mkdir(exist_ok=True)
        for name in ['prediction.json', *[s['file'] for s in metadata['sources']]]:
            if not (destination / name).exists():
                shutil.copy2(old / name, destination / name)
    script = folder / 'separate_subset.py'
    script.write_text(textwrap.dedent('\n            import os, json, time\n            from pathlib import Path\n            import numpy as np\n            import soundfile as sf\n            import torch\n            from torch.torch_version import TorchVersion\n            from pyannote.audio import Pipeline\n            from pyannote.audio.core.task import Specifications, Problem, Resolution\n\n            torch.serialization.add_safe_globals([\n                TorchVersion, Specifications, Problem, Resolution,\n            ])\n\n            root = Path("/content/Sarvam_Work")\n            folder = root / "results/pixit_selective12"\n            selected = json.loads(\n                (root / "results/whisper_context_v1/selection_12.json").read_text()\n            )\n            pipeline = None\n            for index, item in enumerate(selected, 1):\n                cid = item["clip_id"]\n                target = folder / cid\n                target.mkdir(exist_ok=True)\n                path = target / "prediction.json"\n\n                if path.exists():\n                    cached = json.loads(path.read_text())\n                    if all((target / s["file"]).exists() for s in cached["sources"]):\n                        print(f"[{index}/12] separation cached: {cid}", flush=True)\n                        continue\n\n                if pipeline is None:\n                    print("Loading PixIT once...", flush=True)\n                    pipeline = Pipeline.from_pretrained(\n                        "pyannote/speech-separation-ami-1.0",\n                        use_auth_token=os.environ["HF_TOKEN"],\n                    )\n                    if pipeline is None:\n                        raise RuntimeError("PixIT loading failed")\n                    pipeline.to(torch.device("cuda"))\n\n                started = time.perf_counter()\n                with torch.inference_mode():\n                    diarization, sources = pipeline(\n                        str(root / "audio" / f"{cid}.wav")\n                    )\n                torch.cuda.synchronize()\n\n                if sources is None:\n                    raise RuntimeError(f"No separated sources: {cid}")\n                data = np.asarray(sources.data)\n                labels = list(diarization.labels())\n                if data.ndim != 2 or data.shape[1] != len(labels):\n                    raise ValueError(f"Unexpected source dimensions: {cid}")\n                if not np.isfinite(data).all():\n                    raise ValueError(f"Non-finite sources: {cid}")\n\n                peak = float(np.max(np.abs(data))) if data.size else 0.0\n                gain = min(1.0, 0.99 / peak) if peak > 0 else 1.0\n                files = []\n                for i, label in enumerate(labels):\n                    name = f"source_{i:02d}.wav"\n                    sf.write(target / name, data[:, i] * gain, 16000,\n                             subtype="PCM_16")\n                    files.append({"file": name, "pixit_speaker": str(label)})\n\n                payload = {\n                    "clip_id": cid,\n                    "model": "pyannote/speech-separation-ami-1.0",\n                    "context": "full_clip",\n                    "runtime_s": time.perf_counter() - started,\n                    "shared_output_gain": gain,\n                    "sources": files,\n                    "turns": [\n                        {"speaker": str(speaker),\n                         "start": float(segment.start),\n                         "end": float(segment.end)}\n                        for segment, _, speaker\n                        in diarization.itertracks(yield_label=True)\n                    ],\n                }\n                temporary = path.with_suffix(".json.tmp")\n                temporary.write_text(json.dumps(payload, indent=2))\n                temporary.replace(path)\n                print(f"[{index}/12] separated: {cid}", flush=True)\n\n            print("SEPARATION_COMPLETE", flush=True)\n        '), encoding='utf-8')
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    with subprocess.Popen([str(root / 'pixit_env/bin/python'), '-I', '-u', str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        try:
            for line in process.stdout:
                print(line.rstrip(), flush=True)
            code = process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
            for cid in ids:
                local = folder / cid
                if (local / 'prediction.json').exists():
                    fs.makedirs(f'{remote}/{cid}', exist_ok=True)
                    for path in local.glob('*.wav'):
                        fs.put(str(path), f'{remote}/{cid}/{path.name}')
                    fs.put(str(local / 'prediction.json'), f'{remote}/{cid}/prediction.json')
    if code:
        raise RuntimeError('Separation stopped; paste the error above.')

    def save(payload, path, remote_path):
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)
        fs.put(str(path), remote_path)
    old_selective = results / 'pixit_selective_v1'
    reusable_responses = {}
    for path in old_selective.glob('*.json'):
        cached = json.loads(path.read_text(encoding='utf-8'))
        if cached.get('strategy') == 'overlap_only_audio_splice_v1':
            reusable_responses[cached['clip_id']] = cached.get('responses', {})
    plans = []
    for cid in ids:
        local = folder / cid
        pixit = json.loads((local / 'prediction.json').read_text())
        turns = json.loads((results / f'{cid}.community1.json').read_text())['turns']
        baseline = json.loads((results / 'sarvam_subset12_v1' / f'{cid}.json').read_text(encoding='utf-8'))
        assert baseline['complete']
        audio, sr = sf.read(str(root / 'audio' / f'{cid}.wav'), dtype='float32')
        assert sr == 16000 and audio.ndim == 1
        c_labels = sorted({t['speaker'] for t in turns})
        p_labels = sorted({t['speaker'] for t in pixit['turns']})
        duration = len(audio) / sr
        bounds = sorted({0.0, duration, *[max(0.0, min(duration, float(v))) for t in turns + pixit['turns'] for v in (t['start'], t['end'])]})
        evidence = np.zeros((len(c_labels), len(p_labels)))
        overlaps = []
        for start, end in zip(bounds, bounds[1:]):
            midpoint = (start + end) / 2
            ca = {t['speaker'] for t in turns if t['start'] <= midpoint < t['end']}
            pa = {t['speaker'] for t in pixit['turns'] if t['start'] <= midpoint < t['end']}
            if len(ca) == 1 and len(pa) == 1:
                evidence[c_labels.index(next(iter(ca))), p_labels.index(next(iter(pa)))] += end - start
            if len(ca) >= 2:
                overlaps.append((start, end, ca))
        mapping, mapping_report = ({}, [])
        if evidence.size:
            ri, hi = linear_sum_assignment(-evidence)
            for r, h in zip(ri, hi):
                agreed = float(evidence[r, h])
                alternatives = np.delete(evidence[r], h)
                alternative = float(alternatives.max()) if alternatives.size else 0
                accepted = agreed >= 1.0 and agreed > alternative
                if accepted:
                    mapping[c_labels[r]] = p_labels[h]
                mapping_report.append({'community_speaker': c_labels[r], 'pixit_speaker': p_labels[h], 'clean_agreement_s': agreed, 'best_alternative_s': alternative, 'accepted': accepted})
        sources = {}
        for source in pixit['sources']:
            if source['pixit_speaker'] in mapping.values():
                wave, source_sr = sf.read(str(local / source['file']), dtype='float32')
                assert source_sr == sr
                sources[source['pixit_speaker']] = wave
        path = local / 'selective_saaras.json'
        remote_path = f'{remote}/{cid}/{path.name}'
        if not path.exists() and fs.exists(remote_path):
            fs.get(remote_path, str(path))
        payload = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'clip_id': cid, 'strategy': 'overlap_only_audio_splice_v1', 'mapping': mapping_report, 'responses': reusable_responses.get(cid, {})}
        assert payload['strategy'] == 'overlap_only_audio_splice_v1'
        chunk_plans = []
        for chunk in baseline['chunks']:
            first, last = (chunk['start_sample'], chunk['end_sample'])
            speaker = chunk['speaker']
            mask = np.zeros(last - first, dtype=np.float32)
            if speaker in mapping and len(sources[mapping[speaker]]) >= last:
                for start, end, active in overlaps:
                    if speaker in active:
                        a = max(first, round(start * sr))
                        b = min(last, round(end * sr))
                        if b > a:
                            mask[a - first:b - first] = 1
            if not np.any(mask):
                chunk_plans.append({'baseline': chunk, 'changed': False})
                continue
            width = min(161, len(mask))
            if width > 1:
                mask *= np.convolve(mask, np.ones(width) / width, mode='same').astype(np.float32)
            hybrid = (audio[first:last] * (1 - mask) + sources[mapping[speaker]][first:last] * mask).astype(np.float32)
            buffer = io.BytesIO()
            sf.write(buffer, hybrid, sr, format='WAV', subtype='PCM_16')
            content = buffer.getvalue()
            chunk_plans.append({'baseline': chunk, 'changed': True, 'audio': content, 'digest': hashlib.sha256(content).hexdigest()})
        plans.append({'cid': cid, 'baseline': baseline, 'payload': payload, 'path': path, 'remote_path': remote_path, 'chunks': chunk_plans})
    pending = [(plan, chunk) for plan in plans for chunk in plan['chunks'] if chunk['changed'] and chunk['digest'] not in plan['payload']['responses']]
    estimate = sum((max(1, math.ceil(c['baseline']['end'] - c['baseline']['start'])) for _, c in pending)) / 3600 * 30
    print(f'\nNew Saaras calls: {len(pending)} | Estimate: ₹{estimate:.2f}', flush=True)
    if estimate > 15:
        raise RuntimeError('Estimate exceeds ₹15; no new API calls made.')
    key = os.environ.get('SARVAM_API_KEY')
    if pending and (not key):
        raise RuntimeError('SARVAM_API_KEY missing')
    for index, (plan, chunk) in enumerate(pending, 1):
        response = requests.post('https://api.sarvam.ai/speech-to-text', headers={'api-subscription-key': key}, data={'model': 'saaras:v4', 'mode': 'transcribe', 'language_code': 'unknown'}, files={'file': ('hybrid.wav', chunk['audio'], 'audio/wav')}, timeout=(15, 120))
        if not response.ok:
            raise RuntimeError(f'HTTP {response.status_code}: {response.text[:800]}')
        answer = response.json()
        if not isinstance(answer.get('transcript'), str):
            raise ValueError('Missing transcript')
        plan['payload']['responses'][chunk['digest']] = answer
        save(plan['payload'], plan['path'], plan['remote_path'])
        print(f'Saved Saaras response {index}/{len(pending)}', flush=True)

    def normalize(turns, remove):
        grouped = defaultdict(list)
        words, speakers = ([], [])
        for turn in sorted(turns, key=lambda t: (t['start'], t['end'])):
            text = unicodedata.normalize('NFC', turn.get('text', '')).casefold()
            text = re.sub('<\\s*(?:noise|unintelligible)\\s*>', ' ', text, flags=re.I)
            if remove:
                text = re.sub('\\([^()]*\\)', ' ', text)
            text = ''.join((' ' if unicodedata.category(c).startswith('P') else c for c in text))
            tokens = text.split()
            speaker = str(turn['speaker'])
            grouped[speaker].extend(tokens)
            words.extend(tokens)
            speakers.extend([speaker] * len(tokens))
        return ({s: ' '.join(w) for s, w in grouped.items() if w}, words, speakers)

    def attribution(rw, rs, hw, hs):
        if not hw:
            return (0, 0)
        alignment = process_words(' '.join(rw), ' '.join(hw))
        pairs = []
        for block in alignment.alignments[0]:
            if block.type == 'equal':
                pairs.extend(((rs[r], hs[h]) for r, h in zip(range(block.ref_start_idx, block.ref_end_idx), range(block.hyp_start_idx, block.hyp_end_idx))))
        if not pairs:
            return (0, 0)
        rl = sorted({r for r, _ in pairs})
        hl = sorted({h for _, h in pairs})
        counts = np.zeros((len(rl), len(hl)), dtype=int)
        for r, h in pairs:
            counts[rl.index(r), hl.index(h)] += 1
        ri, hi = linear_sum_assignment(-counts)
        return (len(pairs), len(pairs) - int(counts[ri, hi].sum()))
    rows = []
    for plan in plans:
        improved = []
        for entry in plan['chunks']:
            chunk = dict(entry['baseline'])
            if entry['changed']:
                chunk['text'] = plan['payload']['responses'][entry['digest']]['transcript']
            chunk['audio_strategy'] = 'overlap_splice' if entry['changed'] else 'original'
            improved.append(chunk)
        plan['payload']['chunks'] = improved
        plan['payload']['complete'] = True
        save(plan['payload'], plan['path'], plan['remote_path'])
        for policy, remove in (('literal', False), ('without_parenthesized_text', True)):
            ref, rw, rs = normalize(gt[plan['cid']]['turns'], remove)
            for model, turns in (('Community1 + Saaras', plan['baseline']['chunks']), ('Selective PixIT + Saaras', improved)):
                hyp, hw, hs = normalize(turns, remove)
                score = cp_word_error_rate(ref, hyp, reference_sort=False, hypothesis_sort=False)
                aligned, wrong = attribution(rw, rs, hw, hs)
                rows.append({'clip_id': plan['cid'], 'model': model, 'normalization': policy, 'reference_words': score.length, 'errors': score.errors, 'cpWER_pct': 100 * score.errors / score.length, 'aligned_correct_words': aligned, 'wrong_speaker_words': wrong, 'WDER_pct': 100 * wrong / aligned if aligned else None, 'alignment_coverage_pct': 100 * aligned / len(rw)})
    table = pd.DataFrame(rows)
    summaries = []
    for (model, policy), group in table.groupby(['model', 'normalization']):
        aligned = int(group.aligned_correct_words.sum())
        summaries.append({'model': model, 'normalization': policy, 'clips': len(group), 'pooled_cpWER_pct': 100 * group.errors.sum() / group.reference_words.sum(), 'pooled_WDER_pct': 100 * group.wrong_speaker_words.sum() / aligned if aligned else None, 'alignment_coverage_pct': 100 * aligned / group.reference_words.sum()})
    summary = pd.DataFrame(summaries)
    for name, frame in (('per_clip.csv', table), ('summary.csv', summary)):
        path = folder / name
        frame.to_csv(path, index=False)
        fs.put(str(path), f'{remote}/{name}')
    print('\nSUMMARY:')
    print(summary.round(2).to_string(index=False))
    print('\nPER-CLIP cpWER — without parenthesized text:')
    print(table[table.normalization.eq('without_parenthesized_text')].pivot(index='clip_id', columns='model', values='cpWER_pct').round(2).to_string())
    print('\nDER/JER unchanged; Community-1 predictions retained.')
    print('Development subset only. Results saved to Drive.')

def resume_pixit_channel_fix(fs):
    import os
    import json
    import subprocess
    from pathlib import Path
    root = Path('/content/Sarvam_Work')
    folder = root / 'results/pixit_selective12'
    script = folder / 'separate_subset.py'
    source = script.read_text(encoding='utf-8')
    marker = 'labels = list(diarization.labels())'
    patch = '\n        # Sources retain cluster-index columns, including inactive clusters.\n        if data.ndim != 2:\n            raise ValueError(f"Unexpected source array: {data.shape}")\n\n        source_columns = []\n        for label in labels:\n            label_text = str(label)\n            if not label_text.startswith("SPEAKER_"):\n                raise ValueError(f"Unexpected speaker label: {label_text}")\n            column = int(label_text.split("_")[-1])\n            if not 0 <= column < data.shape[1]:\n                raise ValueError(\n                    f"Cannot map {label_text} to source shape {data.shape}"\n                )\n            source_columns.append(column)\n\n        if len(set(source_columns)) != len(source_columns):\n            raise ValueError("Duplicate source-channel mapping")\n\n        print(\n            f"{cid}: source shape {data.shape}, active labels {labels}, "\n            f"selected columns {source_columns}",\n            flush=True,\n        )\n        data = data[:, source_columns]\n    '
    if 'Sources retain cluster-index columns' not in source:
        if source.count(marker) != 1:
            raise RuntimeError('Unexpected script; patch not applied.')
        updated = source.replace(marker, marker + '\n' + patch)
        compile(updated, str(script), 'exec')
        script.write_text(updated, encoding='utf-8')
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    remote = 'Sarvam_Assignment/results/pixit_selective12'
    fs.makedirs(remote, exist_ok=True)
    try:
        subprocess.run([str(root / 'pixit_env/bin/python'), '-I', '-u', str(script)], env=env, check=True)
    finally:
        selected = json.loads((root / 'results/whisper_context_v1/selection_12.json').read_text())
        for item in selected:
            cid = item['clip_id']
            local = folder / cid
            metadata_path = local / 'prediction.json'
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
                fs.makedirs(f'{remote}/{cid}', exist_ok=True)
                for name in ['prediction.json', *[s['file'] for s in metadata['sources']]]:
                    fs.put(str(local / name), f'{remote}/{cid}/{name}')
    print('\nSeparation complete. Continuing cached ASR experiment...')
    run_selective_pixit_subset(fs)

def resume_pixit_with_fallback(fs):
    import os
    import json
    import subprocess
    import textwrap
    from pathlib import Path
    root = Path('/content/Sarvam_Work')
    folder = root / 'results/pixit_selective12'
    script = folder / 'separate_subset.py'
    source = script.read_text(encoding='utf-8')
    start_marker = '    # Sources retain cluster-index columns'
    end_marker = '    if not np.isfinite(data).all():'
    if start_marker not in source:
        raise RuntimeError('Expected previous patch not found.')
    start = source.index(start_marker)
    end = source.index(end_marker, start)
    replacement = textwrap.indent(textwrap.dedent('\n            # Conservative fallback: never guess source-to-label correspondence.\n            expected_labels = [\n                f"SPEAKER_{i:02d}" for i in range(len(labels))\n            ]\n            valid_layout = (\n                data.ndim == 2\n                and data.shape[1] == len(labels)\n                and [str(label) for label in labels] == expected_labels\n            )\n\n            if not valid_layout:\n                reason = (\n                    f"Unreliable source/label mapping: "\n                    f"shape={data.shape}, labels={labels}"\n                )\n                fallback = {\n                    "clip_id": cid,\n                    "model": "pyannote/speech-separation-ami-1.0",\n                    "context": "full_clip",\n                    "fallback": True,\n                    "failure_reason": reason,\n                    "sources": [],\n                    "turns": [],\n                }\n                path.write_text(json.dumps(fallback, indent=2))\n                print(f"FALLBACK to original audio: {cid}: {reason}", flush=True)\n                continue\n\n        ').lstrip('\n'), '    ')
    updated = source[:start] + replacement + source[end:]
    compile(updated, str(script), 'exec')
    script.write_text(updated, encoding='utf-8')
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    remote = 'Sarvam_Assignment/results/pixit_selective12'
    fs.makedirs(remote, exist_ok=True)
    try:
        subprocess.run([str(root / 'pixit_env/bin/python'), '-I', '-u', str(script)], env=env, check=True)
    finally:
        selection = json.loads((root / 'results/whisper_context_v1/selection_12.json').read_text())
        for item in selection:
            cid = item['clip_id']
            local = folder / cid
            metadata_path = local / 'prediction.json'
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
                fs.makedirs(f'{remote}/{cid}', exist_ok=True)
                for name in ['prediction.json', *[s['file'] for s in metadata['sources']]]:
                    fs.put(str(local / name), f'{remote}/{cid}/{name}')
    print('\nSeparation stage finished. Fallback cases:')
    for item in selection:
        metadata = json.loads((folder / item['clip_id'] / 'prediction.json').read_text())
        if metadata.get('fallback'):
            print(item['clip_id'], metadata['failure_reason'])
    run_selective_pixit_subset(fs)

def evaluate_pixit_diarization_refinement(fs):
    import os
    import subprocess
    import textwrap
    from pathlib import Path
    root = Path('/content/Sarvam_Work')
    output = root / 'results/pixit_diarization_refinement'
    output.mkdir(parents=True, exist_ok=True)
    script = output / 'evaluate.py'
    script.write_text(textwrap.dedent('\n            import json\n            from pathlib import Path\n\n            import numpy as np\n            import pandas as pd\n            import soundfile as sf\n            from scipy.optimize import linear_sum_assignment\n            from pyannote.core import Annotation, Segment, Timeline\n            from pyannote.metrics.diarization import (\n                DiarizationErrorRate, JaccardErrorRate,\n            )\n\n            root = Path("/content/Sarvam_Work")\n            results = root / "results"\n            output = results / "pixit_diarization_refinement"\n            selected = json.loads(\n                (results / "whisper_context_v1/selection_12.json").read_text()\n            )\n            gt = json.loads(\n                (root / "data/ground_truth.json").read_text(encoding="utf-8")\n            )\n\n            def active(turns, timestamp):\n                return {\n                    str(t["speaker"]) for t in turns\n                    if t["start"] <= timestamp < t["end"]\n                }\n\n            def annotation(turns, cid, duration):\n                result = Annotation(uri=cid)\n                for index, turn in enumerate(turns):\n                    start = max(0.0, float(turn["start"]))\n                    end = min(duration, float(turn["end"]))\n                    if end > start:\n                        result[Segment(start, end), index] = str(turn["speaker"])\n                return result.support()\n\n            records = []\n            mapping_rows = []\n\n            for item in selected:\n                cid = item["clip_id"]\n                duration = sf.info(\n                    str(root / "audio" / f"{cid}.wav")\n                ).duration\n                community = json.loads(\n                    (results / f"{cid}.community1.json").read_text()\n                )["turns"]\n                pixit = json.loads(\n                    (results / "pixit_selective12" / cid / "prediction.json")\n                    .read_text()\n                )\n                valid = not pixit.get("fallback", False)\n                pturns = pixit.get("turns", []) if valid else []\n\n                c_labels = sorted({str(t["speaker"]) for t in community})\n                p_labels = sorted({str(t["speaker"]) for t in pturns})\n                bounds = sorted({\n                    0.0, duration,\n                    *[\n                        max(0.0, min(duration, float(value)))\n                        for turn in community + pturns\n                        for value in (turn["start"], turn["end"])\n                    ],\n                })\n\n                evidence = np.zeros((len(c_labels), len(p_labels)))\n                intervals = []\n                for start, end in zip(bounds, bounds[1:]):\n                    midpoint = (start + end) / 2\n                    ca = active(community, midpoint)\n                    pa = active(pturns, midpoint)\n                    intervals.append((start, end, ca, pa))\n                    if len(ca) == 1 and len(pa) == 1:\n                        evidence[\n                            c_labels.index(next(iter(ca))),\n                            p_labels.index(next(iter(pa))),\n                        ] += end - start\n\n                # PixIT identity -> Community-1 identity, using predictions only.\n                mapping = {}\n                if evidence.size:\n                    ri, hi = linear_sum_assignment(-evidence)\n                    for r, h in zip(ri, hi):\n                        agreement = float(evidence[r, h])\n                        alternatives = np.delete(evidence[r], h)\n                        competitor = (\n                            float(alternatives.max()) if alternatives.size else 0\n                        )\n                        accepted = agreement >= 1.0 and agreement > competitor\n                        if accepted:\n                            mapping[p_labels[h]] = c_labels[r]\n                        mapping_rows.append({\n                            "clip_id": cid,\n                            "community_speaker": c_labels[r],\n                            "pixit_speaker": p_labels[h],\n                            "agreement_s": agreement,\n                            "competitor_s": competitor,\n                            "accepted": accepted,\n                        })\n\n                refined = []\n                changed_s = 0.0\n                overlap_s = 0.0\n\n                for start, end, ca, pa in intervals:\n                    chosen = ca\n\n                    # Outside Community-1 overlap, preserve its prediction.\n                    if len(ca) >= 2:\n                        overlap_s += end - start\n                        # No guessing for unmapped or empty PixIT activity.\n                        if pa and all(label in mapping for label in pa):\n                            chosen = {mapping[label] for label in pa}\n\n                    if chosen != ca:\n                        changed_s += end - start\n\n                    for speaker in sorted(chosen):\n                        refined.append({\n                            "speaker": speaker,\n                            "start": start,\n                            "end": end,\n                        })\n\n                # Compact consecutive/overlapping activity per speaker.\n                compact = []\n                for speaker in sorted({t["speaker"] for t in refined}):\n                    pieces = sorted(\n                        [t for t in refined if t["speaker"] == speaker],\n                        key=lambda t: (t["start"], t["end"]),\n                    )\n                    merged = []\n                    for turn in pieces:\n                        if merged and turn["start"] <= merged[-1]["end"] + 1e-8:\n                            merged[-1]["end"] = max(\n                                merged[-1]["end"], turn["end"]\n                            )\n                        else:\n                            merged.append(dict(turn))\n                    compact.extend(merged)\n                compact.sort(key=lambda t: (t["start"], t["end"], t["speaker"]))\n\n                payload = {\n                    "clip_id": cid,\n                    "strategy": "pixit_refine_community_overlap_only_v1",\n                    "pixit_valid": valid,\n                    "fallback_reason": pixit.get("failure_reason"),\n                    "mapping": mapping,\n                    "changed_wallclock_s": changed_s,\n                    "community_overlap_s": overlap_s,\n                    "turns": compact,\n                }\n                (output / f"{cid}.json").write_text(\n                    json.dumps(payload, indent=2)\n                )\n\n                records.append({\n                    "clip_id": cid,\n                    "duration": duration,\n                    "community": community,\n                    "pixit": pturns,\n                    "refined": compact,\n                    "valid": valid,\n                    "changed_s": changed_s,\n                })\n\n            rows = []\n            summaries = []\n            comparisons = [\n                ("all12", "Community1", records, "community"),\n                ("all12", "Overlap-refined Community1", records, "refined"),\n            ]\n            valid_records = [r for r in records if r["valid"]]\n            comparisons += [\n                ("valid_pixit_only", "Community1", valid_records, "community"),\n                ("valid_pixit_only", "PixIT raw", valid_records, "pixit"),\n            ]\n\n            for scope, model, subset, field in comparisons:\n                der = DiarizationErrorRate(collar=0, skip_overlap=False)\n                jer = JaccardErrorRate(collar=0, skip_overlap=False)\n                model_rows = []\n\n                for record in subset:\n                    cid = record["clip_id"]\n                    duration = record["duration"]\n                    reference = annotation(gt[cid]["turns"], cid, duration)\n                    hypothesis = annotation(record[field], cid, duration)\n                    uem = Timeline([Segment(0, duration)])\n\n                    details = der(\n                        reference, hypothesis, uem=uem, detailed=True\n                    )\n                    j = jer(reference, hypothesis, uem=uem)\n                    row = {\n                        "clip_id": cid, "scope": scope, "model": model,\n                        "DER_pct": 100 * details["diarization error rate"],\n                        "JER_pct": 100 * j,\n                        "reference_speakers": len(reference.labels()),\n                        "predicted_speakers": len(hypothesis.labels()),\n                        "speaker_count_correct": (\n                            len(reference.labels()) == len(hypothesis.labels())\n                        ),\n                        "missed_s": details["missed detection"],\n                        "false_alarm_s": details["false alarm"],\n                        "confusion_s": details["confusion"],\n                        "reference_speaker_s": details["total"],\n                    }\n                    rows.append(row)\n                    model_rows.append(row)\n\n                if model_rows:\n                    frame = pd.DataFrame(model_rows)\n                    total = frame.reference_speaker_s.sum()\n                    summaries.append({\n                        "scope": scope, "model": model, "clips": len(frame),\n                        "pooled_DER_pct": 100 * abs(der),\n                        "speaker_weighted_JER_pct": 100 * abs(jer),\n                        "macro_DER_pct": frame.DER_pct.mean(),\n                        "speaker_count_accuracy_pct": (\n                            100 * frame.speaker_count_correct.mean()\n                        ),\n                        "missed_contribution_pct": 100 * frame.missed_s.sum()/total,\n                        "false_alarm_contribution_pct": (\n                            100 * frame.false_alarm_s.sum()/total\n                        ),\n                        "confusion_contribution_pct": (\n                            100 * frame.confusion_s.sum()/total\n                        ),\n                    })\n\n            table = pd.DataFrame(rows)\n            summary = pd.DataFrame(summaries)\n            table.to_csv(output / "per_clip.csv", index=False)\n            summary.to_csv(output / "summary.csv", index=False)\n            pd.DataFrame(mapping_rows).to_csv(\n                output / "speaker_mapping.csv", index=False\n            )\n\n            print("\\nSUMMARY:")\n            print(summary.round(2).to_string(index=False))\n            print("\\nALL-12 PER-CLIP DER:")\n            print(table[table.scope.eq("all12")].pivot(\n                index="clip_id", columns="model", values="DER_pct"\n            ).round(2).to_string())\n            print("\\nChanged seconds by clip:")\n            for record in records:\n                print(\n                    record["clip_id"],\n                    round(record["changed_s"], 3),\n                    "fallback" if not record["valid"] else "",\n                )\n            print("\\nDevelopment experiment; references used for scoring only.")\n        '), encoding='utf-8')
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    subprocess.run([str(root / 'diarizen_env/bin/python'), '-I', '-u', str(script)], env=env, check=True)
    remote = 'Sarvam_Assignment/results/pixit_diarization_refinement'
    fs.makedirs(remote, exist_ok=True)
    for path in output.iterdir():
        if path.suffix in ('.json', '.csv'):
            fs.put(str(path), f'{remote}/{path.name}')
    print('\nPredictions and score tables saved to Drive.')
    print('No ASR rerun: previous cpWER/WDER do not score this new timeline.')

def run_diarization_fusion(fs):
    import os
    import subprocess
    import textwrap
    from pathlib import Path
    root = Path('/content/Sarvam_Work')
    folder = root / 'results/diarization_fusion_v1'
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / 'evaluate.py'
    script.write_text(textwrap.dedent('\n            import json\n            from pathlib import Path\n\n            import numpy as np\n            import pandas as pd\n            import soundfile as sf\n            from scipy.optimize import linear_sum_assignment\n            from pyannote.core import Annotation, Segment, Timeline\n            from pyannote.metrics.diarization import (\n                DiarizationErrorRate, JaccardErrorRate,\n            )\n\n            root = Path("/content/Sarvam_Work")\n            results = root / "results"\n            folder = results / "diarization_fusion_v1"\n\n            manifest = json.loads(\n                (results / "asr_chunk_manifest.json").read_text()\n            )\n            ids = sorted({c["clip_id"] for c in manifest})\n            development = {\n                item["clip_id"] for item in json.loads(\n                    (results / "whisper_context_v1/selection_12.json").read_text()\n                )\n            }\n            gt = json.loads(\n                (root / "data/ground_truth.json").read_text(encoding="utf-8")\n            )\n\n            def active(turns, timestamp):\n                return {\n                    str(t["speaker"]) for t in turns\n                    if t["start"] <= timestamp < t["end"]\n                }\n\n            def compact(turns):\n                output = []\n                for speaker in sorted({t["speaker"] for t in turns}):\n                    merged = []\n                    for turn in sorted(\n                        [t for t in turns if t["speaker"] == speaker],\n                        key=lambda t: (t["start"], t["end"]),\n                    ):\n                        if turn["end"] <= turn["start"]:\n                            continue\n                        if merged and turn["start"] <= merged[-1]["end"] + 1e-8:\n                            merged[-1]["end"] = max(\n                                merged[-1]["end"], turn["end"]\n                            )\n                        else:\n                            merged.append(dict(turn))\n                    output.extend(merged)\n                return sorted(\n                    output, key=lambda t: (t["start"], t["end"], t["speaker"])\n                )\n\n            def annotation(turns, cid, duration):\n                result = Annotation(uri=cid)\n                for i, turn in enumerate(turns):\n                    start = max(0.0, float(turn["start"]))\n                    end = min(duration, float(turn["end"]))\n                    if end > start:\n                        result[Segment(start, end), i] = str(turn["speaker"])\n                return result.support()\n\n            predictions = {}\n            mapping_rows = []\n\n            for index, cid in enumerate(ids, 1):\n                duration = sf.info(\n                    str(root / "audio" / f"{cid}.wav")\n                ).duration\n                cturns = compact(json.loads(\n                    (results / f"{cid}.community1.json").read_text()\n                )["turns"])\n                dturns = compact(json.loads(\n                    (results / "diarizen_v2" / f"{cid}.json").read_text()\n                )["turns"])\n\n                clabels = sorted({t["speaker"] for t in cturns})\n                dlabels = sorted({t["speaker"] for t in dturns})\n                bounds = sorted({\n                    0.0, duration,\n                    *[\n                        max(0.0, min(duration, float(v)))\n                        for t in cturns + dturns\n                        for v in (t["start"], t["end"])\n                    ],\n                })\n\n                agreement = np.zeros((len(clabels), len(dlabels)))\n                for start, end in zip(bounds, bounds[1:]):\n                    ca = active(cturns, (start + end) / 2)\n                    da = active(dturns, (start + end) / 2)\n                    # Prefer unambiguous evidence for identity mapping.\n                    if len(ca) == 1 and len(da) == 1:\n                        agreement[\n                            clabels.index(next(iter(ca))),\n                            dlabels.index(next(iter(da))),\n                        ] += end - start\n\n                mapping = {}\n                if agreement.size:\n                    ri, hi = linear_sum_assignment(-agreement)\n                    for r, h in zip(ri, hi):\n                        seconds = float(agreement[r, h])\n                        alternatives = np.delete(agreement[r], h)\n                        competitor = (\n                            float(alternatives.max()) if alternatives.size else 0\n                        )\n                        accepted = seconds >= 1.0 and seconds > competitor\n                        if accepted:\n                            mapping[dlabels[h]] = clabels[r]\n                        mapping_rows.append({\n                            "clip_id": cid,\n                            "community_speaker": clabels[r],\n                            "diarizen_speaker": dlabels[h],\n                            "exclusive_agreement_s": seconds,\n                            "accepted": accepted,\n                        })\n\n                # Preserve unmatched DiariZen identities as distinct labels.\n                mapped_d = [\n                    {\n                        **t,\n                        "speaker": mapping.get(\n                            t["speaker"], "DZ_UNMATCHED_" + str(t["speaker"])\n                        ),\n                    }\n                    for t in dturns\n                ]\n\n                # Main candidate: average nearby, same-speaker boundaries.\n                # Fixed 0.5-second eligibility; no reference information used.\n                averaged = []\n                reverse_mapped = set(mapping.values())\n                for turn in cturns:\n                    updated = dict(turn)\n                    if turn["speaker"] in reverse_mapped:\n                        same = [\n                            t for t in mapped_d\n                            if t["speaker"] == turn["speaker"]\n                        ]\n                        for field in ("start", "end"):\n                            if same:\n                                nearest = min(\n                                    same,\n                                    key=lambda t: abs(t[field] - turn[field]),\n                                )[field]\n                                if abs(nearest - turn[field]) <= 0.5:\n                                    updated[field] = (nearest + turn[field]) / 2\n                    if updated["end"] <= updated["start"]:\n                        updated = dict(turn)\n                    averaged.append(updated)\n\n                # Diagnostic extremes: retain either system\'s activity,\n                # or retain only activity supported by both.\n                union, intersection = [], []\n                for start, end in zip(bounds, bounds[1:]):\n                    midpoint = (start + end) / 2\n                    ca = active(cturns, midpoint)\n                    da = active(mapped_d, midpoint)\n                    for speaker in ca | da:\n                        union.append({\n                            "speaker": speaker, "start": start, "end": end\n                        })\n                    for speaker in ca & da:\n                        intersection.append({\n                            "speaker": speaker, "start": start, "end": end\n                        })\n\n                variants = {\n                    "Community1": cturns,\n                    "DiariZen": dturns,\n                    "Boundary average": compact(averaged),\n                    "Union diagnostic": compact(union),\n                    "Intersection diagnostic": compact(intersection),\n                }\n                predictions[cid] = (duration, variants)\n\n                # Save primary candidate for possible downstream ASR.\n                (folder / f"{cid}.json").write_text(json.dumps({\n                    "clip_id": cid,\n                    "strategy": "mapped_boundary_average_max05s_v1",\n                    "speaker_mapping": mapping,\n                    "turns": variants["Boundary average"],\n                }, indent=2))\n\n                if index % 20 == 0 or index == len(ids):\n                    print(f"Prepared fusion: {index}/{len(ids)}", flush=True)\n\n            rows = []\n            summaries = []\n            scopes = {\n                "development12": [cid for cid in ids if cid in development],\n                "remaining87": [cid for cid in ids if cid not in development],\n                "all99": ids,\n            }\n\n            for scope, scope_ids in scopes.items():\n                for model in (\n                    "Community1", "DiariZen", "Boundary average",\n                    "Union diagnostic", "Intersection diagnostic",\n                ):\n                    der = DiarizationErrorRate(collar=0, skip_overlap=False)\n                    jer = JaccardErrorRate(collar=0, skip_overlap=False)\n                    current = []\n\n                    for cid in scope_ids:\n                        duration, variants = predictions[cid]\n                        reference = annotation(gt[cid]["turns"], cid, duration)\n                        hypothesis = annotation(variants[model], cid, duration)\n                        uem = Timeline([Segment(0, duration)])\n                        details = der(\n                            reference, hypothesis, uem=uem, detailed=True\n                        )\n                        j = jer(reference, hypothesis, uem=uem)\n                        row = {\n                            "clip_id": cid, "scope": scope, "model": model,\n                            "DER_pct": 100 * details["diarization error rate"],\n                            "JER_pct": 100 * j,\n                            "reference_speakers": len(reference.labels()),\n                            "predicted_speakers": len(hypothesis.labels()),\n                            "speaker_count_correct": (\n                                len(reference.labels()) == len(hypothesis.labels())\n                            ),\n                            "missed_s": details["missed detection"],\n                            "false_alarm_s": details["false alarm"],\n                            "confusion_s": details["confusion"],\n                            "reference_speaker_s": details["total"],\n                        }\n                        rows.append(row)\n                        current.append(row)\n\n                    frame = pd.DataFrame(current)\n                    total = frame.reference_speaker_s.sum()\n                    summaries.append({\n                        "scope": scope, "model": model, "clips": len(frame),\n                        "pooled_DER_pct": 100 * abs(der),\n                        "speaker_weighted_JER_pct": 100 * abs(jer),\n                        "macro_DER_pct": frame.DER_pct.mean(),\n                        "speaker_count_accuracy_pct": (\n                            100 * frame.speaker_count_correct.mean()\n                        ),\n                        "missed_contribution_pct": (\n                            100 * frame.missed_s.sum() / total\n                        ),\n                        "false_alarm_contribution_pct": (\n                            100 * frame.false_alarm_s.sum() / total\n                        ),\n                        "confusion_contribution_pct": (\n                            100 * frame.confusion_s.sum() / total\n                        ),\n                    })\n\n            table = pd.DataFrame(rows)\n            summary = pd.DataFrame(summaries)\n            table.to_csv(folder / "per_clip.csv", index=False)\n            summary.to_csv(folder / "summary.csv", index=False)\n            pd.DataFrame(mapping_rows).to_csv(\n                folder / "speaker_mapping.csv", index=False\n            )\n\n            print("\\nSUMMARY:")\n            print(summary.round(2).to_string(index=False))\n\n            primary = table[\n                table.scope.eq("all99")\n                & table.model.isin(["Community1", "Boundary average"])\n            ].pivot(index="clip_id", columns="model", values="DER_pct")\n            delta = primary["Boundary average"] - primary["Community1"]\n            print("\\nBoundary averaging vs Community-1, all 99:")\n            print("Improved:", int((delta < -1e-8).sum()))\n            print("Worsened:", int((delta > 1e-8).sum()))\n            print("Unchanged:", int((delta.abs() <= 1e-8).sum()))\n        '), encoding='utf-8')
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    subprocess.run([str(root / 'diarizen_env/bin/python'), '-I', '-u', str(script)], env=env, check=True)
    remote = 'Sarvam_Assignment/results/diarization_fusion_v1'
    fs.makedirs(remote, exist_ok=True)
    for path in folder.iterdir():
        if path.suffix in ('.json', '.csv'):
            fs.put(str(path), f'{remote}/{path.name}')
    print('\nFusion predictions and scores saved to Drive.')
    print('Existing ASR scores do not evaluate the changed boundaries.')

def test_sepformer(fs):
    import os
    import json
    import subprocess
    import textwrap
    from pathlib import Path
    from IPython.display import Audio, display
    root = Path('/content/Sarvam_Work')
    folder = root / 'results/sepformer_smoke'
    folder.mkdir(parents=True, exist_ok=True)
    mixture = root / 'results/pixit_smoke/mixture.wav'
    if not mixture.exists():
        raise FileNotFoundError(mixture)
    script = folder / 'separate.py'
    script.write_text(textwrap.dedent('\n            import json\n            import time\n            from pathlib import Path\n\n            import numpy as np\n            import soundfile as sf\n            import torch\n            import torchaudio\n            from speechbrain.inference.separation import SepformerSeparation\n\n            root = Path("/content/Sarvam_Work")\n            folder = root / "results/sepformer_smoke"\n            model_id = "speechbrain/sepformer-whamr16k"\n\n            print("Loading SepFormer...", flush=True)\n            separator = SepformerSeparation.from_hparams(\n                source=model_id,\n                savedir=str(folder / "model"),\n                run_opts={"device": "cuda"},\n            )\n\n            audio, sr = sf.read(\n                str(root / "results/pixit_smoke/mixture.wav"),\n                dtype="float32",\n            )\n            assert audio.ndim == 1\n\n            model_sr = int(separator.hparams.sample_rate)\n            waveform = torch.from_numpy(audio).unsqueeze(0)\n            if sr != model_sr:\n                waveform = torchaudio.functional.resample(\n                    waveform, sr, model_sr\n                )\n            waveform = waveform.to("cuda")\n\n            started = time.perf_counter()\n            with torch.inference_mode():\n                separated = separator.separate_batch(waveform)\n            torch.cuda.synchronize()\n            elapsed = time.perf_counter() - started\n\n            # SpeechBrain output: batch, samples, sources.\n            data = separated[0].detach().cpu()\n            if data.ndim != 2 or data.shape[1] != 2:\n                raise ValueError(f"Unexpected output shape: {data.shape}")\n\n            if model_sr != 16000:\n                data = torchaudio.functional.resample(\n                    data.T, model_sr, 16000\n                ).T\n\n            data = data.numpy()\n            if not np.isfinite(data).all():\n                raise ValueError("Non-finite separated audio")\n\n            peak = float(np.max(np.abs(data))) if data.size else 0\n            gain = min(1.0, 0.99 / peak) if peak > 0 else 1.0\n\n            files = []\n            for index in range(2):\n                name = f"source_{index:02d}.wav"\n                sf.write(\n                    folder / name,\n                    data[:, index] * gain,\n                    16000,\n                    subtype="PCM_16",\n                )\n                files.append(name)\n\n            metadata = {\n                "model": model_id,\n                "model_sample_rate": model_sr,\n                "output_sample_rate": 16000,\n                "runtime_s": elapsed,\n                "shared_gain": gain,\n                "sources": files,\n                "speaker_mapping": "not established",\n            }\n            (folder / "prediction.json").write_text(\n                json.dumps(metadata, indent=2)\n            )\n            print(f"Separation complete in {elapsed:.1f}s", flush=True)\n        '), encoding='utf-8')
    metadata_path = folder / 'prediction.json'
    if not (metadata_path.exists() and (folder / 'source_00.wav').exists() and (folder / 'source_01.wav').exists()):
        env = os.environ.copy()
        for name in ('PYTHONPATH', 'PYTHONHOME'):
            env.pop(name, None)
        env['PYTHONNOUSERSITE'] = '1'
        subprocess.run([str(root / 'pixit_env/bin/python'), '-I', '-u', str(script)], env=env, check=True)
    else:
        print('Using cached SepFormer output.')
    metadata = json.loads(metadata_path.read_text())
    remote = 'Sarvam_Assignment/results/sepformer_smoke'
    fs.makedirs(remote, exist_ok=True)
    for name in ['prediction.json', *metadata['sources']]:
        fs.put(str(folder / name), f'{remote}/{name}')
    print('\nORIGINAL MIXTURE:')
    display(Audio(filename=str(mixture)))
    for name in metadata['sources']:
        print(f'\nSEPARATED {name}:')
        display(Audio(filename=str(folder / name)))
    print('\nOutputs saved to Drive. Source identities are not mapped.')

def compare_sepformer_asr(fs):
    import os
    import json
    import math
    import hashlib
    from pathlib import Path
    import requests
    import soundfile as sf
    root = Path('/content/Sarvam_Work')
    folder = root / 'results/sepformer_smoke'
    pixit_folder = root / 'results/pixit_smoke'
    remote = 'Sarvam_Assignment/results/sepformer_smoke'
    fs.makedirs(remote, exist_ok=True)
    metadata = json.loads((folder / 'prediction.json').read_text())
    selection = json.loads((pixit_folder / 'selection.json').read_text())
    previous = json.loads((pixit_folder / 'saaras_comparison.json').read_text(encoding='utf-8'))
    cache_path = folder / 'saaras_comparison.json'
    remote_path = f'{remote}/{cache_path.name}'
    if not cache_path.exists() and fs.exists(remote_path):
        fs.get(remote_path, str(cache_path))
    cache = json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {'selection': selection, 'separator': metadata['model'], 'asr_model': 'saaras:v4', 'responses': {}}
    pending = []
    for filename in metadata['sources']:
        path = folder / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        duration = sf.info(str(path)).duration
        if not 0 < duration < 30:
            raise ValueError(f'Unexpected duration: {filename}')
        saved = cache['responses'].get(filename)
        if not saved or saved.get('sha256') != digest:
            pending.append((filename, digest, duration))
    estimate = sum((max(1, math.ceil(duration)) for _, _, duration in pending)) / 3600 * 30
    print(f'New calls: {len(pending)} | Estimated cost at ₹30/hour: ₹{estimate:.2f}', flush=True)
    if estimate > 2:
        raise RuntimeError('Estimate exceeds ₹2; no calls made.')
    key = os.environ.get('SARVAM_API_KEY')
    if pending and (not key):
        raise RuntimeError('SARVAM_API_KEY is missing.')
    for filename, digest, duration in pending:
        with (folder / filename).open('rb') as audio_file:
            response = requests.post('https://api.sarvam.ai/speech-to-text', headers={'api-subscription-key': key}, data={'model': 'saaras:v4', 'mode': 'transcribe', 'language_code': 'unknown'}, files={'file': (filename, audio_file, 'audio/wav')}, timeout=(15, 120))
        if not response.ok:
            raise RuntimeError(f'HTTP {response.status_code}: {response.text[:800]}')
        result = response.json()
        if not isinstance(result.get('transcript'), str):
            raise ValueError('Response missing transcript')
        cache['responses'][filename] = {'sha256': digest, 'duration_s': duration, 'transcript': result['transcript'], 'language_code': result.get('language_code'), 'raw_response': result}
        temporary = cache_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(cache_path)
        fs.put(str(cache_path), remote_path)
        print('Saved:', filename, flush=True)
    print(f"\nCLIP: {selection['clip_id']}\nWINDOW: {selection['window_start']:.2f}–{selection['window_end']:.2f}s")
    print('\nORIGINAL MIXTURE → SAARAS:')
    print(previous['responses']['mixture.wav']['transcript'])
    for source in metadata['sources']:
        answer = cache['responses'][source]
        print(f"\nSEPFORMER {source} ({answer['language_code']}):")
        print(answer['transcript'] or '[EMPTY]')
    print('\nPREVIOUS PIXIT OUTPUTS:')
    for filename, answer in previous['responses'].items():
        if filename != 'mixture.wav':
            print(f'\n{filename}:')
            print(answer['transcript'] or '[EMPTY]')
    gt = json.loads((root / 'data/ground_truth.json').read_text(encoding='utf-8'))
    print('\nREFERENCE TURNS INTERSECTING WINDOW:')
    print('Boundary turns include text outside this window.')
    for turn in sorted(gt[selection['clip_id']]['turns'], key=lambda t: t['start']):
        if turn['end'] > selection['window_start'] and turn['start'] < selection['window_end']:
            print(f"\n{turn['speaker']} [{turn['start']:.2f}–{turn['end']:.2f}]:\n{turn.get('text', '')}")
    print('\nSaved to Drive. No window-level WER claimed.')

def evaluate_selective_sepformer(fs):
    import io
    import os
    import re
    import json
    import math
    import hashlib
    import unicodedata
    from pathlib import Path
    from collections import defaultdict
    import numpy as np
    import pandas as pd
    import soundfile as sf
    import requests
    from scipy.optimize import linear_sum_assignment
    from jiwer import process_words
    from meeteval.wer.wer.cp import cp_word_error_rate
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    source_dir = results / 'sepformer_smoke'
    folder = results / 'sepformer_selective_v1'
    folder.mkdir(parents=True, exist_ok=True)
    remote = 'Sarvam_Assignment/results/sepformer_selective_v1'
    fs.makedirs(remote, exist_ok=True)
    selection = json.loads((results / 'pixit_smoke/selection.json').read_text())
    cid = selection['clip_id']
    audio, sr = sf.read(str(root / 'audio' / f'{cid}.wav'), dtype='float32')
    assert sr == 16000 and audio.ndim == 1
    turns = json.loads((results / f'{cid}.community1.json').read_text())['turns']
    baseline = json.loads((results / 'sarvam_subset12_v1' / f'{cid}.json').read_text(encoding='utf-8'))
    gt = json.loads((root / 'data/ground_truth.json').read_text(encoding='utf-8'))
    window_first = round(selection['window_start'] * sr)
    window_last = round(selection['window_end'] * sr)
    source_audio = []
    for name in ('source_00.wav', 'source_01.wav'):
        wave, source_sr = sf.read(str(source_dir / name), dtype='float32')
        assert source_sr == sr and wave.ndim == 1
        source_audio.append(wave)
    length = min(window_last - window_first, *(len(wave) for wave in source_audio))
    window_last = window_first + length
    sources = np.stack([wave[:length] for wave in source_audio])
    labels = sorted({str(t['speaker']) for t in turns})
    activity = np.zeros((len(labels), length), dtype=bool)
    for turn in turns:
        first = max(window_first, round(turn['start'] * sr))
        last = min(window_last, round(turn['end'] * sr))
        if last > first:
            activity[labels.index(str(turn['speaker'])), first - window_first:last - window_first] = True
    count = activity.sum(axis=0)
    overlap = count == 2
    overlap_labels = [label for i, label in enumerate(labels) if np.any(activity[i] & overlap)]
    if len(overlap_labels) != 2:
        raise RuntimeError(f'Expected two overlapping identities, got {overlap_labels}. No API calls made.')
    evidence = np.zeros((2, 2))
    clean_seconds = []
    for row, label in enumerate(overlap_labels):
        mask = activity[labels.index(label)] & (count == 1)
        clean_seconds.append(float(mask.sum() / sr))
        energies = np.sum(sources[:, mask] ** 2, axis=1)
        total = float(energies.sum())
        if total > 0:
            evidence[row] = energies / total
    row_indices, columns = linear_sum_assignment(-evidence)
    mapping = {}
    mapping_report = []
    for row, column in zip(row_indices, columns):
        margin = float(evidence[row, column] - evidence[row, 1 - column])
        accepted = clean_seconds[row] >= 0.25 and margin >= 0.1
        if accepted:
            mapping[overlap_labels[row]] = int(column)
        mapping_report.append({'community_speaker': overlap_labels[row], 'source_channel': int(column), 'solo_context_s': clean_seconds[row], 'energy_share': float(evidence[row, column]), 'margin': margin, 'accepted': accepted})
    print('AUDIO-BASED SOURCE MAPPING:')
    print(pd.DataFrame(mapping_report).round(3).to_string(index=False))
    cache_path = folder / f'{cid}.json'
    if not cache_path.exists() and fs.exists(f'{remote}/{cache_path.name}'):
        fs.get(f'{remote}/{cache_path.name}', str(cache_path))
    payload = json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {'clip_id': cid, 'strategy': 'sepformer_window_overlap_splice_v1', 'mapping': mapping_report, 'responses': {}}
    assert payload['strategy'] == 'sepformer_window_overlap_splice_v1'

    def save():
        temporary = cache_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(cache_path)
        fs.put(str(cache_path), f'{remote}/{cache_path.name}')
    plans = []
    for chunk in baseline['chunks']:
        first, last = (chunk['start_sample'], chunk['end_sample'])
        speaker = str(chunk['speaker'])
        a, b = (max(first, window_first), min(last, window_last))
        if speaker not in mapping or b <= a:
            plans.append({'baseline': chunk, 'changed': False})
            continue
        local_mask = overlap[a - window_first:b - window_first] & activity[labels.index(speaker), a - window_first:b - window_first]
        if not np.any(local_mask):
            plans.append({'baseline': chunk, 'changed': False})
            continue
        mask = np.zeros(last - first, dtype=np.float32)
        mask[a - first:b - first] = local_mask
        width = min(161, len(mask))
        if width > 1:
            mask *= np.convolve(mask, np.ones(width) / width, mode='same').astype(np.float32)
        replacement = audio[first:last].copy()
        replacement[a - first:b - first] = sources[mapping[speaker], a - window_first:b - window_first]
        hybrid = (audio[first:last] * (1 - mask) + replacement * mask).astype(np.float32)
        buffer = io.BytesIO()
        sf.write(buffer, hybrid, sr, format='WAV', subtype='PCM_16')
        content = buffer.getvalue()
        plans.append({'baseline': chunk, 'changed': True, 'audio': content, 'digest': hashlib.sha256(content).hexdigest()})
    pending = [p for p in plans if p['changed'] and p['digest'] not in payload['responses']]
    estimate = sum((max(1, math.ceil(p['baseline']['end'] - p['baseline']['start'])) for p in pending)) / 3600 * 30
    print(f"\nChanged chunks: {sum((p['changed'] for p in plans))} | New calls: {len(pending)} | Estimate: ₹{estimate:.2f}", flush=True)
    if estimate > 3:
        raise RuntimeError('Estimate exceeds ₹3; no API calls made.')
    key = os.environ.get('SARVAM_API_KEY')
    if pending and (not key):
        raise RuntimeError('SARVAM_API_KEY missing.')
    for index, plan in enumerate(pending, 1):
        response = requests.post('https://api.sarvam.ai/speech-to-text', headers={'api-subscription-key': key}, data={'model': 'saaras:v4', 'mode': 'transcribe', 'language_code': 'unknown'}, files={'file': ('hybrid.wav', plan['audio'], 'audio/wav')}, timeout=(15, 120))
        if not response.ok:
            raise RuntimeError(f'HTTP {response.status_code}: {response.text[:800]}')
        answer = response.json()
        if not isinstance(answer.get('transcript'), str):
            raise ValueError('Missing transcript')
        payload['responses'][plan['digest']] = answer
        save()
        print(f'Saved {index}/{len(pending)}', flush=True)
    improved = []
    for plan in plans:
        chunk = dict(plan['baseline'])
        if plan['changed']:
            chunk['text'] = payload['responses'][plan['digest']]['transcript']
        chunk['audio_strategy'] = 'sepformer_overlap_splice' if plan['changed'] else 'original'
        improved.append(chunk)
    payload['chunks'] = improved
    payload['complete'] = True
    save()

    def normalize(turns, remove):
        grouped = defaultdict(list)
        words, speakers = ([], [])
        for turn in sorted(turns, key=lambda t: (t['start'], t['end'])):
            text = unicodedata.normalize('NFC', turn.get('text', '')).casefold()
            text = re.sub('<\\s*(?:noise|unintelligible)\\s*>', ' ', text, flags=re.I)
            if remove:
                text = re.sub('\\([^()]*\\)', ' ', text)
            text = ''.join((' ' if unicodedata.category(c).startswith('P') else c for c in text))
            tokens = text.split()
            speaker = str(turn['speaker'])
            grouped[speaker].extend(tokens)
            words.extend(tokens)
            speakers.extend([speaker] * len(tokens))
        return ({s: ' '.join(w) for s, w in grouped.items() if w}, words, speakers)

    def attribution(rw, rs, hw, hs):
        if not hw:
            return (0, 0)
        alignment = process_words(' '.join(rw), ' '.join(hw))
        pairs = []
        for block in alignment.alignments[0]:
            if block.type == 'equal':
                pairs.extend(((rs[r], hs[h]) for r, h in zip(range(block.ref_start_idx, block.ref_end_idx), range(block.hyp_start_idx, block.hyp_end_idx))))
        if not pairs:
            return (0, 0)
        rl = sorted({r for r, _ in pairs})
        hl = sorted({h for _, h in pairs})
        counts = np.zeros((len(rl), len(hl)), dtype=int)
        for r, h in pairs:
            counts[rl.index(r), hl.index(h)] += 1
        ri, hi = linear_sum_assignment(-counts)
        return (len(pairs), len(pairs) - int(counts[ri, hi].sum()))
    rows = []
    for policy, remove in (('literal', False), ('without_parenthesized_text', True)):
        reference, rw, rs = normalize(gt[cid]['turns'], remove)
        for model, turns in (('Community1 + Saaras', baseline['chunks']), ('Selective SepFormer + Saaras', improved)):
            hypothesis, hw, hs = normalize(turns, remove)
            score = cp_word_error_rate(reference, hypothesis, reference_sort=False, hypothesis_sort=False)
            aligned, wrong = attribution(rw, rs, hw, hs)
            rows.append({'model': model, 'normalization': policy, 'cpWER_pct': 100 * score.errors / score.length, 'WDER_pct': 100 * wrong / aligned if aligned else None, 'alignment_coverage_pct': 100 * aligned / len(rw), 'substitutions': score.substitutions, 'deletions': score.deletions, 'insertions': score.insertions})
    table = pd.DataFrame(rows)
    comparison_path = folder / 'comparison.csv'
    table.to_csv(comparison_path, index=False)
    fs.put(str(comparison_path), f'{remote}/{comparison_path.name}')
    print('\nFULL-CLIP COMPARISON:')
    print(table.round(2).to_string(index=False))
    print('\nDER/JER unchanged: Community-1 timeline preserved.')
    print('Only the selected window was enhanced; original audio elsewhere.')
    print('Single development clip. Outputs saved to Drive.')

def prepare_sepformer_subset(fs):
    import os
    import json
    import shutil
    import subprocess
    import textwrap
    from pathlib import Path
    import soundfile as sf
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    folder = results / 'sepformer_subset12'
    folder.mkdir(parents=True, exist_ok=True)
    selected = json.loads((results / 'whisper_context_v1/selection_12.json').read_text())
    plans = []
    for item in selected:
        cid = item['clip_id']
        local = folder / cid
        local.mkdir(exist_ok=True)
        turns = json.loads((results / f'{cid}.community1.json').read_text())['turns']
        audio_path = root / 'audio' / f'{cid}.wav'
        info = sf.info(str(audio_path))
        duration = info.duration
        bounds = sorted({0.0, duration, *[max(0.0, min(duration, float(value))) for turn in turns for value in (turn['start'], turn['end'])]})
        regions = []
        for start, end in zip(bounds, bounds[1:]):
            midpoint = (start + end) / 2
            active = frozenset((str(t['speaker']) for t in turns if t['start'] <= midpoint < t['end']))
            if len(active) == 2:
                if regions and regions[-1]['speakers'] == active and (abs(regions[-1]['end'] - start) < 1e-07):
                    regions[-1]['end'] = end
                else:
                    regions.append({'start': start, 'end': end, 'speakers': active})
        if not regions:
            plans.append({'clip_id': cid, 'fallback': True, 'reason': 'No predicted two-speaker overlap'})
            continue
        region = max(regions, key=lambda r: r['end'] - r['start'])
        center = (region['start'] + region['end']) / 2
        start = max(0.0, center - 10)
        end = min(duration, start + 20)
        plan = {'clip_id': cid, 'fallback': False, 'window_start': start, 'window_end': end, 'predicted_overlap_start': region['start'], 'predicted_overlap_end': region['end'], 'target_speakers': sorted(region['speakers'])}
        plans.append(plan)
        mixture_path = local / 'mixture.wav'
        if not mixture_path.exists():
            audio, sr = sf.read(str(audio_path), start=round(start * 16000), stop=round(end * 16000), dtype='float32')
            assert sr == 16000 and audio.ndim == 1
            sf.write(mixture_path, audio, sr, subtype='PCM_16')
    old_selection = json.loads((results / 'pixit_smoke/selection.json').read_text())
    old_folder = results / 'sepformer_smoke'
    for plan in plans:
        if not plan['fallback'] and plan['clip_id'] == old_selection['clip_id'] and (abs(plan['window_start'] - old_selection['window_start']) < 1e-07) and (abs(plan['window_end'] - old_selection['window_end']) < 1e-07):
            local = folder / plan['clip_id']
            for name in ('prediction.json', 'source_00.wav', 'source_01.wav'):
                if (old_folder / name).exists():
                    shutil.copy2(old_folder / name, local / name)
    manifest_path = folder / 'selection.json'
    manifest_path.write_text(json.dumps(plans, indent=2), encoding='utf-8')
    print('Eligible clips:', sum((not p['fallback'] for p in plans)), '/ 12', flush=True)
    script = folder / 'separate.py'
    script.write_text(textwrap.dedent('\n            import json, time\n            from pathlib import Path\n            import numpy as np\n            import soundfile as sf\n            import torch\n            import torchaudio\n            from speechbrain.inference.separation import SepformerSeparation\n\n            folder = Path("/content/Sarvam_Work/results/sepformer_subset12")\n            plans = json.loads((folder / "selection.json").read_text())\n            separator = None\n\n            for index, plan in enumerate(plans, 1):\n                cid = plan["clip_id"]\n                local = folder / cid\n                path = local / "prediction.json"\n\n                if plan["fallback"]:\n                    print(f"[{index}/12] fallback: {cid}", flush=True)\n                    continue\n\n                if (\n                    path.exists()\n                    and (local / "source_00.wav").exists()\n                    and (local / "source_01.wav").exists()\n                ):\n                    print(f"[{index}/12] cached: {cid}", flush=True)\n                    continue\n\n                if separator is None:\n                    print("Loading SepFormer once...", flush=True)\n                    separator = SepformerSeparation.from_hparams(\n                        source="speechbrain/sepformer-whamr16k",\n                        savedir="/content/Sarvam_Work/results/sepformer_smoke/model",\n                        run_opts={"device": "cuda"},\n                    )\n\n                audio, sr = sf.read(\n                    str(local / "mixture.wav"), dtype="float32"\n                )\n                model_sr = int(separator.hparams.sample_rate)\n                waveform = torch.from_numpy(audio).unsqueeze(0)\n                if sr != model_sr:\n                    waveform = torchaudio.functional.resample(\n                        waveform, sr, model_sr\n                    )\n\n                started = time.perf_counter()\n                with torch.inference_mode():\n                    separated = separator.separate_batch(waveform.to("cuda"))\n                torch.cuda.synchronize()\n                data = separated[0].detach().cpu()\n\n                if data.ndim != 2 or data.shape[1] != 2:\n                    raise ValueError(f"Unexpected source shape: {cid}: {data.shape}")\n                if model_sr != 16000:\n                    data = torchaudio.functional.resample(\n                        data.T, model_sr, 16000\n                    ).T\n\n                data = data.numpy()\n                if not np.isfinite(data).all():\n                    raise ValueError(f"Non-finite output: {cid}")\n\n                peak = float(np.max(np.abs(data))) if data.size else 0\n                gain = min(1.0, 0.99 / peak) if peak > 0 else 1.0\n                files = []\n                for channel in range(2):\n                    name = f"source_{channel:02d}.wav"\n                    sf.write(\n                        local / name, data[:, channel] * gain,\n                        16000, subtype="PCM_16",\n                    )\n                    files.append(name)\n\n                metadata = {\n                    **plan,\n                    "model": "speechbrain/sepformer-whamr16k",\n                    "runtime_s": time.perf_counter() - started,\n                    "shared_gain": gain,\n                    "sources": files,\n                }\n                temporary = path.with_suffix(".json.tmp")\n                temporary.write_text(json.dumps(metadata, indent=2))\n                temporary.replace(path)\n                print(f"[{index}/12] separated: {cid}", flush=True)\n\n            print("SepFormer subset separation complete.", flush=True)\n        '), encoding='utf-8')
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    remote = 'Sarvam_Assignment/results/sepformer_subset12'
    fs.makedirs(remote, exist_ok=True)
    fs.put(str(manifest_path), f'{remote}/selection.json')
    try:
        subprocess.run([str(root / 'pixit_env/bin/python'), '-I', '-u', str(script)], env=env, check=True)
    finally:
        for plan in plans:
            cid = plan['clip_id']
            local = folder / cid
            if (local / 'prediction.json').exists():
                fs.makedirs(f'{remote}/{cid}', exist_ok=True)
                for name in ('prediction.json', 'mixture.wav', 'source_00.wav', 'source_01.wav'):
                    if (local / name).exists():
                        fs.put(str(local / name), f'{remote}/{cid}/{name}')
    print('Windows and separated tracks saved to Drive.')
    print('Next: selective Saaras replacement and matched-subset scoring.')

def score_sepformer_subset(fs):
    import os, io, json, math, hashlib, re, unicodedata
    from pathlib import Path
    from collections import defaultdict
    import numpy as np
    import pandas as pd
    import soundfile as sf
    import requests
    from scipy.optimize import linear_sum_assignment
    from jiwer import process_words
    from meeteval.wer.wer.cp import cp_word_error_rate
    root = Path('/content/Sarvam_Work')
    results = root / 'results'
    folder = results / 'sepformer_subset12'
    remote = 'Sarvam_Assignment/results/sepformer_subset12'
    selection = json.loads((folder / 'selection.json').read_text())
    gt = json.loads((root / 'data/ground_truth.json').read_text(encoding='utf-8'))

    def save(payload, path, destination):
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)
        fs.put(str(path), destination)
    old_responses = {}
    old = results / 'sepformer_selective_v1'
    for path in old.glob('*.json'):
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('strategy') == 'sepformer_window_overlap_splice_v1':
            old_responses[data['clip_id']] = data.get('responses', {})
    plans = []
    for item in selection:
        cid = item['clip_id']
        local = folder / cid
        local.mkdir(exist_ok=True)
        baseline = json.loads((results / 'sarvam_subset12_v1' / f'{cid}.json').read_text(encoding='utf-8'))
        turns = json.loads((results / f'{cid}.community1.json').read_text())['turns']
        path = local / 'selective_saaras.json'
        destination = f'{remote}/{cid}/{path.name}'
        if not path.exists() and fs.exists(destination):
            fs.get(destination, str(path))
        payload = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'clip_id': cid, 'strategy': 'sepformer_window_overlap_splice_v1', 'responses': old_responses.get(cid, {})}
        chunk_plans = []
        mapping = {}
        reason = item.get('reason')
        mapping_report = []
        if not item['fallback']:
            audio, sr = sf.read(str(root / 'audio' / f'{cid}.wav'), dtype='float32')
            assert sr == 16000 and audio.ndim == 1
            first_window = round(item['window_start'] * sr)
            last_window = round(item['window_end'] * sr)
            waves = []
            for name in ('source_00.wav', 'source_01.wav'):
                wave, source_sr = sf.read(str(local / name), dtype='float32')
                assert source_sr == sr and wave.ndim == 1
                waves.append(wave)
            length = min(last_window - first_window, *(len(w) for w in waves))
            last_window = first_window + length
            sources = np.stack([w[:length] for w in waves])
            labels = sorted({str(t['speaker']) for t in turns})
            activity = np.zeros((len(labels), length), dtype=bool)
            for turn in turns:
                a = max(first_window, round(turn['start'] * sr))
                b = min(last_window, round(turn['end'] * sr))
                if b > a:
                    activity[labels.index(str(turn['speaker'])), a - first_window:b - first_window] = True
            count = activity.sum(axis=0)
            overlap = count == 2
            involved = [label for i, label in enumerate(labels) if np.any(activity[i] & overlap)]
            if len(involved) == 2:
                evidence = np.zeros((2, 2))
                clean = []
                for row, label in enumerate(involved):
                    mask = activity[labels.index(label)] & (count == 1)
                    clean.append(float(mask.sum() / sr))
                    energy = np.sum(sources[:, mask] ** 2, axis=1)
                    if energy.sum() > 0:
                        evidence[row] = energy / energy.sum()
                ri, hi = linear_sum_assignment(-evidence)
                for row, channel in zip(ri, hi):
                    margin = float(evidence[row, channel] - evidence[row, 1 - channel])
                    accepted = clean[row] >= 0.25 and margin >= 0.1
                    if accepted:
                        mapping[involved[row]] = int(channel)
                    mapping_report.append({'speaker': involved[row], 'channel': int(channel), 'solo_s': clean[row], 'margin': margin, 'accepted': accepted})
                if not mapping:
                    reason = 'Insufficient reliable solo-context mapping'
            else:
                reason = 'Window does not contain exactly two overlap identities'
        for chunk in baseline['chunks']:
            changed = False
            entry = {'baseline': chunk, 'changed': False}
            speaker = str(chunk['speaker'])
            if mapping and speaker in mapping:
                first, last = (chunk['start_sample'], chunk['end_sample'])
                a, b = (max(first, first_window), min(last, last_window))
                if b > a:
                    local_mask = overlap[a - first_window:b - first_window] & activity[labels.index(speaker), a - first_window:b - first_window]
                    if np.any(local_mask):
                        mask = np.zeros(last - first, dtype=np.float32)
                        mask[a - first:b - first] = local_mask
                        width = min(161, len(mask))
                        if width > 1:
                            mask *= np.convolve(mask, np.ones(width) / width, mode='same').astype(np.float32)
                        replacement = audio[first:last].copy()
                        replacement[a - first:b - first] = sources[mapping[speaker], a - first_window:b - first_window]
                        hybrid = (audio[first:last] * (1 - mask) + replacement * mask).astype(np.float32)
                        buffer = io.BytesIO()
                        sf.write(buffer, hybrid, sr, format='WAV', subtype='PCM_16')
                        content = buffer.getvalue()
                        entry.update({'changed': True, 'audio': content, 'digest': hashlib.sha256(content).hexdigest()})
            chunk_plans.append(entry)
        payload['mapping'] = mapping_report
        payload['fallback_reason'] = reason
        plans.append({'cid': cid, 'baseline': baseline, 'payload': payload, 'path': path, 'destination': destination, 'chunks': chunk_plans})
    pending = [(p, c) for p in plans for c in p['chunks'] if c['changed'] and c['digest'] not in p['payload']['responses']]
    cost = sum((max(1, math.ceil(c['baseline']['end'] - c['baseline']['start'])) for _, c in pending)) / 3600 * 30
    print(f'New API calls: {len(pending)} | Estimate: ₹{cost:.2f}', flush=True)
    if cost > 10:
        raise RuntimeError('Estimate exceeds ₹10; no calls made.')
    key = os.environ.get('SARVAM_API_KEY')
    if pending and (not key):
        raise RuntimeError('SARVAM_API_KEY missing')
    for i, (plan, chunk) in enumerate(pending, 1):
        response = requests.post('https://api.sarvam.ai/speech-to-text', headers={'api-subscription-key': key}, data={'model': 'saaras:v4', 'mode': 'transcribe', 'language_code': 'unknown'}, files={'file': ('hybrid.wav', chunk['audio'], 'audio/wav')}, timeout=(15, 120))
        if not response.ok:
            raise RuntimeError(f'HTTP {response.status_code}: {response.text[:800]}')
        answer = response.json()
        if not isinstance(answer.get('transcript'), str):
            raise ValueError('Missing transcript')
        plan['payload']['responses'][chunk['digest']] = answer
        save(plan['payload'], plan['path'], plan['destination'])
        print(f'Saved new response {i}/{len(pending)}', flush=True)

    def normalize(turns, remove):
        grouped = defaultdict(list)
        words, speakers = ([], [])
        for turn in sorted(turns, key=lambda t: (t['start'], t['end'])):
            text = unicodedata.normalize('NFC', turn.get('text', '')).casefold()
            text = re.sub('<\\s*(?:noise|unintelligible)\\s*>', ' ', text, flags=re.I)
            if remove:
                text = re.sub('\\([^()]*\\)', ' ', text)
            text = ''.join((' ' if unicodedata.category(c).startswith('P') else c for c in text))
            tokens = text.split()
            speaker = str(turn['speaker'])
            grouped[speaker].extend(tokens)
            words.extend(tokens)
            speakers.extend([speaker] * len(tokens))
        return ({s: ' '.join(w) for s, w in grouped.items() if w}, words, speakers)

    def attribution(rw, rs, hw, hs):
        if not hw:
            return (0, 0)
        alignment = process_words(' '.join(rw), ' '.join(hw))
        pairs = []
        for block in alignment.alignments[0]:
            if block.type == 'equal':
                pairs.extend(((rs[r], hs[h]) for r, h in zip(range(block.ref_start_idx, block.ref_end_idx), range(block.hyp_start_idx, block.hyp_end_idx))))
        if not pairs:
            return (0, 0)
        rl = sorted({r for r, _ in pairs})
        hl = sorted({h for _, h in pairs})
        counts = np.zeros((len(rl), len(hl)), dtype=int)
        for r, h in pairs:
            counts[rl.index(r), hl.index(h)] += 1
        ri, hi = linear_sum_assignment(-counts)
        return (len(pairs), len(pairs) - int(counts[ri, hi].sum()))
    rows = []
    for plan in plans:
        improved = []
        for entry in plan['chunks']:
            chunk = dict(entry['baseline'])
            if entry['changed']:
                chunk['text'] = plan['payload']['responses'][entry['digest']]['transcript']
            chunk['audio_strategy'] = 'sepformer_overlap_splice' if entry['changed'] else 'original'
            improved.append(chunk)
        plan['payload']['chunks'] = improved
        plan['payload']['complete'] = True
        save(plan['payload'], plan['path'], plan['destination'])
        for policy, remove in (('literal', False), ('without_parenthesized_text', True)):
            ref, rw, rs = normalize(gt[plan['cid']]['turns'], remove)
            for model, turns in (('Community1 + Saaras', plan['baseline']['chunks']), ('Selective SepFormer + Saaras', improved)):
                hyp, hw, hs = normalize(turns, remove)
                score = cp_word_error_rate(ref, hyp, reference_sort=False, hypothesis_sort=False)
                aligned, wrong = attribution(rw, rs, hw, hs)
                rows.append({'clip_id': plan['cid'], 'model': model, 'normalization': policy, 'reference_words': score.length, 'errors': score.errors, 'cpWER_pct': 100 * score.errors / score.length, 'aligned_correct_words': aligned, 'wrong_speaker_words': wrong, 'WDER_pct': 100 * wrong / aligned if aligned else None})
    table = pd.DataFrame(rows)
    summaries = []
    for (model, policy), group in table.groupby(['model', 'normalization']):
        aligned = int(group.aligned_correct_words.sum())
        summaries.append({'model': model, 'normalization': policy, 'clips': len(group), 'pooled_cpWER_pct': 100 * group.errors.sum() / group.reference_words.sum(), 'pooled_WDER_pct': 100 * group.wrong_speaker_words.sum() / aligned if aligned else None, 'alignment_coverage_pct': 100 * aligned / group.reference_words.sum()})
    summary = pd.DataFrame(summaries)
    for name, frame in (('per_clip.csv', table), ('summary.csv', summary)):
        path = folder / name
        frame.to_csv(path, index=False)
        fs.put(str(path), f'{remote}/{name}')
    print('\nSUMMARY:')
    print(summary.round(2).to_string(index=False))
    print('\nPER CLIP — without parenthesized text:')
    comparison = table[table.normalization.eq('without_parenthesized_text')].pivot(index='clip_id', columns='model', values='cpWER_pct')
    print(comparison.round(2).to_string())
    delta = comparison['Selective SepFormer + Saaras'] - comparison['Community1 + Saaras']
    print('\nImproved / worsened / unchanged:', int((delta < -1e-08).sum()), int((delta > 1e-08).sum()), int((delta.abs() <= 1e-08).sum()))
    print('DER/JER unchanged. Development results; all 12 retained.')
    print('Predictions and scores saved to Drive.')