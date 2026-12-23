"""PRED+CT step 2: EEGLAB .mat -> filtered 256 Hz CSV (same CSV format as Mumtaz).

Per participant (participants_predct.csv, status HC or DEP):
  1. select the 19 10-20 electrodes (10-10 T7/T8/P7/P8 -> T3/T4/T5/T6); the online reference (between Cz and CPz)
     is not a recorded channel.
  2. split the recording at EEGLAB 'boundary' events and process each continuous piece separately
     (no filtering or resampling across discontinuities).
  3. 60 Hz notch (MNE default FIR) -> 0.5-70 Hz band-pass (firwin, Hamming, zero-phase) -> FFT resampling 500 -> 256 Hz
     -> 19-channel common average reference.
  4. eyes-closed blocks (event codes 1, 3, 5; per code the longest run of ticks, first to last tick) intersected with
     each piece, each trimmed to a multiple of 1280 samples (5 s) and concatenated, so the fixed 5 s segmentation of
     the scalogram step never crosses a block or piece boundary.
  5. channels with std < 1 uV in the eyes-closed data before re-referencing are only recorded ('flat' column).
     A flat Cz is expected: with the online reference near Cz, average re-referencing restores Cz as Cz - mean(19).
Output: data/predct/csv/PREDCT_{H|D}_S{id}_EC.csv (index, time, 19 channels in uV, 256 Hz),
        PREDCT_..._pieces.json (segment bookkeeping), data/predct/preproc_summary.csv
Usage : python preprocess/predct_mat_to_csv.py [n_proc]
"""
import json, os, sys, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, scipy.io as sio, mne

warnings.filterwarnings('ignore')
mne.set_log_level('WARNING')
ROOT = Path(os.environ.get('DATA_DIR', Path(__file__).resolve().parents[1] / 'data')) / 'predct'
MAT = ROOT / 'raw/Depression Rest/Matlab Files'
OUT = ROOT / 'csv'
MUMTAZ_ORDER = ['Fp1', 'F3', 'C3', 'P3', 'O1', 'F7', 'T3', 'T5', 'Fz', 'Fp2', 'F4', 'C4', 'P4', 'O2', 'F8', 'T4', 'T6', 'Cz', 'Pz']
SRC = dict(Fp1='FP1', Fp2='FP2', F7='F7', F3='F3', Fz='FZ', F4='F4', F8='F8', T3='T7', C3='C3', Cz='CZ',
           C4='C4', T4='T8', T5='P7', P3='P3', Pz='PZ', P4='P4', T6='P8', O1='O1', O2='O2')
FS0, FS, SEG = 500, 256, 1280
FLAT_UV = 1.0


def ec_blocks(ev):
    """For event codes 1, 3, 5: [first tick, last tick] of the longest run of ticks (gaps <= 2 s), 0-based 500 Hz samples."""
    out = []
    for c in ('1', '3', '5'):
        lat = np.sort([l - 1 for t, l in ev if t == c])     # EEGLAB latencies are 1-based
        if len(lat) == 0:
            continue
        runs = np.split(lat, np.flatnonzero(np.diff(lat) > 2 * FS0) + 1)
        r = max(runs, key=len)
        out.append(dict(code=int(c), start=float(r[0]), end=float(r[-1]), ticks=len(r), dropped_ticks=len(lat) - len(r)))
    return out


def process(r):
    sid, tag = int(r['id']), r['tag']
    m = sio.loadmat(MAT / f'{sid}_Depression_REST.mat', squeeze_me=True, struct_as_record=False)['EEG']
    assert float(m.srate) == FS0
    labs = [c.labels for c in m.chanlocs]
    ev = [(str(e.type), float(e.latency)) for e in np.atleast_1d(m.event)]
    x = m.data[[labs.index(SRC[c]) for c in MUMTAZ_ORDER]].astype(np.float64)    # µV (EEGLAB cnt)
    n = x.shape[1]
    cuts = sorted({int(np.floor(l - 1)) + 1 for t, l in ev if t == 'boundary' and 0 < l - 1 < n - 1})
    edges = [0] + cuts + [n]
    blocks = ec_blocks(ev)
    chunks, pieces, ec_raw = [], [], []
    info = mne.create_info(MUMTAZ_ORDER, FS0, 'eeg')
    for p0, p1 in zip(edges[:-1], edges[1:]):
        inter = [(b, max(b['start'], p0), min(b['end'], p1 - 1)) for b in blocks]
        inter = [(b, a, e) for b, a, e in inter if e - a >= SEG * FS0 / FS]
        if not inter:
            continue
        raw = mne.io.RawArray(x[:, p0:p1] * 1e-6, info, verbose=False)
        raw.notch_filter(60.0, verbose=False)
        raw.filter(0.5, 70.0, fir_design='firwin', verbose=False)
        raw.resample(FS, verbose=False)
        pre = raw.get_data() * 1e6                      # before re-referencing (for the flat-channel check)
        raw.set_eeg_reference('average', projection=False, verbose=False)
        y = raw.get_data() * 1e6
        for b, a, e in inter:
            s = int(np.ceil((a - p0) * FS / FS0)); t = int(np.floor((e - p0) * FS / FS0))
            k = (t - s) // SEG
            if k == 0:
                continue
            chunks.append(y[:, s:s + k * SEG]); ec_raw.append(pre[:, s:s + k * SEG])
            pieces.append(dict(code=b['code'], ticks=b['ticks'], dropped_ticks=b['dropped_ticks'],
                               block_start_s=b['start'] / FS0, block_end_s=b['end'] / FS0,
                               piece_start_s=p0 / FS0, piece_end_s=p1 / FS0,
                               used_start_s=(p0 + s * FS0 / FS) / FS0, n_seg=k))
    res = dict(id=sid, tag=tag, label=r['label'], n_boundary=len(cuts), n_ec_blocks=len(blocks),
               n_pieces=len(pieces), n_seg=sum(p['n_seg'] for p in pieces))
    if not chunks:
        return {**res, 'status': 'excl_no_ec_segment'}
    y = np.concatenate(chunks, 1); pre = np.concatenate(ec_raw, 1)
    sd = pre.std(1)
    flat = [c for c, v in zip(MUMTAZ_ORDER, sd) if v < FLAT_UV]
    a = np.abs(y)
    res.update(min_ch_std_uv=float(sd.min()), min_ch=MUMTAZ_ORDER[int(sd.argmin())], flat=';'.join(flat),
               absq50=float(np.percentile(a, 50)), absq95=float(np.percentile(a, 95)),
               absq99=float(np.percentile(a, 99)), absmax=float(a.max()),
               seg_art_frac=float(np.mean([(a[:, i * SEG:(i + 1) * SEG] > 100).any() for i in range(y.shape[1] // SEG)])))
    csv = OUT / f'{tag}.csv'
    assert not csv.exists(), f'refuse to overwrite {csv}'
    df = pd.DataFrame(y.T, columns=MUMTAZ_ORDER)
    df.insert(0, 'time', np.arange(y.shape[1]) / FS)
    df.to_csv(csv)
    (OUT / f'{tag}_pieces.json').write_text(json.dumps(dict(id=sid, tag=tag, pieces=pieces, boundaries=cuts), indent=1))
    return {**res, 'status': 'ok'}


def filter_lengths():
    """Actual filter lengths at 500 Hz (automatic, independent of piece length), read from the MNE log."""
    import io, logging
    buf = io.StringIO(); h = logging.StreamHandler(buf); mne.utils.logger.addHandler(h)
    raw = mne.io.RawArray(np.random.default_rng(0).standard_normal((19, 60 * FS0)) * 1e-6,
                          mne.create_info(MUMTAZ_ORDER, FS0, 'eeg'), verbose=False)
    raw.notch_filter(60.0, verbose='INFO'); raw.filter(0.5, 70.0, fir_design='firwin', verbose='INFO')
    raw.resample(FS, verbose='INFO')
    mne.utils.logger.removeHandler(h)
    return buf.getvalue()


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=False)
    print(f'MNE {mne.__version__}\n--- filter settings (MNE INFO log) ---\n{filter_lengths()}')
    P = pd.read_csv(ROOT / 'participants_predct.csv')
    rows = P[P.status.isin(['HC', 'DEP'])].to_dict('records')
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        out = pool.map(process, rows)
    S = pd.DataFrame(out)
    S.to_csv(ROOT / 'preproc_summary.csv', index=False)
    print(S.status.value_counts().to_string())
    print(S[S.status != 'ok'].to_string())
