"""Provide ECG filtering and baseline-removal utilities, including cascaded median filters.
Inputs: Signal arrays, sampling frequency and filter parameters.
Outputs: Filtered signals and baseline estimates where applicable.
"""

import numpy as np
from scipy.signal import butter, filtfilt, medfilt, firwin, lfilter
from scipy.ndimage import grey_opening, grey_closing
from scipy.ndimage import median_filter


def bandpass_filter(signal, lowcut, highcut, fs, order=4):

    signal = np.array([signal])

    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    filtered = np.array([filtfilt(b, a, s) for s in signal])

    return filtered[0]


def median_filters(signal, fs, kernel_size_ms1, kernel_size_ms2, mode='reflect'):


    kernel1 = int(round((kernel_size_ms1/1000.0) * fs))
    if kernel1 % 2 == 0:
        kernel1 += 1
    kernel2 = int(round((kernel_size_ms2/1000.0) * fs))
    if kernel2 % 2 == 0:
        kernel2 += 1


    med_filtered = median_filter(signal, size=kernel1, mode=mode)

    baseline_estimated = median_filter(med_filtered, size=kernel2, mode=mode)
    corrected = signal - baseline_estimated

    return corrected, baseline_estimated


def _odd(n):

    n = int(round(n))

    return max(1, n if (n % 2) else n + 1)

def morph_open_close(x, k, mode='reflect'):

    k = _odd(int(round(k)))
    filt1_open  = grey_opening(x, size=k, mode=mode)
    filt2_close = grey_closing(filt1_open, size=k, mode=mode)

    return filt2_close

def morph_close_open(x, k, mode='reflect'):

    k = _odd(int(round(k)))
    filt1_close = grey_closing(x, size=k, mode=mode)
    filt2_open  = grey_opening(filt1_close, size=k, mode=mode)

    return filt2_open

def oc_co(x, k, mode='reflect'):

    averag = 0.5 * (morph_open_close(x, k, mode) + morph_close_open(x, k, mode))

    return averag


def morph_filter_baseline(signal, fs, k1_ratio, k2_ratio, k3_ratio, mode='reflect'):


    k1 = _odd(int(round(k1_ratio * fs)))
    k2 = _odd(int(round(k2_ratio * fs)))
    k3 = _odd(int(round(k3_ratio * fs)))

    x = np.asarray(signal)

    fb = oc_co(x,  k1, mode= mode)
    fc = oc_co(fb, k2, mode= mode)
    fbc = x - fc

    f = oc_co(fbc,  k3, mode= mode)

    return f, fbc, fc, fb


def morph_filter(signal, size, Type_m):

    if Type_m == 'opening':


        baseline = grey_opening(signal, size=size)

    elif Type_m == 'closing' :


        baseline = grey_closing(signal, size=size)

    elif Type_m == 'opening->closing' :

        baseline_opening = grey_opening(signal, size=size)
        baseline = grey_closing(baseline_opening, size=size)

    elif Type_m == 'closing->opening' :

        baseline_closing = grey_closing(signal, size=size)
        baseline = grey_opening(baseline_closing, size=size)


    elif Type_m == 'opening+closing' :

        baseline_opening = grey_opening(signal, size=size)
        baseline_closing = grey_closing(signal, size=size)
        baseline   = (baseline_opening + baseline_closing) / 2

    else:
        raise ValueError("Type_m must be 'opening', 'closing', 'opening->closing', 'closing->opening' or 'opening+closing'")


    corrected_signal = signal - baseline


    return corrected_signal, baseline


def lowpass_fir_filter(signal, fs, cutoff=35, order=12):

    nyquist = 0.5 * fs
    normalized_cutoff = cutoff / nyquist
    taps = firwin(numtaps=order+1, cutoff=normalized_cutoff, window='hamming')
    filtered_signal = lfilter(taps, 1.0, signal)

    return filtered_signal


def first_deriv(heartbeat):


    deriv = np.diff(heartbeat)
    return deriv


def global_norm_patient(signal):
    mu    = signal.mean()
    sigma = signal.std() + 1e-6
    p_signal_norm = (signal - mu) / sigma

    p_signal_norm = np.clip(p_signal_norm, -4.0, 7.0)

    return p_signal_norm
