import numpy as np
import copy
from scipy import signal
from dataclasses import dataclass

def randRange(x1, x2, integer):
    y = np.random.uniform(low=x1, high=x2)  # scalar (size=None) to avoid NumPy>=1.25 array->scalar errors
    if integer:
        y = int(y)
    return y

def normWav(x,always):
    if always:
        x = x/np.amax(abs(x))
    elif np.amax(abs(x)) > 1:
            x = x/np.amax(abs(x))
    return x

def genNotchCoeffs(nBands,minF,maxF,minBW,maxBW,minCoeff,maxCoeff,minG,maxG,fs):
    b = 1
    for i in range(0, nBands):
        fc = randRange(minF,maxF,0);
        bw = randRange(minBW,maxBW,0);
        c = randRange(minCoeff,maxCoeff,1);
          
        if c/2 == int(c/2):
            c = c + 1
        f1 = fc - bw/2
        f2 = fc + bw/2
        if f1 <= 0:
            f1 = 1/1000
        if f2 >= fs/2:
            f2 =  fs/2-1/1000
        b = np.convolve(signal.firwin(c, [float(f1), float(f2)], window='hamming', fs=fs),b)

    G = randRange(minG,maxG,0); 
    _, h = signal.freqz(b, 1, fs=fs)    
    b = pow(10, G/20)*b/np.amax(abs(h))   
    return b

def filterFIR(x,b):
    N = b.shape[0] + 1
    xpad = np.pad(x, (0, N), 'constant')
    y = signal.lfilter(b, 1, xpad)
    y = y[int(N/2):int(y.shape[0]-N/2)]
    return y

# Linear and non-linear convolutive noise
def LnL_convolutive_noise(x,N_f,nBands,minF,maxF,minBW,maxBW,minCoeff,maxCoeff,minG,maxG,minBiasLinNonLin,maxBiasLinNonLin,fs):
    y = [0] * x.shape[0]
    for i in range(0, N_f):
        if i == 1:
            minG = minG-minBiasLinNonLin;
            maxG = maxG-maxBiasLinNonLin;
        b = genNotchCoeffs(nBands,minF,maxF,minBW,maxBW,minCoeff,maxCoeff,minG,maxG,fs)
        y = y + filterFIR(np.power(x, (i+1)),  b)     
    y = y - np.mean(y)
    y = normWav(y,0)
    return y

# Impulsive signal dependent noise
def ISD_additive_noise(x, P, g_sd):
    beta = randRange(0, P, 0)
    
    y = copy.deepcopy(x)
    x_len = x.shape[0]
    n = int(x_len*(beta/100))
    p = np.random.permutation(x_len)[:n]
    f_r= np.multiply(((2*np.random.rand(p.shape[0]))-1),((2*np.random.rand(p.shape[0]))-1))
    r = g_sd * x[p] * f_r
    y[p] = x[p] + r
    y = normWav(y,0)
    return y

# Stationary signal independent noise
def SSI_additive_noise(x,SNRmin,SNRmax,nBands,minF,maxF,minBW,maxBW,minCoeff,maxCoeff,minG,maxG,fs):
    noise = np.random.normal(0, 1, x.shape[0])
    b = genNotchCoeffs(nBands,minF,maxF,minBW,maxBW,minCoeff,maxCoeff,minG,maxG,fs)
    noise = filterFIR(noise, b)
    noise = normWav(noise,1)
    SNR = randRange(SNRmin, SNRmax, 0)
    noise = noise / np.linalg.norm(noise,2) * np.linalg.norm(x,2) / 10.0**(0.05 * SNR)
    x = x + noise
    return x

@dataclass
class RawBoostConfig:
    nBands: int = 5
    minF: int = 20
    maxF: int = 8000
    minBW: int = 100
    maxBW: int = 1000
    minCoeff: int = 10
    maxCoeff: int = 100
    minG: int = 0
    maxG: int = 0
    minBiasLinNonLin: int = 5
    maxBiasLinNonLin: int = 20
    N_f: int = 5
    P: int = 10
    g_sd: int = 2
    SNRmin: int = 20 # 15, 20
    SNRmax: int = 40

def _lnl(x, sr, c):
    return LnL_convolutive_noise(x, c.N_f, c.nBands, c.minF, c.maxF, c.minBW, c.maxBW,
                                 c.minCoeff, c.maxCoeff, c.minG, c.maxG,
                                 c.minBiasLinNonLin, c.maxBiasLinNonLin, sr)

def _isd(x, sr, c):
    return ISD_additive_noise(x, c.P, c.g_sd)

def _ssi(x, sr, c):
    return SSI_additive_noise(x, c.SNRmin, c.SNRmax, c.nBands, c.minF, c.maxF, c.minBW,
                              c.maxBW, c.minCoeff, c.maxCoeff, c.minG, c.maxG, sr)

_SERIES = {1: (_lnl,), 2: (_isd,), 3: (_ssi,), 4: (_lnl, _isd, _ssi),
           5: (_lnl, _isd), 6: (_lnl, _ssi), 7: (_isd, _ssi)}

def apply_rawboost(x, sr, cfg, algo):
    if algo == 0:
        return x
    if algo == 8:  # parallel 1 || 2
        y = normWav(_lnl(x, sr, cfg) + _isd(x, sr, cfg), 0)
    else:
        y = x
        for fn in _SERIES[algo]:
            y = fn(y, sr, cfg)
    y = np.asarray(y, dtype=np.float64)
    if y.shape != x.shape or not np.isfinite(y).all():
        return x
    return y
