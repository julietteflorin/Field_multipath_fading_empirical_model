import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as sst

data_file = 'fidthmeasurmenttotheveryend.csv'
d_start   = 1      # measurement begins at 1 m
d_end     = 173.5   # measurement ends 
Fkonst    = 58.0     # normalization constant (dB)

d_thresh_max  = 40     # ignore all readings for d < d_thresh m
d_thresh_min = 5      # ignore all readings for d < d_thresh m
# ------------------------READ CSV & EXTRACT Rx------------------------
times = []
Rx    = []
with open(data_file) as f:
    next(f) 
    for line in f:
        parts = line.strip().split(',')
        if len(parts) != 2:
            continue
        t_str, p_str = parts
        try:
            times.append(float(t_str))
            Rx.append(float(p_str))
        except ValueError:
            continue

Rx = np.array(Rx)
# compute instantaneous power (W) and convert to dBm
P = Rx**2 / (2 * 50.0)           # V^2/(2R)
Rx_dBm = 10 * np.log10(P / 1e-3) # → dBm

plt.figure(figsize=(6,4))
plt.plot(times, Rx_dBm, lw=0.5)
plt.xlabel('Time [s]')
plt.ylabel('Power (dBm)')
plt.title('Measured Power (dBm)')
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------DISTANCE VECTOR & PATH LOSS---------------------
d = np.array(range(len(Rx_dBm)))
d = d_start + d * (d_end-d_start)/len(d)
L = Rx_dBm[0] - np.array(Rx_dBm) + Fkonst

mask   = d >= d_thresh_min
mask   = mask & (d <= d_thresh_max) # ignore all readings for d < d_thresh m
d      = d[mask]    
L      = L[mask]    

plt.figure()
plt.plot(d, L, 'o')
plt.title('Measurement (5 m > d < 40 m)')
plt.xlabel('distance (m)')
plt.grid()
plt.ylabel('path loss (dB)')
plt.show()


logd = np.log10(d)               
n, L1, rv, pv, stderr = sst.linregress(logd, L)
Lp = L1 + n * logd

plt.figure(figsize=(9, 5))
plt.semilogx(d, L, '+', lw=0.1, label='measurement')
plt.semilogx(d, Lp, lw=3, label=f'1SM: L1 = {L1:.1f} dB, n = {0.1*n:.1f}')
plt.xlabel('distance')
plt.ylabel('path loss (dB)')
plt.title('Path loss prediction vs. measurement')
plt.legend()
plt.grid()
plt.show()
# calculate prediction error and print results
err = Lp-L
stdev = np.std(err)
print('Empirical One Slope Model parameters:')
print('L1 =', L1.round(1), 'dB')
print('n =', (0.1*n).round(1))
print('standard deviation =', stdev.round(1), 'dB')
print('mean error =', np.mean(np.abs(err)).round(1), 'dB')



# ----------------------------PDF------------------------
plt.figure()
plt.hist(err, bins=40, density=True, label='Empirical PDF')
# comparison with Log-Normal distribution
pdfx = np.linspace(-25,25)
ppdf = sst.norm.pdf(pdfx, scale=stdev)
plt.plot(pdfx, ppdf, label='Normal distribution fit')
plt.legend()
plt.grid()
plt.show()

# -----------------------CDF---------------------------------


def ecdf(data, normalize=-999.0):
    '''
    generates CDF from empirical data 
    data - empirical data as a numpy vector
    normalize - percentil (%) to set zero (no normalization if outside <0,100>)
    returns - (x, y) vectors in tuple    
    '''
    x = np.sort(data)
    if 0 <= normalize <= 100.0: 
        x -= np.percentile(data, normalize)
    y = np.arange(1, len(x)+1)/float(len(x))
    return (x, y)




plt.figure(figsize=(9, 7))
xcdf, ycdf = ecdf(err, 50)
plt.semilogy(xcdf, 100*ycdf, label='Empirical CDF')
plt.semilogy(xcdf,100*sst.norm.cdf(xcdf,scale=stdev), label='Normal CDF fit')
plt.ylim(0.1,100)
plt.xlabel('Normalized predicted RSS (dB)')
plt.ylabel('Percentage of locations RSS < predicted RSS (%)')
plt.legend()
plt.grid()
plt.show()

# ----------------------------------------
# REQUIRED PREDICTIONS
# ----------------------------------------

slope, intercept = n, L1     # n is actually the slope from linregress

# a) predicted path loss at d = 100 m
d0 = 100.0
L100 = intercept + slope * np.log10(d0)
print(f"Predicted path loss at {d0:.0f} m: {L100:.2f} dB")