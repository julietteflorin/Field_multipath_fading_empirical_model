import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as sst

# === INPUT FILES & TIME WINDOWS ===
files = [
    'thirdwithpeople.csv',
    'bus.csv',
    'firstoutsidewithoutcqr.csv',
    'secondnopeople.csv'
]
names = ['A lot of people', 'Three buses', 'A few people, no car', 'No obstacles']

keep_windows = {
    'thirdwithpeople.csv':         [(0, 60)],        
    'bus.csv':                      [(14, 20), (55, 68)],
    'firstoutsidewithoutcqr.csv':  [(40, 70)],       
    'secondnopeople.csv':          [(0, 35)]       
}

def ecdf(data):
    x = np.sort(data)
    y = np.arange(1, len(x)+1)/len(x)
    return x, y

# storage
Rx_list = []
times_list = []

fig, axes = plt.subplots(len(files), 1, figsize=(10, 3*len(files)))
if len(files)==1:
    axes = [axes]

for ax, fname, name in zip(axes, files, names):
    # === Read CSV & extract Rx ===
    times = []
    vals  = []
    with open(fname) as f:
        next(f, None) 
        for line in f:
            t_str, v_str = line.strip().split(',')
            times.append(float(t_str))
            vals .append(float(v_str))
    times = np.array(times)
    vals  = np.array(vals)
   
    windows   = keep_windows[fname]
    new_times = []; new_vals = []; offset = 0.0
    for (t0, t1) in windows:
        m     = (times >= t0) & (times <= t1)
        seg_t = times[m] - t0      
        seg_v = vals [m]
        new_times.append(seg_t + offset)
        new_vals .append(seg_v)
        offset += (t1 - t0)

    times = np.concatenate(new_times)
    vals  = np.concatenate(new_vals)

    # compute instantaneous power (W) and convert to dBm
    P     = vals**2 / (2*50.0)
    RxdBm = 10*np.log10(P/1e-3)

    Rx_list.append(RxdBm)
    times_list.append(times)

    # Plot measured levels
    ax.plot(times, RxdBm, lw=0.7)
    ax.set(
        title=f'Measured Level — {name}',
        xlabel='Time (s)',
        ylabel='Power (dBm)'
    )
    ax.grid(True)
plt.tight_layout()
plt.show()

# === Print min, max, median for each file ===
for fname, RxdBm in zip(files, Rx_list):
    print(f"{fname}: "
          f"min={RxdBm.min():.2f} dBm, "
          f"max={RxdBm.max():.2f} dBm, "
          f"median={np.median(RxdBm):.2f} dBm")


plt.figure(figsize=(9, 7))

# First plot each empirical CDF (normalized to median)
for RxdBm, fname, name in zip(Rx_list, files, names):
    # normalize so median → 0 dB
    rel = RxdBm - np.median(RxdBm)
    x_emp, y_emp = ecdf(rel)
    plt.semilogy(x_emp, 100*y_emp, lw=2, label=f'Empirical ({name})')

sigma_th = 1/np.sqrt(2*np.log(2))
r_lin    = np.linspace(1e-3, 10, 2000)              
cdf_th   = sst.rayleigh.cdf(r_lin, scale=sigma_th)   # Rayleigh CDF
x_th_dB  = 20*np.log10(r_lin)                        

plt.semilogy(x_th_dB, 100*cdf_th, 'r--', lw=2, label='Rayleigh (theoretical)')


plt.axvline(0,      color='k', linestyle=':', label='Median (0 dB)')
plt.axhline(50,     color='gray', linestyle=':', label='50% chance')

plt.xlim(-30, 10)
plt.ylim(0.1, 100)
plt.xlabel('Relative Level (dB), 0 dB at median')
plt.ylabel('Cumulative Probability (%)')
plt.title('Empirical CDF vs. Theoretical Rayleigh')
plt.grid(True, which='both')
plt.legend()
plt.tight_layout()
plt.show()
