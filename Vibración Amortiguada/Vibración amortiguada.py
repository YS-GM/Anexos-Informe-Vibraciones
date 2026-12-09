import pandas as pd
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib.pyplot as plt

# 1. Archivos CSV seleccionados (una toma limpia por configuración)
files = {
    "Abierta": "20261125-0001vigsamortiguadoabierto2.csv",
    "Cerrada": "20261125-0001vigsamortiguado cerrado2.csv",
}

# 2. Constantes del banco HVT12f
sens_V_per_mm = 0.350  # V/mm
d_mm = 126.0           # mm
fs = 20000.0           # Hz
m_b = 2.099            # kg
L = 0.840              # m
m_e = 5.105            # kg
l_1 = 0.51             # m
l_2 = 0.66             # m
k = 1500.0             # N/m

I_teo = (1/3) * m_b * (L**2) + m_e * (l_1**2)  # 1.8215 kg*m^2
b, a = butter(4, 20.0 / (fs / 2.0), btype='low')

def cargar_senal(fname):
    df = pd.read_csv(fname, sep=';', decimal=',', skiprows=[1, 2], low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        if df[col].dtype == 'O':
            df[col] = df[col].astype(str).str.replace(',', '.', regex=False)
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna()
    t = df['Tiempo'].values
    v = df['Canal B'].values
    v_filt = filtfilt(b, a, v)
    v_dc = np.median(v_filt[int(len(v_filt)*0.85):])
    v_ac = v_filt - v_dc
    theta_deg = np.degrees((v_ac / sens_V_per_mm) / d_mm)
    return t, theta_deg

# 3. Procesamiento y gráfica (n = 5 ciclos desde el pico máximo)
fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.2), sharex=True)
colors = {"Abierta": "#1f77b4", "Cerrada": "#d62728"}
results = []

for idx, (cfg, fname) in enumerate(files.items()):
    t, theta_deg = cargar_senal(fname)
    peaks, _ = find_peaks(theta_deg, distance=int(0.20 * fs), height=0.05)
    p_clean = peaks[np.argmax(theta_deg[peaks]):]
    n_cycles = 5
    p0, p5 = p_clean[0], p_clean[n_cycles]
    t0 = t[p0]

    d0_deg, d5_deg = theta_deg[p0], theta_deg[p5]
    Td = (t[p5] - t[p0]) / n_cycles
    wd = 2 * np.pi / Td
    delta = (1.0 / n_cycles) * np.log(d0_deg / d5_deg)
    zeta = delta / np.sqrt(4 * np.pi**2 + delta**2)
    wn = wd / np.sqrt(1 - zeta**2)
    C_eq = 2 * I_teo * wn * zeta

    results.append({
        "Configuración": cfg, "d0 [deg]": round(d0_deg, 4), "d5 [deg]": round(d5_deg, 4),
        "Td [s]": round(Td, 4), "wd [rad/s]": round(wd, 2),
        "delta": round(delta, 4), "zeta": round(zeta, 4),
        "wn [rad/s]": round(wn, 2), "C_eq [Nms/rad]": round(C_eq, 2)
    })

    # Gráfica con envolvente exponencial
    mask = (t >= t0 - 0.1) & (t <= t0 + 3.5)
    t_env = np.linspace(0, 3.5, 500)
    env = d0_deg * np.exp(-zeta * wn * t_env)

    axes[idx].plot(t[mask] - t0, theta_deg[mask], color=colors[cfg], linewidth=1.2,
                   label=f"Configuración {cfg}")
    axes[idx].plot(t_env, env, color='#333333', linestyle='--', linewidth=1.1,
                   label=rf'Envolvente ($e^{{-\zeta\omega_n t}}$, $\zeta={zeta:.4f}$)')
    axes[idx].scatter([0, t[p5] - t0], [d0_deg, d5_deg], color='black', zorder=5, s=40)
    axes[idx].annotate(rf'$d_0 = {d0_deg:.2f}^\circ$', (0, d0_deg),
                       textcoords="offset points", xytext=(8, -2), fontsize=8.5)
    axes[idx].annotate(rf'$d_5 = {d5_deg:.2f}^\circ$', (t[p5] - t0, d5_deg),
                       textcoords="offset points", xytext=(8, 4), fontsize=8.5)
    axes[idx].set_ylabel(r'$\theta(t)$ [$^\circ$]', fontsize=10)
    axes[idx].set_xlim(-0.1, 3.5)
    axes[idx].grid(True, linestyle='--', alpha=0.45)
    axes[idx].legend(loc='upper right', fontsize=9)

print(pd.DataFrame(results).to_string(index=False))

axes[-1].set_xlabel('Tiempo relativo desde el pico máximo $t$ [s]', fontsize=10)
fig.suptitle(r'Respuesta libre amortiguada $\theta(t)$: válvula abierta vs. cerrada',
             fontsize=11.5, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('grafica_amortiguada_senales.png', dpi=300)
plt.show()