import pandas as pd
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib.pyplot as plt

# 1. Archivos CSV del Experimento 4
files = [
    ("Abierta", "20261127-0001 motor masa abierto 1 (2,13).csv"),
    ("Abierta", "20261127-0001 motor masa abierto 2 (2,51).csv"),
    ("Abierta", "20261127-0001 motor masa abierto 3 (2,88).csv"),
    ("Cerrada", "20261127-0001 motor masa cerrada 1 (2,13).csv"),
    ("Cerrada", "20261127-0001 motor masa cerrada 2 (2,5).csv"),
    ("Cerrada", "20261127-0001 motor masa cerrada 3 (2,88).csv"),
]

# 2. Constantes del equipo (Guía V2 + Tablero del laboratorio)
sens_V_per_mm = 0.350  # V/mm
d_mm = 126.0           # mm
fs = 20000.0           # Hz
m_b = 2.099            # kg (viga)
L = 0.840              # m  (longitud viga / posición amortiguador)
m_e = 5.105            # kg (motor exciter)
l_1 = 0.51             # m  (posición motor)
l_2 = 0.66             # m  (posición resorte)
k = 1500.0             # N/m
m_w = 0.275            # kg (conjunto amortiguamiento base: 275 g)
m_pesas = 1.082        # kg (3 pesas adicionales anotadas en tablero: 1082 g)
m_w_tot = m_w + m_pesas  # 1.357 kg
M_h = 0.05616          # kg (56.16 g, Ec. 16)
r_h = 0.045            # m  (45 mm, Ec. 16)

k_eq = k * (l_2**2)    # 653.40 N*m/rad

# Coeficientes C del Experimento 3 (sin pesas adicionales, I_exp3 = 2.0155 kg*m^2)
I_exp3 = (1/3)*m_b*(L**2) + m_e*(l_1**2) + m_w*(L**2)
C_ab = (2 * I_exp3 * 19.39 * 0.0335) / (L**2)  # 3.71 N*s/m
C_ce = (2 * I_exp3 * 18.69 * 0.0577) / (L**2)  # 6.16 N*s/m

# Parámetros teóricos del Experimento 4 (con 3 pesas de 1082 g)
I_tot = (1/3)*m_b*(L**2) + m_e*(l_1**2) + m_w_tot*(L**2)  # 2.7790 kg*m^2
wn_teo = np.sqrt(k_eq / I_tot)                            # 15.33 rad/s (2.44 Hz)
Cc_4 = (2 * I_tot * wn_teo) / (L**2)                      # 120.78 N*s/m
zeta_ab = C_ab / Cc_4                                     # 0.0307
zeta_ce = C_ce / Cc_4                                     # 0.0510

b, a = butter(4, 20.0 / (fs / 2.0), btype='low')
rows = []

for cfg, fname in files:
    df = pd.read_csv(fname, sep=';', decimal=',', skiprows=[1, 2], low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        if df[col].dtype == 'O':
            df[col] = df[col].astype(str).str.replace(',', '.', regex=False)
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna()

    t = df['Tiempo'].values
    ca = df['Canal A'].values
    cb = df['Canal B'].values
    mask = t >= -2.0
    t, ca, cb = t[mask], ca[mask], cb[mask]

    cb_filt = filtfilt(b, a, cb)
    cb_ac = cb_filt - np.mean(cb_filt)
    theta_deg = np.degrees((cb_ac / sens_V_per_mm) / d_mm)

    # Frecuencia de excitación desde sensor de proximidad (Canal A)
    rising_ca = np.where((ca[:-1] < 5.0) & (ca[1:] >= 5.0))[0]
    t_rising = t[rising_ca]
    T_vals = np.diff(t_rising)
    T_mean = np.mean(T_vals[T_vals > 0.1])
    f_exp = 1.0 / T_mean
    wf = 2 * np.pi * f_exp

    # Amplitud angular experimental máxima
    pks_p, _ = find_peaks(theta_deg, distance=int(0.25 * fs))
    pks_n, _ = find_peaks(-theta_deg, distance=int(0.25 * fs))
    th_exp = (np.mean(theta_deg[pks_p]) - np.mean(theta_deg[pks_n])) / 2.0

    # Fuerza Pm (Ec. 16), deflexión estática y predicción teórica pura
    Pm = M_h * r_h * (wf**2)
    th_est = np.degrees((Pm * l_1) / k_eq)
    FA_exp = th_exp / th_est

    r = wf / wn_teo
    z = zeta_ab if cfg == "Abierta" else zeta_ce
    FA_teo = 1.0 / np.sqrt((1 - r**2)**2 + (2 * z * r)**2)
    th_teo = th_est * FA_teo
    phi_teo = -np.degrees(np.arctan2(2 * z * r, 1 - r**2))

    # Desfase experimental phi_exp (Ec. 19)
    zero_up = np.where((theta_deg[:-1] < 0) & (theta_deg[1:] >= 0))[0]
    t_zero = t[zero_up]
    dts = []
    for tr in t_rising[1:-1]:
        idx_c = np.argmin(np.abs(t_zero - tr))
        dt_val = t_zero[idx_c] - tr
        if abs(dt_val) <= T_mean / 2.0:
            dts.append(dt_val)
    dt_mean = np.mean(dts)
    phi_exp = np.degrees(-(dt_mean / T_mean) * 2 * np.pi - np.pi / 2.0)
    phi_exp = ((phi_exp + 180.0) % 360.0) - 180.0

    rows.append({
        "Caso": cfg, "f [Hz]": round(f_exp, 4), "Pm [N]": round(Pm, 4),
        "th_exp [deg]": round(th_exp, 4), "th_teo [deg]": round(th_teo, 4),
        "FA_exp": round(FA_exp, 2), "FA_teo": round(FA_teo, 2),
        "r": round(r, 4), "phi_teo [deg]": round(phi_teo, 2), "phi_exp [deg]": round(phi_exp, 2)
    })

res_df = pd.DataFrame(rows)
print(res_df.to_string(index=False))

# 3. Gráfica Figura 21: FA vs wf/wn
r_grid = np.linspace(0.65, 1.30, 600)
FA_curve_ab = 1.0 / np.sqrt((1 - r_grid**2)**2 + (2 * zeta_ab * r_grid)**2)
FA_curve_ce = 1.0 / np.sqrt((1 - r_grid**2)**2 + (2 * zeta_ce * r_grid)**2)

plt.figure(figsize=(8.5, 5.2))
plt.plot(r_grid, FA_curve_ab, color='#1f77b4', linewidth=2.0,
         label=rf'Curva teórica Abierta ($C = {C_ab:.2f}\ \mathrm{{N\cdot s/m}}$, $\zeta = {zeta_ab:.4f}$)')
plt.plot(r_grid, FA_curve_ce, color='#ff7f0e', linewidth=2.0,
         label=rf'Curva teórica Cerrada ($C = {C_ce:.2f}\ \mathrm{{N\cdot s/m}}$, $\zeta = {zeta_ce:.4f}$)')

sub_ab = res_df[res_df["Caso"] == "Abierta"]
sub_ce = res_df[res_df["Caso"] == "Cerrada"]
plt.scatter(sub_ab["r"], sub_ab["FA_exp"], color='#d62728', marker='o', s=55, zorder=5,
            label='Datos experimentales (Abierta)')
plt.scatter(sub_ce["r"], sub_ce["FA_exp"], color='#8c1515', marker='s', s=55, zorder=5,
            label='Datos experimentales (Cerrada)')
plt.axvline(1.0, color='#555555', linestyle='--', linewidth=1.3, label=r'Resonancia teórica ($\omega_f / \omega_n = 1$)')

plt.title(r'Factor de amplificación ($FA$) vs. relación de frecuencias ($\omega_f/\omega_n$) — Amortiguador abierto vs. cerrado',
          fontsize=11, fontweight='bold')
plt.xlabel(r'Relación de frecuencias $r = \omega_f / \omega_n$ [-]', fontsize=10.5)
plt.ylabel(r'Factor de amplificación $FA$ [-]', fontsize=10.5)
plt.xlim(0.65, 1.30)
plt.ylim(0, 18.0)
plt.grid(True, linestyle='--', alpha=0.45)
plt.legend(loc='upper left', fontsize=8.8)
plt.tight_layout()
plt.savefig('grafica_forzada_amortiguada_FA.png', dpi=300)
plt.show()