import pandas as pd
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib.pyplot as plt

# 1. Archivos CSV en la misma carpeta donde ejecutes el script
files = {
    2.82: "20261127-0001 motor viga libre 1 (2,82).csv",
    3.18: "20261127-0001 motor viga libre 2 (3,18).csv",
    3.54: "20261127-0001 motor viga libre 3 (3,54).csv",
}

# 2. Constantes del banco HVT12f
M_h = 0.05616          # kg (56.16 g)
r = 0.045              # m (45 mm)
l_1 = 0.51             # m (distancia pivote - motor)
l_2 = 0.66             # m (distancia pivote - resorte)
k = 1500.0             # N/m
k_eq = k * (l_2**2)    # N*m/rad
d_mm = 126.0           # mm (distancia pivote - LVDT)
sens_V_per_mm = 0.350  # V/mm (350 mV/mm)

# Parámetros teóricos y experimentales de referencia del sistema
m_b = 2.099            # kg
L = 0.840              # m
m_e = 5.105            # kg
I_teo = (1/3) * m_b * (L**2) + m_e * (l_1**2)
w_n_teo = np.sqrt(k_eq / I_teo)  # 18.94 rad/s

f_n_exp = 3.69095                # Hz (obtenida en Vibración Libre)
w_n_exp = 2 * np.pi * f_n_exp    # 23.19 rad/s

# Filtro pasa-bajos Butterworth (corte 20 Hz, muestreo 20 kHz)
fs = 20000.0
b, a = butter(4, 20.0 / (fs / 2.0), btype='low')

# Listas para almacenar resultados
freqs_list = []
w_f_list = []
P_m_list = []
theta_est_list = []
teo_ratios = []
teo_FAs = []
teo_amps = []
exp_amps = []
exp_FAs = []

# 3. Gráfica 1: Respuesta angular en estado estacionario theta(t)
fig, axes = plt.subplots(3, 1, figsize=(8.5, 6.8), sharex=False)
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

for idx, (f_val, fname) in enumerate(files.items()):
    # Lectura del CSV (separador ';', decimal ',', saltando fila de unidades y vacía)
    df = pd.read_csv(fname, sep=';', decimal=',', skiprows=[1, 2])
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna()

    t = df['Tiempo'].values
    v = df['Canal B'].values

    # Filtrado, eliminación de nivel DC y conversión V -> mm -> grados
    v_filt = filtfilt(b, a, v)
    v_ac = v_filt - np.median(v_filt)
    theta_deg = np.degrees((v_ac / sens_V_per_mm) / d_mm)

    # Detección de picos positivos y negativos para hallar amplitud promedio
    min_dist = int(0.6 * (fs / f_val))
    peaks_pos, _ = find_peaks(theta_deg, distance=min_dist, prominence=0.01)
    peaks_neg, _ = find_peaks(-theta_deg, distance=min_dist, prominence=0.01)

    p_pos_trim = peaks_pos[1:-1] if len(peaks_pos) > 4 else peaks_pos
    p_neg_trim = peaks_neg[1:-1] if len(peaks_neg) > 4 else peaks_neg

    amp_pos = np.mean(theta_deg[p_pos_trim])
    amp_neg = np.mean(-theta_deg[p_neg_trim])
    theta_m_exp = 0.5 * (amp_pos + amp_neg)

    # Cálculos teóricos y factor de amplificación
    w_f = 2 * np.pi * f_val
    P_m = M_h * r * (w_f**2)
    theta_est_deg = np.degrees((P_m * l_1) / k_eq)

    ratio_teo = w_f / w_n_teo
    FA_teo = 1.0 / abs(1.0 - ratio_teo**2)
    theta_m_teo = theta_est_deg * FA_teo
    FA_exp = theta_m_exp / theta_est_deg

    # Guardar resultados
    freqs_list.append(f_val)
    w_f_list.append(w_f)
    P_m_list.append(P_m)
    theta_est_list.append(theta_est_deg)
    teo_ratios.append(ratio_teo)
    teo_FAs.append(FA_teo)
    teo_amps.append(theta_m_teo)
    exp_amps.append(theta_m_exp)
    exp_FAs.append(FA_exp)

    # Graficar ventana final de 2.0 s en estado estacionario
    mask = (t >= t[-1] - 2.0) & (t <= t[-1])
    t_win = t[mask] - t[mask][0]
    th_win = theta_deg[mask]

    axes[idx].plot(t_win, th_win, color=colors[idx], linewidth=1.2,
                   label=f'$f_f = {f_val:.2f}$ Hz')
    axes[idx].set_ylabel(r'$\theta(t)$ [$^\circ$]', fontsize=10)
    axes[idx].grid(True, linestyle='--', alpha=0.45)
    axes[idx].legend(loc='upper right', fontsize=9)
    axes[idx].set_xlim(0, 2.0)

axes[-1].set_xlabel('Tiempo de ventana estacionaria $t$ [s]', fontsize=10)
fig.suptitle(r'Respuesta angular experimental $\theta(t)$ en estado estacionario',
             fontsize=11.5, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('grafica_forzada_senales.png', dpi=300)
plt.show()

# 4. Gráfica 2: Factor de amplificación FA vs relación de frecuencias (ambas curvas)
r_grid = np.linspace(0.50, 1.35, 1500)

# Curva 1: Teórica inicial (resonancia en wf / wn_teo = 1.0)
r_grid_teo = r_grid[np.abs(r_grid - 1.0) > 0.015]
FA_curve_teo = 1.0 / np.abs(1.0 - r_grid_teo**2)

# Curva 2: Teórica ajustada a wn_exp = 23.19 rad/s (resonancia en 1.2244)
ratio_wn = w_n_exp / w_n_teo
r_grid_exp = r_grid[np.abs((r_grid / ratio_wn) - 1.0) > 0.015]
FA_curve_exp_ref = 1.0 / np.abs(1.0 - (r_grid_exp / ratio_wn)**2)

fig, ax = plt.subplots(figsize=(7.8, 5.0))

ax.plot(r_grid_teo, FA_curve_teo, color='#2ca02c', linewidth=2.0,
        label=r'Curva teórica ($\omega_{n,\mathrm{teo}} = 18.94$ rad/s)')
ax.plot(r_grid_exp, FA_curve_exp_ref, color='#1f77b4', linestyle='-.', linewidth=1.8,
        label=r'Curva teórica ajustada a $\omega_{n,\mathrm{exp}} = 23.19$ rad/s')

ax.axvline(1.0, color='#2ca02c', linestyle=':', alpha=0.7, linewidth=1.2,
           label=r'Resonancia teórica ($\omega_f / \omega_{n,\mathrm{teo}} = 1.00$)')
ax.axvline(ratio_wn, color='#1f77b4', linestyle=':', alpha=0.7, linewidth=1.2,
           label=rf'Resonancia experimental ($\omega_{{n,\mathrm{{exp}}}}/\omega_{{n,\mathrm{{teo}}}} = {ratio_wn:.2f}$)')

ax.scatter(teo_ratios, exp_FAs, color='#d62728', s=65, zorder=5,
           label='Datos experimentales')

offsets = [(8, -4), (8, -6), (-98, 4)]
for i, f_val in enumerate(freqs_list):
    ax.annotate(f'{f_val:.2f} Hz (FA={exp_FAs[i]:.2f})',
                (teo_ratios[i], exp_FAs[i]),
                textcoords="offset points", xytext=offsets[i], fontsize=8.5, color='#222222')

ax.set_title(r'Factor de amplificación $FA$ vs. relación de frecuencias $\omega_f / \omega_{n,\mathrm{teo}}$',
             fontsize=11, fontweight='bold')
ax.set_xlabel(r'Relación de frecuencias $\omega_f / \omega_{n,\mathrm{teo}}$', fontsize=10)
ax.set_ylabel('Factor de amplificación $FA$', fontsize=10)
ax.set_ylim(0, 25)
ax.set_xlim(0.75, 1.32)
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(loc='upper left', fontsize=8.3)
plt.tight_layout()
plt.savefig('grafica_forzada_FA.png', dpi=300)
plt.show()

# 5. Imprimir tabla resumen en consola
tabla = pd.DataFrame({
    'f_f [Hz]': freqs_list,
    'w_f [rad/s]': np.round(w_f_list, 2),
    'P_m [N]': np.round(P_m_list, 4),
    'theta_est [deg]': np.round(theta_est_list, 4),
    'wf/wn_teo': np.round(teo_ratios, 4),
    'theta_m_exp [deg]': np.round(exp_amps, 4),
    'theta_m_teo [deg]': np.round(teo_amps, 2),
    'FA_exp': np.round(exp_FAs, 2),
    'FA_teo': np.round(teo_FAs, 2),
})
print(tabla.to_string(index=False))
