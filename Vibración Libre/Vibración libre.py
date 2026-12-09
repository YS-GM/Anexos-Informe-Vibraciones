import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, butter, filtfilt

# ==============================================================================
# 1. PARÁMETROS DEL BANCO HVT12f (Guía de laboratorio y mediciones)
# ==============================================================================
SENS_V_MM = 0.350   # Sensibilidad del LVDT: 350 mV/mm = 0.350 V/mm
D_MM = 126.0        # Distancia del pivote al LVDT (mm)

# Parámetros teóricos (sin amortiguador)
m_b = 2.099         # Masa de la viga (kg)
L = 0.840           # Longitud de la viga (m)
m_e = 5.105         # Masa del motor excitador (kg)
l_1 = 0.51          # Distancia pivote - motor (m)
l_2 = 0.66          # Distancia pivote - resorte (m)
k = 1500.0          # Rigidez del resorte (N/m)

# Cálculo teórico de referencia
I_teo = (1/3) * m_b * (L**2) + m_e * (l_1**2)
k_eq = k * (l_2**2)
w_teo = np.sqrt(k_eq / I_teo)
f_teo = w_teo / (2 * np.pi)
T_teo = 1.0 / f_teo

print("=== VALORES TEÓRICOS ===")
print(f"I_teo = {I_teo:.4f} kg·m^2 | k_eq = {k_eq:.2f} N·m/rad")
print(f"T_n   = {T_teo:.4f} s | f_n = {f_teo:.2f} Hz | w_n = {w_teo:.2f} rad/s\n")

# ==============================================================================
# 2. FUNCIÓN PARA PROCESAR CADA ARCHIVO .CSV DE PICOSCOPE 6
# ==============================================================================
def procesar_toma(ruta_csv, nombre):
    # Los archivos de PicoScope usan ';' como separador y ',' como decimal.
    # Se omiten la fila 1 (unidades) y la fila 2 (en blanco).
    df = pd.read_csv(ruta_csv, sep=';', decimal=',', skiprows=[1, 2])
    df.columns = ['t', 'chA', 'chB']
    df = df.dropna()

    t = df['t'].values
    v = df['chB'].values  # La señal del LVDT está en el Canal B

    # Verificar si hubo oscilación real (amplitud pico a pico > 0.1 V)
    ptp = np.ptp(v)
    if ptp < 0.1:
        print(f"--- {nombre} ({ruta_csv}) ---")
        print(f"DESCARTADA: señal en reposo sin oscilación (pico a pico = {ptp:.4f} V).\n")
        return None

    # Corrección de offset DC usando el tramo en reposo antes de soltar (t < -4.6 s)
    v_offset = np.mean(v[t < -4.6])
    v_corr = v - v_offset

    # Conversión: Voltaje -> Desplazamiento lineal (mm) -> Ángulo (rad y grados)
    delta_mm = v_corr / SENS_V_MM
    theta_rad = np.arctan(delta_mm / D_MM)
    theta_deg = np.degrees(theta_rad)

    # Filtro pasa-bajas suave (20 Hz) únicamente para detectar picos sin ruido
    fs = 1.0 / np.median(np.diff(t))
    b, a = butter(4, 20.0 / (fs / 2), btype='low')
    theta_filt = filtfilt(b, a, theta_rad)

    # Detección de picos máximos locales (separados al menos 0.2 s)
    peaks, _ = find_peaks(theta_filt, distance=int(0.2 * fs), prominence=0.001)

    # Tomar desde el pico máximo (inicio limpio de la oscilación libre) hasta el último
    idx_max = np.argmax(theta_filt[peaks])
    peaks_validos = peaks[idx_max:]

    t_peaks = t[peaks_validos]
    th_peaks_deg = np.degrees(theta_filt[peaks_validos])

    # Cálculo de parámetros experimentales sobre N ciclos completos
    N_ciclos = len(t_peaks) - 1
    dt_total = t_peaks[-1] - t_peaks[0]
    T_n = dt_total / N_ciclos
    f_n = 1.0 / T_n
    w_n = 2 * np.pi * f_n

    print(f"--- {nombre} ({ruta_csv}) ---")
    print(f"Offset DC corregido : {v_offset:.5f} V")
    print(f"Ciclos analizados N : {N_ciclos} (desde t={t_peaks[0]:.4f} s hasta t={t_peaks[-1]:.4f} s)")
    print(f"Intervalo dt        : {dt_total:.4f} s")
    print(f"Amplitud máxima     : {th_peaks_deg[0]:.3f}° ({theta_filt[peaks_validos[0]]:.5f} rad)")
    print(f"T_n = {T_n:.4f} s | f_n = {f_n:.4f} Hz | w_n = {w_n:.4f} rad/s\n")

    return {
        't': t, 'theta_deg': theta_deg,
        't_peaks': t_peaks, 'th_peaks_deg': th_peaks_deg,
        'T_n': T_n, 'f_n': f_n, 'w_n': w_n, 'N': N_ciclos
    }

# ==============================================================================
# 3. EJECUCIÓN SOBRE LOS TRES ARCHIVOS
# ==============================================================================
archivos = [
    ('Toma 1', '20261127-0001vigalibre1_1.csv'),
    ('Toma 2', '20261127-0001 Viga libre 2.csv'),
    ('Toma 3', '20261127-0001 Viga libre 3.csv'),
]

resultados = {}
for nombre, ruta in archivos:
    res = procesar_toma(ruta, nombre)
    if res is not None:
        resultados[nombre] = res

# Promedio experimental y errores relativos
T_prom = np.mean([r['T_n'] for r in resultados.values()])
f_prom = np.mean([r['f_n'] for r in resultados.values()])
w_prom = np.mean([r['w_n'] for r in resultados.values()])

err_T = abs(T_prom - T_teo) / T_teo * 100
err_f = abs(f_prom - f_teo) / f_teo * 100

print("=== RESUMEN FINAL (PROMEDIO EXPERIMENTAL) ===")
print(f"T_n = {T_prom:.4f} s (Error: {err_T:.2f}%)")
print(f"f_n = {f_prom:.2f} Hz (Error: {err_f:.2f}%)")
print(f"w_n = {w_prom:.2f} rad/s (Error: {err_f:.2f}%)")

# ==============================================================================
# 4. GRÁFICA DE ÁNGULO VS. TIEMPO (TOMA 2 COMO REFERENCIA)
# ==============================================================================
r2 = resultados['Toma 2']
t_inicio = -4.15  # Desplazamos el eje para que la liberación arranque en t = 0 s
mask = r2['t'] >= t_inicio

t_plot = r2['t'][mask] - t_inicio
th_plot = r2['theta_deg'][mask]
tp_plot = r2['t_peaks'] - t_inicio
thp_plot = r2['th_peaks_deg']

# Usar dpi=120 en subplots evita que la ventana de Windows agrande las fuentes
fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=120)

ax.plot(t_plot[::5], th_plot[::5], color='#1f4e78', lw=1.1,
        label='Respuesta angular experimental $\\theta(t)$ (Toma 2)')
ax.scatter(tp_plot, thp_plot, color='#c0392b', s=18, zorder=5,
           label=f'Picos máximos locales ($N = {r2["N"]}$ ciclos)')

# Flecha y etiqueta de Tn centradas sin tocar el eje Y
ax.annotate('', xy=(tp_plot[1], thp_plot[0] + 0.06), xytext=(tp_plot[0], thp_plot[0] + 0.06),
            arrowprops=dict(arrowstyle='<->', color='black', lw=1.0))
ax.text((tp_plot[0] + tp_plot[1]) / 2 + 0.12, thp_plot[0] + 0.09, f'$T_n = {r2["T_n"]:.4f}$ s',
        ha='center', va='bottom', fontsize=8.5, fontweight='bold')

ax.axhline(0, color='gray', linestyle='--', lw=0.8, alpha=0.7)
ax.set_title('Oscilación Libre del Sistema Rotacional HVT12f (Ángulo vs. Tiempo)',
             fontsize=10.5, fontweight='bold', pad=10)
ax.set_xlabel('Tiempo $t$ [s]', fontsize=9.5)
ax.set_ylabel('Desplazamiento angular $\\theta$ [$^\\circ$]', fontsize=9.5)
ax.tick_params(axis='both', labelsize=8.5)
ax.set_xlim(0, 7.6)
ax.set_ylim(-1.05, 1.12)
ax.grid(True, linestyle=':', alpha=0.6)
ax.legend(loc='upper right', frameon=True, fontsize=8.5)

plt.tight_layout()
plt.savefig('grafica_vibracion_libre.png', dpi=300, bbox_inches='tight')
plt.show()