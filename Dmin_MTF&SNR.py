import math
import matplotlib.pyplot as plt  
from scipy.optimize import brentq

# =========================================================
#                 CÓDIGO UNIFICADO (SNR + MTF)
#   OUTPUT:
#   (1) Óptimo por altura (minimizamos D_min cumpliendo SNR y MTF, peor banda)
#   (2) Top 3 por altura (alternativas cercanas)
#   (3) Menú: seleccionamos un combo y mostramos su tabla por alturas
# =========================================================

# -----------------------------
# Datos / constantes
# -----------------------------
G = 6.67430e-11          # [m^3/(kg·s^2)]
M_earth = 5.9722e24      # [kg]
R_earth = 6378137.0      # [m]
c = 299792458.0          # [m/s]
h = 6.62607015e-34       # [J·s]

GSD = 1.5                # [m]
Lref = 100               # [W/(m2⋅sr⋅μm)]
phi = 0

# Requisitos con margen
SNR = 132                # margen ~10% sobre 120
MTF_req = 0.12           # margen ~9% sobre 0.11

sigma_e = 100            # [e-]

# Factores MTF (pérdidas típicas)
MTF_aberraciones        = 0.95
MTF_fabricacion         = 0.98
MTF_g2o_vibraciones     = 0.99
MTF_g2o_termoelastico   = 0.95

# -----------------------------
# Vector de alturas
# -----------------------------
H_min_km = 300
H_max_km = 800

H_vec_km = []
H_vec_m = []
for H_km in range(H_min_km, H_max_km + 50, 50):   # malla de alturas
    H_vec_km.append(H_km)
    H_vec_m.append(H_km * 1000.0)

# -----------------------------
# Telescopios (Topt + r) + MTF_alineamiento
# -----------------------------
telescopes = [
    {"name": "Refractivo",        "Topt": 0.865, "r": 0.00, "MTF_align": 0.90},
    {"name": "Ritchey-Chretien",  "Topt": 0.847, "r": 0.15, "MTF_align": 0.85},
    {"name": "Korsch",            "Topt": 0.821, "r": 0.30, "MTF_align": 0.80},
    {"name": "TMA_sin_obscurar",  "Topt": 0.797, "r": 0.00, "MTF_align": 0.70},
]

# -----------------------------
# Bandas espectrales
# -----------------------------
bands = [
    {"name": "Blue",  "lambda_c_nm": 482.5, "delta_lambda_nm": 65.0},
    {"name": "Green", "lambda_c_nm": 555.0, "delta_lambda_nm": 80.0},
    {"name": "Red",   "lambda_c_nm": 650.0, "delta_lambda_nm": 90.0},
    {"name": "NIR",   "lambda_c_nm": 820.0, "delta_lambda_nm": 160.0},
    {"name": "PAN",   "lambda_c_nm": 600.0, "delta_lambda_nm": 300.0},
]

# -----------------------------
# Tabla QE CCD98-50 (Minimum QE) [%] vs lambda [nm]
# -----------------------------
ccd98_qe_table_nm = [400, 500, 600, 700, 800, 900]
ccd98_qe_table_min_percent = [42, 75, 83, 82, 67, 39]

# -----------------------------
# CTF detectores (para MTF_detector ≈ 0.636·CTF)
# TH7834C: CTF por λ (500/600/700); para NIR/PAN usamos peor caso (conservador)
# -----------------------------
CTF_by_detector = {
    "TH7815":   {"default": 0.65},
    "TH31547":  {"default": 0.50},
    "CCD98-50": {"default": 0.50},
    "TH7834C":  {"by_nm": {500: 0.75, 600: 0.62, 700: 0.47}, "default": 0.47}
}

# -----------------------------
# Detectores (SNR + MTF)
# -----------------------------
detectors = [
    {
        "name": "TH7834C",
        "type": "RESP",
        "dpx": 6.5,
        "dpy": 6.5,
        "TDI": 1,
        "CVF": 6.0,
        "PRNU_min": -0.1,
        "R_resp_by_band": {"Blue": 3.4, "Green": 3.8, "Red": 4.8, "NIR": 3.4, "PAN": 3.4},
        "pixel_per_line": 12000
    },
    {
        "name": "TH31547",
        "type": "RESP",
        "dpx": 13.0,
        "dpy": 13.0,
        "TDI": 4,
        "CVF": 5.2,
        "PRNU_min": -0.05,
        "R_resp_by_band": {"Blue": 14.0, "Green": 16.0, "Red": 19.5, "NIR": 13.0, "PAN": 14.0},
        "pixel_per_line": 6000
    },
    {
        "name": "TH7815",
        "type": "RESP",
        "dpx": 10.0,
        "dpy": 10.0,
        "TDI": 1,
        "CVF": 5.0,
        "PRNU_min": -0.1,
        "R_resp_by_band": {"Blue": 6.5, "Green": 7.5, "Red": 9.3, "NIR": 6.0, "PAN": 6.5},
        "pixel_per_line": 4096
    },
    {
        "name": "CCD98-50",
        "type": "QE_TABLE",
        "dpx": 13.0,
        "dpy": 13.0,
        "TDI": 20,
        "CVF": None,
        "PRNU_min": -0.05,
        "pixel_per_line": 6000
    },
]

# -----------------------------
# Cálculos SNR (independientes de la altura)
# -----------------------------
Ne_min = 0.5 * (SNR**2 + math.sqrt(SNR**4 + 4*(SNR**2)*(sigma_e**2)))  # e- mínimos

# =========================================================
#                 FUNCIONES AUXILIARES
# =========================================================

def interp_linear(x, x_list, y_list):
    # interpolación lineal (tabla QE)
    if x <= x_list[0]:
        return y_list[0]
    if x >= x_list[-1]:
        return y_list[-1]
    for i in range(len(x_list) - 1):
        x0 = x_list[i]
        x1 = x_list[i + 1]
        if x0 <= x <= x1:
            y0 = y_list[i]
            y1 = y_list[i + 1]
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return y_list[-1]

def get_QE(detector, band_name, lambda_c_nm):
    # QE por banda (tabla para CCD98-50 / responsividad para el resto)
    if detector["type"] == "QE_TABLE":
        qe_percent = interp_linear(lambda_c_nm, ccd98_qe_table_nm, ccd98_qe_table_min_percent)
        return qe_percent / 100.0
    else:
        R_resp = detector["R_resp_by_band"][band_name]
        dpx = detector["dpx"]
        dpy = detector["dpy"]
        CVF = detector["CVF"]
        QE = (1e29 * h * c * R_resp) / (dpx * dpy * lambda_c_nm * CVF)
        return QE

def get_CTF(detector_name, band_name, lambda_c_nm):
    # CTF por banda (si hay tabla por λ) o valor por defecto
    info = CTF_by_detector[detector_name]
    if "by_nm" not in info:
        return info["default"]

    by_nm = info["by_nm"]
    if band_name in ["Blue", "Green", "Red"]:
        nearest = min(by_nm.keys(), key=lambda k: abs(lambda_c_nm - k))
        return by_nm[nearest]

    return info["default"]

def compute_Dmin_SNR_at_height(H_m, telescope, detector, band):
    # D_min por SNR (altura + banda)
    dpx = detector["dpx"]
    dpy = detector["dpy"]
    dpx_m = dpx * 1e-6

    TDI = detector["TDI"]
    PRNU_min = detector["PRNU_min"]

    Topt = telescope["Topt"]
    r = telescope["r"]

    name = band["name"]
    lambda_c = band["lambda_c_nm"]
    delta_lambda_um = band["delta_lambda_nm"] * 1e-3

    QE = get_QE(detector, name, lambda_c)

    f = dpx_m * H_m / GSD
    V = math.sqrt((G * M_earth) / (R_earth + H_m))
    Vp = (R_earth / (R_earth + H_m)) * V
    tau = GSD / Vp

    Irrd = (Ne_min * h * c) / (QE * (1 + PRNU_min) * dpx * dpy * tau * lambda_c * TDI) * 1e21
    T_num = math.sqrt((((math.pi * Topt * delta_lambda_um * (math.cos(phi)**4) * Lref) / Irrd) - 1.0) / 4.0)

    D_min = f / (T_num * math.sqrt(1.0 - r**2))
    return D_min

def MTF_diffraction_obscured(X, r):
    # MTF de difracción para apertura anular (r = D_obsc/D)
    if X <= 0.0:
        return 1.0
    if X >= 1.0:
        return 0.0

    A = (2.0 / math.pi) * (math.acos(X) - X * math.sqrt(max(0.0, 1.0 - X**2)))

    if r <= 0.0:
        return A

    B = 0.0
    Y = X / r
    if 0.0 <= Y <= 1.0:
        B = (2.0 * r**2 / math.pi) * (math.acos(Y) - Y * math.sqrt(max(0.0, 1.0 - Y**2)))

    x1 = (1.0 - r) / 2.0
    x2 = (1.0 + r) / 2.0

    if 0.0 < X <= x1:
        C = -2.0 * r**2
    elif x1 < X <= x2:
        arg = (1.0 + r**2 - 4.0 * X**2) / (2.0 * r)
        arg = max(-1.0, min(1.0, arg))  # clamp
        alpha = math.acos(arg)

        term1 = math.sin(alpha)
        term2 = ((1.0 + r**2) / math.pi) * alpha

        k = (1.0 + r) / (1.0 - r)
        term3 = (2.0 * (1.0 - r**2) / math.pi) * math.atan(k * math.tan(alpha / 2.0))

        C = (2.0 * r / math.pi) * (term1 + term2 - term3) - 2.0 * r**2
    else:
        C = 0.0

    return (A + B + C) / (1.0 - r**2)

def compute_Dmin_MTF_at_height(H_m, telescope, detector, band):
    # D_min por MTF (altura + banda)
    dpx_um = detector["dpx"]
    dpx_mm = dpx_um * 1e-3
    dpx_m  = dpx_um * 1e-6

    f_s   = 1.0 / dpx_mm
    f_nyq = f_s / 2.0

    CTF = get_CTF(detector["name"], band["name"], band["lambda_c_nm"])
    MTF_detector = 0.636 * CTF

    MTF_others = (MTF_aberraciones *
                  MTF_fabricacion *
                  MTF_g2o_termoelastico *
                  MTF_g2o_vibraciones *
                  telescope["MTF_align"] *
                  MTF_detector)

    MTF_diff_req = MTF_req / MTF_others
    if MTF_diff_req >= 1.0:
        return float("inf")

    def g(X):
        return MTF_diffraction_obscured(X, telescope["r"]) - MTF_diff_req

    X_star = brentq(g, 1e-9, 1.0 - 1e-9, xtol=1e-8, maxiter=200)

    f_corte_lpmm = f_nyq / X_star
    f_corte_cyc_m = f_corte_lpmm * 1e3

    lambda_c_m = band["lambda_c_nm"] * 1e-9
    f = dpx_m * H_m / GSD

    D_min = f_corte_cyc_m * lambda_c_m * f
    return D_min

def eval_combo_at_height(H_m, telescope, detector):
    # peor banda del combo (Dmax sobre bandas de Dmax(SNR,MTF))
    candidates = []

    for band in bands:  # barrido por bandas
        D_snr = compute_Dmin_SNR_at_height(H_m, telescope, detector, band)
        D_mtf = compute_Dmin_MTF_at_height(H_m, telescope, detector, band)

        if D_snr >= D_mtf:
            crit = "SNR"
        else:
            crit = "MTF"

        D_req = max(D_snr, D_mtf)
        candidates.append((band["name"], D_req, crit))

    b_star, d_star, crit_star = max(candidates, key=lambda x: x[1])
    return d_star, b_star, crit_star

# =========================================================
#           (1) ÓPTIMO + (2) TOP 3 POR ALTURA
# =========================================================

best_by_height = []
top3_by_height = []

for i in range(len(H_vec_km)):  # barrido alturas

    H_km = H_vec_km[i]
    H_m  = H_vec_m[i]

    ranking_this_height = []  # lista combos (para top3/óptimo)

    for telescope in telescopes:          # barrido telescopios
        for detector in detectors:        # barrido detectores

            d_star, b_star, crit_star = eval_combo_at_height(H_m, telescope, detector)
            ranking_this_height.append((d_star, telescope["name"], detector["name"], b_star, crit_star))

    ranking_this_height.sort(key=lambda x: x[0])  # ordenar por D_min

    best = ranking_this_height[0]  # óptimo
    best_by_height.append((H_km, best[1], best[2], best[0], best[3], best[4]))

    top3 = ranking_this_height[:3]  # top3
    top3_by_height.append((H_km, top3))

# -----------------------------
# OUTPUT (1): ÓPTIMO
# -----------------------------
print("=== OPTIMO POR ALTURA ===")
print("H (km), telescopio, detector, D_min, banda limitante, criterio limitante")
for row in best_by_height:
    print(str(row[0]) + "," + str(row[1]) + "," + str(row[2]) + "," + str(row[3]) + "," + str(row[4]) + "," + str(row[5]))

# -----------------------------
# PLOT (1): ÓPTIMO POR ALTURA (D_min vs H)  
H_plot_opt = [row[0] for row in best_by_height]   # km
D_plot_opt = [row[3] for row in best_by_height]   # m

plt.figure()
plt.plot(H_plot_opt, D_plot_opt, marker='o')
plt.xlabel("Altura H (km)")
plt.ylabel("D_min óptimo (m)")
plt.title("Óptimo por altura: D_min (peor banda, SNR/MTF) vs H")
plt.grid(True)
plt.show()

# -----------------------------
# OUTPUT (2): TOP 3 (sin números)
# -----------------------------
print("\n=== TOP 3 POR ALTURA ===")
for H_km, top3 in top3_by_height:
    print("\nH (km) = " + str(H_km))
    print("telescopio, detector, D_min, banda limitante, criterio limitante")
    for item in top3:
        d_, tel_, det_, band_, crit_ = item
        print(tel_ + "," + det_ + "," + str(d_) + "," + band_ + "," + crit_)

# =========================================================
#           (3) MENÚ: COMBO FIJO Y TABLA POR ALTURAS
# =========================================================

print("\n" + "="*60)
print("MENÚ DE SELECCIÓN (COMBO FIJO)")

print("\nSeleccionamos un telescopio (1-" + str(len(telescopes)) + "):")
for idx, t in enumerate(telescopes, start=1):  # listado telescopios
    print(str(idx) + " -> " + t["name"])

tel_choice = int(input("Telescopio = ")) - 1
while tel_choice < 0 or tel_choice >= len(telescopes):  # validación
    tel_choice = int(input("Telescopio (1-" + str(len(telescopes)) + ") = ")) - 1

print("\nSeleccionamos un detector (1-" + str(len(detectors)) + "):")
for idx, d in enumerate(detectors, start=1):  # listado detectores
    print(str(idx) + " -> " + d["name"])

det_choice = int(input("Detector = ")) - 1
while det_choice < 0 or det_choice >= len(detectors):  # validación
    det_choice = int(input("Detector (1-" + str(len(detectors)) + ") = ")) - 1

tel_selected = telescopes[tel_choice]
det_selected = detectors[det_choice]

print("\n=== COMBO SELECCIONADO ===")
print("Telescopio =", tel_selected["name"])
print("Detector   =", det_selected["name"])

print("\nH (km), telescopio, detector, D_min, banda limitante, criterio limitante")

D_plot_menu = []  

for i in range(len(H_vec_km)):  # tabla por alturas (combo fijo)
    H_km = H_vec_km[i]
    H_m  = H_vec_m[i]
    d_star, b_star, crit_star = eval_combo_at_height(H_m, tel_selected, det_selected)

    D_plot_menu.append(d_star)  

    print(str(H_km) + "," + tel_selected["name"] + "," + det_selected["name"] + "," + str(d_star) + "," + b_star + "," + crit_star)

# -----------------------------
# PLOT (2): COMBO DEL MENÚ (D_min vs H) 
# -----------------------------
plt.figure()
plt.plot(H_vec_km, D_plot_menu, marker='o')
plt.xlabel("Altura H (km)")
plt.ylabel("D_min (m)")
plt.title(f'Combo fijo: {tel_selected["name"]} + {det_selected["name"]}  |  D_min vs H')
plt.grid(True)
plt.show()

# =======================================================================================
# (4) EXTRA: INTRODUCIR UNA ALTURA CONCRETA PARA SACAR VALORES (Post selección órbita)
# =======================================================================================

print("\n" + "="*60)
print("EXTRA: ÓPTIMO PARA UNA ALTURA CONCRETA")

H_input_km = float(input("Introduce altura H (km): "))
H_input_m  = H_input_km * 1000.0

ranking_this_height = []  # lista combos (para encontrar el óptimo en esa altura)

for telescope in telescopes:
    for detector in detectors:
        d_star, b_star, crit_star = eval_combo_at_height(H_input_m, telescope, detector)
        ranking_this_height.append((d_star, telescope["name"], detector["name"], b_star, crit_star))

ranking_this_height.sort(key=lambda x: x[0])  # ordenar por D_min
best = ranking_this_height[0]  # óptimo en esa altura

print("\n=== ÓPTIMO PARA H = " + str(H_input_km) + " km ===")
print("H (km), telescopio, detector, D_min, banda limitante, criterio limitante")
print(str(H_input_km) + "," + str(best[1]) + "," + str(best[2]) + "," + str(best[0]) + "," + str(best[3]) + "," + str(best[4]))