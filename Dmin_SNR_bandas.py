import math
import matplotlib.pyplot as plt

# -----------------------------
# Datos / constantes
# -----------------------------
G = 6.67430e-11          # Constante de gravitación universal [m^3/(kg·s^2)]
M_earth = 5.9722e24      # Masa de la Tierra [kg]
R_earth = 6378137.0      # Radio de la Tierra [m]
c = 299792458.0          # velocidad de la luz [m/s]
h = 6.62607015e-34       # constante de Planck [J·s]

GSD = 1.5                # [m]
Lref = 100               # [W/(m2⋅sr⋅μm)]
phi = 0
SNR = 120
sigma_e = 100

# -----------------------------
# Datos Detector TH31547
# -----------------------------
dpx = 13.0               # tamaño de píxel en x [µm]
dpy = 13.0               # tamaño de píxel en y [µm] (aquí igual que dpx, pero no tiene por qué)
dpx_m = dpx * 1e-6       # dpx,dpy en m para las fórmulas orbitales/focales
dpy_m = dpy * 1e-6
TDI = 1
CVF = 5.2                # [µV/e-] 
PRNU_min = -0.05

# -----------------------------
# Vector de alturas
# -----------------------------
H_min_km = 300
H_max_km = 800

H_vec_km = []
H_vec_m = []

for H_km in range(H_min_km, H_max_km + 50, 50):
    H_vec_km.append(H_km)
    H_vec_m.append(H_km * 1000.0)

# -----------------------------
# Datos Telescopio Korsch
# -----------------------------
Topt = 0.821
r = 0.3

# ----------------------------------------------------
# Bandas espectrales y responsividad del TH31547
# ----------------------------------------------------
bands = [
    {
        "name": "Blue",
        "lambda_c_nm": 482.5,        # (450 + 515)/2
        "delta_lambda_nm": 65.0,     # 450–515
        "R_resp": 14.0               # [V·cm^2/µJ] (mínima del intervalo, +restrictiva)
    },
    {
        "name": "Green",
        "lambda_c_nm": 555.0,        # (515 + 595)/2
        "delta_lambda_nm": 80.0,     # 515–595
        "R_resp": 16.0               # [V·cm^2/µJ]
    },
    {
        "name": "Red",
        "lambda_c_nm": 650.0,        # (605 + 695)/2
        "delta_lambda_nm": 90.0,     # 605–695
        "R_resp": 19.5               # [V·cm^2/µJ]
    },
    {
        "name": "NIR",
        "lambda_c_nm": 820.0,        # (740 + 900)/2
        "delta_lambda_nm": 160.0,    # 740–900
        "R_resp": 13.0               # [V·cm^2/µJ]
    },
    {
        "name": "PAN",
        "lambda_c_nm": 600.0,        # (450–750)/2
        "delta_lambda_nm": 300.0,    # 450–750
        "R_resp": 14.0               # [V·cm^2/µJ] 
    }
]


# -----------------------------
# Cálculos (NO dependen de la altura)
# -----------------------------
Ne_min = 0.5 * (SNR**2 + math.sqrt(SNR**4 + 4*(SNR**2)*(sigma_e**2)))   # Número mínimo de electrones

# -----------------------------
# Barrido: calcular Dmin(H) para cada banda
# -----------------------------
Dmin_by_band = {}

for band in bands:

    name = band["name"]
    lambda_c = band["lambda_c_nm"]                  # [nm]
    delta_lambda = band["delta_lambda_nm"]          # [nm]
    R_resp = band["R_resp"]                         # [V·cm^2/µJ]
    
    delta_lambda_um = delta_lambda * 1e-3           # [um] conversión de uds (porque Lref está por um)
    
    QE = (1e29 * h * c * R_resp) / (dpx * dpy * lambda_c * CVF)        # Eficiencia cuántica

    Dmin_vec = []

    for H in H_vec_m:

        f = dpx_m * H / GSD                                                                 # Distancia Focal
        V = math.sqrt((G * M_earth) / (R_earth + H))                                        # Velocidad orbital
        Vp = (R_earth / (R_earth + H)) * V                                                  # Velocidad proyectada en suelo
        tau = GSD / Vp                                                                      # tiempo de integración (por etapa)

        Irrd = (Ne_min * h * c) / (QE * (1 + PRNU_min) * dpx * dpy * tau * lambda_c * TDI) * 1e21    # Irradiancia
        F_num = math.sqrt((((math.pi * Topt * delta_lambda_um * (math.cos(phi)**4) * Lref) / Irrd) - 1.0) / 4.0)      # F#

        D_min = f / F_num                                                                   # D_min

        Dmin_vec.append(D_min)

    Dmin_by_band[name] = Dmin_vec

# -----------------------------
# Prints (vector) para Blue (o la primera que exista)
# -----------------------------
if "Blue" in Dmin_by_band:
    print("=== VECTOR (H_km, D_min_m) BLUE ===")
    for i in range(len(H_vec_km)):
        print("H =", H_vec_km[i], "km  ->  D_min =", Dmin_by_band["Blue"][i], "m")

# -----------------------------
# Gráfica: Altura vs D_min (todas las bandas disponibles)
# -----------------------------
plt.figure()
for name, Dmin_vec in Dmin_by_band.items():
    plt.plot(H_vec_km, Dmin_vec, marker='o', label=name)

plt.xlabel("Altura H [km]")
plt.ylabel("Diámetro mínimo D_min [m]")
plt.title("D_min vs Altura (todas las bandas)")
plt.grid(True)
plt.legend()
plt.show()

