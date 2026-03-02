import math
from scipy.optimize import brentq
import matplotlib.pyplot as plt

# -----------------------------
# Datos / constantes
# -----------------------------
GSD = 1.5                # [m]
MTF_req = 0.12           # MTF requerida a nyquist (margen ~9% sobre 0.11)

MTF_aberraciones        = 0.95
MTF_fabricacion         = 0.98
MTF_g2o_vibraciones     = 0.99
MTF_g2o_termoelastico   = 0.95

# -----------------------------
# Datos Detector 
# -----------------------------
dpx = 13.0               # tamaño de píxel en x [µm]
dpy = 13.0               # tamaño de píxel en y [µm]
dpx_mm = dpx * 1e-3      # a milímetros
dpy_mm = dpy * 1e-3
dpx_m  = dpx * 1e-6      # a metros

CTF = 0.5
MTF_detector = 0.636 * CTF

# -----------------------------
# Vector de alturas
# -----------------------------
H_min_km = 300
H_max_km = 800

H_vec_km = []
H_vec_m  = []

for H_km in range(H_min_km, H_max_km + 50, 50):
    H_vec_km.append(H_km)
    H_vec_m.append(H_km * 1000.0)

# -----------------------------
# Datos Telescopio Korsch 
# -----------------------------
r = 0.3                         # relacion de obscuracion
MTF_alineamiento = 0.80

"""
Para el caso en el que querramos sacarnos exclusivamente diámetro mínimo
para la banda más restrictiva, para un cierto combo detector-telescopio 
a nuestra elección, cambiar los valores de entrada con los datos que se 
han provisto en el pdf del TFG. 
"""

# -----------------------------
# Cálculos
# -----------------------------
f_s   = 1.0 / dpx_mm            # frecuencia de muestreo [lp/mm]
f_nyq = f_s / 2.0               # frecuencia de Nyquist [lp/mm]

MTF_others = (MTF_aberraciones *
              MTF_fabricacion *
              MTF_g2o_termoelastico *
              MTF_g2o_vibraciones *
              MTF_alineamiento *
              MTF_detector)

MTF_diff_req = MTF_req / MTF_others   # MTF de difracción requerida


# -----------------------------
# MTF difracción en función de X = f_nyq / f_corte
# -----------------------------
def MTF_diffraction(X):

    # A (solo definido para este intervalo)
    if 0.0 <= X <= 1.0:
        A = (2.0 / math.pi) * (math.acos(X) - X * math.sqrt(1.0 - X**2))
    else:
        A = 0.0

    # B: usa Y = X/r (solo existe si 0<=Y<=1)
    B = 0.0
    if r > 0.0:
        Y = X / r
        if 0.0 <= Y <= 1.0:
            B = (2.0 * r**2 / math.pi) * (math.acos(Y) - Y * math.sqrt(1.0 - Y**2))

    # C: término por tramos según el valor de X
    C = 0.0
    if r > 0.0:
        x1 = (1.0 - r) / 2.0
        x2 = (1.0 + r) / 2.0

        # Caso 1: 0 < X <= (1-r)/2
        if 0.0 < X <= x1:
            C = -2.0 * r**2

        # Caso 2: (1-r)/2 < X <= (1+r)/2
        elif x1 < X <= x2:
            # En alpha hay un acos() -> su argumento debe estar en [-1,1].
            # Por redondeos numéricos puede salir 1.0000000001, así que se "clampa".
            arg = (1.0 + r**2 - 4.0 * X**2) / (2.0 * r)
            arg = max(-1.0, min(1.0, arg))   # clamp para evitar domain error

            alpha = math.acos(arg)

            term1 = math.sin(alpha)
            term2 = ((1.0 + r**2) / math.pi) * alpha

            k = (1.0 + r) / (1.0 - r)
            term3 = (2.0 * (1.0 - r**2) / math.pi) * math.atan(k * math.tan(alpha / 2.0))

            C = (2.0 * r / math.pi) * (term1 + term2 - term3) - 2.0 * r**2

        # Caso 3: X >= (1+r)/2  -> en tu apunte: C = 0
        else:
            C = 0.0

    # MTF de difracción final (apertura anular):
    # MTF_diff = (A + B + C) / (1 - r^2)
    return (A + B + C) / (1.0 - r**2)


# -----------------------------
# Resolver X* tal que MTF_diffraction(X*) = MTF_diff_req
# -----------------------------
# Definimos una función "error" (residuo):
# g(X) = MTF_diffraction(X) - MTF_diff_req
# y buscamos el X que hace g(X)=0.
def g(X):
    return MTF_diffraction(X) - MTF_diff_req

# brentq es un método robusto tipo bisección (usa un intervalo y garantiza convergencia si hay cambio de signo)
# NO necesita un X inicial: solo un intervalo [a,b] donde g cambie de signo
# Aquí usamos el rango físico X∈(0,1)
# xtol es la tolerancia para la cual paramos de iterar
# maxiter el maximo de iteraciones

X_star = brentq(g, 1e-9, 1.0 - 1e-9, xtol=1e-8, maxiter=200)

f_corte = f_nyq / X_star               # [lp/mm] despejando

#---------------------
# bandas
#---------------------
bands = [
    {"name": "Blue",  "lambda_c_nm": 482.5}, 
    {"name": "Green", "lambda_c_nm": 555.0},
    {"name": "Red",   "lambda_c_nm": 650.0},
    {"name": "NIR",   "lambda_c_nm": 820.0},
    {"name": "PAN",   "lambda_c_nm": 600.0},
]

# -----------------------------
# D_min vs Altura por banda
# -----------------------------
Dmin_by_band = {}

for band in bands:

    name = band["name"]
    lambda_c_m = band["lambda_c_nm"] * 1e-9   # nm -> m

    Dmin_vec = []
    for H in H_vec_m:
        f = dpx_m * H / GSD                                 # distancia focal [m]
        D_min = (f_corte * 1e3) * lambda_c_m * f            # f_corte[lp/mm] -> [ciclos/m] multiplicando por 1e3
        Dmin_vec.append(D_min)

    Dmin_by_band[name] = Dmin_vec
    
# -----------------------------
# Encontrar banda más restrictiva (mayor D_min)
# -----------------------------
band_restrictive = None
Dmax_restrictive = -1.0

for name, vec in Dmin_by_band.items():
    Dmax = max(vec)
    if Dmax > Dmax_restrictive:
        Dmax_restrictive = Dmax
        band_restrictive = name

# -----------------------------
# Prints
# -----------------------------    
print("MTF_others           =", MTF_others)
print("MTF_diff_req         =", MTF_diff_req)
print("X* = f_nyq / f_corte  =", X_star)
print("f_corte [lp/mm]       =", f_corte)
print(f"\n=== BANDA MÁS RESTRICTIVA: {band_restrictive} ===")
print("=== VECTOR (H_km, D_min_m) ===")
for i in range(len(H_vec_km)):
    print("H =", H_vec_km[i], "km  ->  D_min =", Dmin_by_band[band_restrictive][i], "m")

# -----------------------------
# Gráfica: Altura vs D_min (todas las bandas)
# -----------------------------
plt.figure()
for name, Dmin_vec in Dmin_by_band.items():
    plt.plot(H_vec_km, Dmin_vec, marker='o', label=name)

plt.xlabel("Altura H [km]")
plt.ylabel("Diámetro mínimo D_min [m]")
plt.title("D_min vs Altura (MTF) - por banda")
plt.grid(True)
plt.legend()
plt.show()

