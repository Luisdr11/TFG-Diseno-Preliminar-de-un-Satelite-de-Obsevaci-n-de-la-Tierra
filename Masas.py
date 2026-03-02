import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# 1) ENTRADAS
# -------------------------

H_km = np.array([300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800], dtype=float)

D_m = np.array([
    0.1942162094681324,
    0.22658557771282112, 
    0.25895494595750984,
    0.2913243142021986,
    0.3236936824468873,
    0.35606305069157607,
    0.3884324189362648,
    0.4208017871809535,
    0.45317115542564224,
    0.485540523670331,
    0.5179098919150197
], dtype=float)

# Referencias payload (SMAD) y densidad media del satélite
m1_pay, D1 = 240.0, 0.40   # Thematic
m2_pay, D2 = 100.0, 0.25   # SEOSAT PP
rho_sat = 79.0             # kg/m^3

# Densidad atmosférica (kg/m^3)
rho_atm = np.array([
    1.9159e-11,  # 300 km
    7.3280e-12, # 350 km
    2.8028e-12,  # 400 km
    1.1843e-12,  # 450 km
    5.2148e-13,  # 500 km
    2.3832e-13,  # 550 km
    1.1367e-13,  # 600 km
    5.7114e-14,  # 650 km
    3.0698e-14,  # 700 km
    1.7900e-14,  # 750 km
    1.1358e-14,  # 800 km
], dtype=float)

# Chequeos para que no pete nunca por longitudes
assert len(H_km) == len(D_m), "H_km y D_m deben tener la misma longitud"
assert len(rho_atm) == len(H_km), "rho_atm y H_km deben tener la misma longitud"

# Constantes orbitales y de misión
mu = 3.986004418e14        # m^3/s^2
Re = 6378137.0             # m
Cd = 3.0                   # típico (3 conservador)
Isp = 230.0                # s
years = 5.0
T_mission = years * 365.25 * 86400.0  # s
eps_h = 0.005              # 0.5% margen de caída


# -------------------------
# 2) PAYLOAD (m ∝ Dp^3)
# -------------------------
m_pay_1 = m1_pay * (D_m / D1)**3
m_pay_2 = m2_pay * (D_m / D2)**3
m_payload = 0.5 * (m_pay_1 + m_pay_2)  # media aritmética


# -------------------------
# 3) MASA DRY SATÉLITE (≈4×payload) + factor 1.5
# -------------------------
m_sat_dry = 4.0 * m_payload * 1.5   # payload 25% y 2 telescopios (*1.5)


# -------------------------
# 4) DIMENSIONAMIENTO (V=m/rho, cubo y 2:1:1)
# -------------------------
V_sat = m_sat_dry / rho_sat

L_cube = V_sat ** (1/3)
A_cube = L_cube ** 2

L_211 = (V_sat / 2.0) ** (1/3)
dims_211 = np.column_stack((2 * L_211, L_211, L_211))
A_211_min = L_211 ** 2


# -------------------------
# 5) FUNCIONES (g(h), Hohmann, Tsiolkovsky)
# -------------------------
def g_at_h(h_m: float) -> float:
    r = Re + h_m
    return mu / (r * r)

def dv_hohmann(ri: float, rf: float) -> float:
    dv1 = np.sqrt(mu / ri) * (np.sqrt(2 * rf / (ri + rf)) - 1.0)
    dv2 = np.sqrt(mu / rf) * (1.0 - np.sqrt(2 * ri / (ri + rf)))
    return abs(dv1) + abs(dv2)  # aseguramos ΔV positivo

def prop_mass_from_dry(deltaV: float, Isp_s: float, g_eff: float, m_dry: float) -> float:
    # Tsiolkovsky cuando conocemos m_dry y queremos m_prop:
    # ΔV = Isp*g*ln((m_dry+m_prop)/m_dry) => m_prop = m_dry*(exp(ΔV/(Isp*g))-1)
    return m_dry * (np.exp(deltaV / (Isp_s * g_eff)) - 1.0)


# -------------------------
# 6) PROPULSANTE POR DRAG
# -------------------------
m_prop_cube = np.zeros_like(H_km, dtype=float)
m_prop_211  = np.zeros_like(H_km, dtype=float)

N_boost_cube = np.zeros_like(H_km, dtype=float)
N_boost_211  = np.zeros_like(H_km, dtype=float)

dv_tot_cube = np.zeros_like(H_km, dtype=float)
dv_tot_211  = np.zeros_like(H_km, dtype=float)

for i, h_km in enumerate(H_km):
    h = h_km * 1000.0
    a = Re + h
    rho = rho_atm[i]

    dh = eps_h * h
    m_dry = m_sat_dry[i]

    # Coeficiente balístico B = m/(Cd*A)
    B_cube = m_dry / (Cd * A_cube[i])
    B_211  = m_dry / (Cd * A_211_min[i])

    # da/dt por drag (modelo simplificado)
    da_dt_cube = -(rho / B_cube) * np.sqrt(mu * a)
    da_dt_211  = -(rho / B_211 ) * np.sqrt(mu * a)

    # Tiempo para caer dh
    dt_cube = dh / abs(da_dt_cube)
    dt_211  = dh / abs(da_dt_211)

    N_cube = T_mission / dt_cube
    N_211  = T_mission / dt_211

    # ΔV por reboost (Hohmann) desde h-dh a h
    ri = Re + (h - dh)
    rf = Re + h
    dv_rb = dv_hohmann(ri, rf)

    dv_total_cube = N_cube * dv_rb
    dv_total_211  = N_211  * dv_rb

    g_eff = g_at_h(h)

    # m_prop desde m_dry
    m_prop_cube[i] = prop_mass_from_dry(dv_total_cube, Isp, g_eff, m_dry)
    m_prop_211[i]  = prop_mass_from_dry(dv_total_211,  Isp, g_eff, m_dry)

    N_boost_cube[i] = N_cube
    N_boost_211[i]  = N_211
    dv_tot_cube[i] = dv_total_cube
    dv_tot_211[i]  = dv_total_211

m_wet_cube = m_sat_dry + m_prop_cube
m_wet_211  = m_sat_dry + m_prop_211


# -------------------------
# 7) PRINTS
# -------------------------
print("=== Supuestos principales ===")
print(f"Vida útil = {years:.1f} años | Cd = {Cd:.2f} | Isp = {Isp:.0f} s | eps_h = {eps_h*100:.2f}%")
print(f"rho_sat = {rho_sat:.1f} kg/m^3 (dimensionamiento)")

print("\n=== Resultados por altura ===")
for i in range(len(H_km)):
    h_m = H_km[i] * 1000.0
    print(f"\nAltura = {H_km[i]:.0f} km | Dp = {D_m[i]:.3f} m | rho_atm = {rho_atm[i]:.3e} kg/m^3 | g(h) = {g_at_h(h_m):.4f} m/s^2")
    print(f"  m_payload(Thematic) = {m_pay_1[i]:.2f} kg | m_payload(SEOSAT) = {m_pay_2[i]:.2f} kg | media = {m_payload[i]:.2f} kg")
    print(f"  m_sat_dry = {m_sat_dry[i]:.2f} kg | V_sat = {V_sat[i]:.3f} m^3")
    print(f"  [CUBO]   L = {L_cube[i]:.3f} m | A = {A_cube[i]:.3f} m^2 | N_boost ≈ {N_boost_cube[i]:.1f} | dv_tot ≈ {dv_tot_cube[i]:.2f} m/s | m_prop = {m_prop_cube[i]:.2f} kg | m_wet = {m_wet_cube[i]:.2f} kg")
    print(f"  [2:1:1] dims = {dims_211[i,0]:.3f} x {dims_211[i,1]:.3f} x {dims_211[i,2]:.3f} m | A(min) = {A_211_min[i]:.3f} m^2 | N_boost ≈ {N_boost_211[i]:.1f} | dv_tot ≈ {dv_tot_211[i]:.2f} m/s | m_prop = {m_prop_211[i]:.2f} kg | m_wet = {m_wet_211[i]:.2f} kg")


# -------------------------
# 8) GRÁFICAS
# -------------------------
plt.figure()
plt.plot(H_km, m_sat_dry, label="m_sat_dry")
plt.plot(H_km, m_wet_cube, label="m_wet (cubo)")
plt.plot(H_km, m_wet_211, label="m_wet (2:1:1, A min)")
plt.xlabel("Altura (km)")
plt.ylabel("Masa (kg)")
plt.grid(True)
plt.legend()
plt.show()

plt.figure()
plt.plot(H_km, m_prop_cube, label="m_prop (cubo)")
plt.plot(H_km, m_prop_211, label="m_prop (2:1:1, A min)")
plt.xlabel("Altura (km)")
plt.ylabel("Masa propulsante (kg)")
plt.grid(True)
plt.legend()
plt.show()

plt.figure()
plt.plot(H_km, dv_tot_cube, label="ΔV total (cubo)")
plt.plot(H_km, dv_tot_211, label="ΔV total (2:1:1, A min)")
plt.xlabel("Altura (km)")
plt.ylabel("ΔV total (m/s)")
plt.grid(True)
plt.legend()
plt.show()

# ======================================================================
# (9) EXTRA: introducir (H, D) y sacar LOS MISMOS OUTPUTS que el barrido
# ======================================================================

def rho_atm_log_interp(H_query_km: float) -> float:
    """
    Interpolación log-lineal de rho_atm en función de H_km.
    Si H_query_km está fuera del rango, se clampa a los extremos.
    """
    Hq = float(H_query_km)

    if Hq <= float(H_km.min()):
        return float(rho_atm[0])
    if Hq >= float(H_km.max()):
        return float(rho_atm[-1])

    j = int(np.searchsorted(H_km, Hq))  # H_km[j-1] < Hq <= H_km[j]
    H1, H2 = float(H_km[j-1]), float(H_km[j])
    r1, r2 = float(rho_atm[j-1]), float(rho_atm[j])

    t = (Hq - H1) / (H2 - H1)
    return float(np.exp(np.log(r1) + t * (np.log(r2) - np.log(r1))))

print("\n" + "="*70)
print("EXTRA: CÁLCULO PARA UNA ALTURA Y DIÁMETRO INTRODUCIDOS")
print("(mismos modelos y prints que en el barrido)")

H_in_km = float(input("Introduce altura H (km): "))
D_in_m  = float(input("Introduce diámetro D (m): "))

# 1) rho_atm para esa altura (si no coincide con los nodos, interpolamos)
rho_in = rho_atm_log_interp(H_in_km)

# 2) PAYLOAD (m ∝ Dp^3) con TU diámetro
m_pay1_in = m1_pay * (D_in_m / D1)**3
m_pay2_in = m2_pay * (D_in_m / D2)**3
m_payload_in = 0.5 * (m_pay1_in + m_pay2_in)

# 3) MASA DRY (igual que tu código)
m_sat_dry_in = 4.0 * m_payload_in * 1.5

# 4) DIMENSIONAMIENTO (igual que tu código)
V_sat_in = m_sat_dry_in / rho_sat

L_cube_in = V_sat_in ** (1/3)
A_cube_in = L_cube_in ** 2

L_211_in = (V_sat_in / 2.0) ** (1/3)
dims_211_in = (2 * L_211_in, L_211_in, L_211_in)
A_211_min_in = L_211_in ** 2

# 5) PROPULSANTE POR DRAG (mismo modelo que el bucle)
h_in_m = H_in_km * 1000.0
a_in = Re + h_in_m
dh_in = eps_h * h_in_m
m_dry_in = m_sat_dry_in

B_cube_in = m_dry_in / (Cd * A_cube_in)
B_211_in  = m_dry_in / (Cd * A_211_min_in)

da_dt_cube_in = -(rho_in / B_cube_in) * np.sqrt(mu * a_in)
da_dt_211_in  = -(rho_in / B_211_in ) * np.sqrt(mu * a_in)

dt_cube_in = dh_in / abs(da_dt_cube_in)
dt_211_in  = dh_in / abs(da_dt_211_in)

N_cube_in = T_mission / dt_cube_in
N_211_in  = T_mission / dt_211_in

ri_in = Re + (h_in_m - dh_in)
rf_in = Re + h_in_m
dv_rb_in = dv_hohmann(ri_in, rf_in)

dv_total_cube_in = N_cube_in * dv_rb_in
dv_total_211_in  = N_211_in  * dv_rb_in

g_eff_in = g_at_h(h_in_m)

m_prop_cube_in = prop_mass_from_dry(dv_total_cube_in, Isp, g_eff_in, m_dry_in)
m_prop_211_in  = prop_mass_from_dry(dv_total_211_in,  Isp, g_eff_in, m_dry_in)

m_wet_cube_in = m_dry_in + m_prop_cube_in
m_wet_211_in  = m_dry_in + m_prop_211_in

# 6) PRINTS (mismo estilo que tu bucle)
print("\n=== Resultado EXTRA (una sola combinación) ===")
print(f"\nAltura = {H_in_km:.0f} km | Dp = {D_in_m:.3f} m | rho_atm = {rho_in:.3e} kg/m^3 | g(h) = {g_at_h(h_in_m):.4f} m/s^2")
print(f"  m_payload(Thematic) = {m_pay1_in:.2f} kg | m_payload(SEOSAT) = {m_pay2_in:.2f} kg | media = {m_payload_in:.2f} kg")
print(f"  m_sat_dry = {m_sat_dry_in:.2f} kg | V_sat = {V_sat_in:.3f} m^3")
print(f"  [CUBO]   L = {L_cube_in:.3f} m | A = {A_cube_in:.3f} m^2 | N_boost ≈ {N_cube_in:.1f} | dv_tot ≈ {dv_total_cube_in:.2f} m/s | m_prop = {m_prop_cube_in:.2f} kg | m_wet = {m_wet_cube_in:.2f} kg")
print(f"  [2:1:1] dims = {dims_211_in[0]:.3f} x {dims_211_in[1]:.3f} x {dims_211_in[2]:.3f} m | A(min) = {A_211_min_in:.3f} m^2 | N_boost ≈ {N_211_in:.1f} | dv_tot ≈ {dv_total_211_in:.2f} m/s | m_prop = {m_prop_211_in:.2f} kg | m_wet = {m_wet_211_in:.2f} kg")