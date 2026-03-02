import numpy as np
import pandas as pd

# -----------------------------
# Inputs
# -----------------------------
kday2rep = 45                    # N días del ciclo RGT (sin J2)
korb2rep_list = range(600, 901)  # R órbitas en el ciclo
lat_deg = 31.0                   # Jordania ~31°N

# Swath por detector + solape
swath_per_det_m = 9000.0         # 9 km por detector
overlap = 0.05                   # 5% de solape
extra_effective_m = (1 - overlap) * swath_per_det_m  # 0.95*9000

# Filtro de alturas razonables (opcional)
h_min_km = 300
h_max_km = 450

# NUEVO: ahora ordenamos por cercanía a 350 km 
h_target_km = 350

# -----------------------------
# Constantes
# -----------------------------
T_earth = 86400        # s (día solar medio, ojo no poner día sídereo aquí, estamos analizando para una SSO)
mu = 3.986e14          # m^3/s^2
R_earth = 6378e3       # m
lat = np.deg2rad(lat_deg)

# Para SSO (aquí SÍ entra J2, pero SOLO para sacar i)
J2 = 1.08263e-3
year = 365.2422 * 86400.0
Omega_dot_sun = 2*np.pi / year   # rad/s  (≈ 360°/año)

def sso_inclination_deg(a_m, e=0.0):
    """
    Devolvemos la inclinación heliosíncrona (deg) para el semieje a_m (m).
    Si no hay solución real, devolvemos None.
    """
    n = np.sqrt(mu / a_m**3)
    factor = (3/2) * J2 * (R_earth / a_m)**2 * n / (1 - e**2)**2
    cos_i = -Omega_dot_sun / factor
    if abs(cos_i) > 1:
        return None
    return float(np.degrees(np.arccos(cos_i)))

rows = []

for R in korb2rep_list:
    if (R % 15) == 0:
        continue

    # -----------------------------
    # 1) Calculamos la RGT sin J2: periodo y altura
    # -----------------------------
    T = T_earth * (kday2rep / R)  # s
    a = (mu * (T / (2*np.pi))**2)**(1/3)  # m
    h_km = (a - R_earth) / 1e3

    # -----------------------------
    # 2) Calculamos la separación entre trazas (rejilla) y Δx a la latitud
    # -----------------------------
    delta_lambda_deg = 360.0 / R
    delta_lambda_rad = np.deg2rad(delta_lambda_deg)
    delta_x_m = (R_earth * np.cos(lat)) * delta_lambda_rad

    # -----------------------------
    # 3) Calculamos los detectores mínimos con nuestra regla de solape:
    #    swath = 9000 + (Ndet-1)*0.95*9000
    # -----------------------------
    if delta_x_m <= swath_per_det_m:
        n_det_min = 1
        swath_min_m = swath_per_det_m
    else:
        m_min = int(np.ceil((delta_x_m - swath_per_det_m) / extra_effective_m))
        n_det_min = 1 + m_min
        swath_min_m = swath_per_det_m + m_min * extra_effective_m

    # -----------------------------
    # 4) Calculamos la inclinación SSO (solo inclinación; no afecta a la RGT aquí)
    # -----------------------------
    i_sso_deg = sso_inclination_deg(a_m=a, e=0.0)

    rows.append({
        "R_orbits": R,
        "h_km": h_km,
        "delta_x_km_at_lat": delta_x_m / 1e3,
        "detectors_min": n_det_min,
        "swath_min_km": swath_min_m / 1e3,
        "i_SSO_deg": i_sso_deg,
    })

df = pd.DataFrame(rows)

# -----------------------------
# Filtramos por el rango de alturas que consideramos razonable
# -----------------------------
df = df[(df["h_km"] >= h_min_km) & (df["h_km"] <= h_max_km)].copy()

# -----------------------------
# Ordenamos por cercanía a 350 km, y luego por detectores mínimos y R_orbits
# -----------------------------
df["abs_h_minus_target"] = (df["h_km"] - h_target_km).abs()

df["side_flag"] = (df["h_km"] > h_target_km).astype(int)

df["direct_dist"] = np.where(
    df["h_km"] <= h_target_km,
    h_target_km - df["h_km"],
    df["h_km"] - h_target_km
)

df = df.sort_values(["side_flag", "direct_dist", "detectors_min", "R_orbits"])

# Mostramos columnas esenciales (con inclinación)
df_show = df[["R_orbits", "h_km", "delta_x_km_at_lat", "detectors_min", "swath_min_km", "i_SSO_deg"]]

print(f"TOP 10 ({h_min_km:.0f}–{h_max_km:.0f} km) ordenado por cercanía a {h_target_km:.0f} km, luego detectores mínimos:\n")
print(df_show.head(10).to_string(index=False))

