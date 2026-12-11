"""Where things are in Ames.

Coordinates are hand-set approximations (good to a few hundred metres). They are
meant to give sensible relative distances, not survey accuracy.
"""
import numpy as np

# neighbourhood: (lat, lon, spread in km)
NEIGHBORHOOD_CENTER = {
    "Blmngtn": (42.0625, -93.6400, 0.25), "Blueste": (42.0095, -93.6460, 0.15),
    "BrDale": (42.0530, -93.6285, 0.15), "BrkSide": (42.0285, -93.6285, 0.30),
    "ClearCr": (42.0360, -93.6720, 0.45), "CollgCr": (42.0215, -93.6880, 0.50),
    "Crawfor": (42.0165, -93.6460, 0.45), "Edwards": (42.0225, -93.6690, 0.50),
    "Gilbert": (42.0600, -93.6370, 0.50), "IDOTRR": (42.0205, -93.6180, 0.35),
    "MeadowV": (41.9920, -93.6030, 0.20), "Mitchel": (41.9905, -93.6080, 0.50),
    "NAmes": (42.0460, -93.6150, 0.60), "NoRidge": (42.0490, -93.6550, 0.35),
    "NPkVill": (42.0500, -93.6260, 0.15), "NridgHt": (42.0600, -93.6560, 0.40),
    "NWAmes": (42.0500, -93.6330, 0.45), "OldTown": (42.0300, -93.6140, 0.45),
    "SWISU": (42.0185, -93.6530, 0.25), "Sawyer": (42.0335, -93.6760, 0.40),
    "SawyerW": (42.0330, -93.6880, 0.45), "Somerst": (42.0525, -93.6445, 0.35),
    "StoneBr": (42.0610, -93.6330, 0.25), "Timber": (41.9990, -93.6500, 0.50),
    "Veenker": (42.0415, -93.6510, 0.20),
}

AMENITIES = {
    "school": [(42.0447, -93.6299), (42.0120, -93.6800), (42.0498, -93.6140),
               (42.0380, -93.6190), (42.0175, -93.6610), (42.0335, -93.6790),
               (42.0010, -93.6115)],
    "hospital": [(42.0316, -93.6115)],
    "university": [(42.0266, -93.6465)],
    "downtown": [(42.0251, -93.6135)],
    "park": [(42.0285, -93.6230), (42.0680, -93.6050), (42.0470, -93.6480),
             (42.0390, -93.6680), (42.0440, -93.6170), (42.0410, -93.6020),
             (42.0190, -93.6900), (42.0030, -93.6200)],
}

# bus corridors as polylines; a stop is placed roughly every 400 m
BUS_ROUTES = [
    [(42.0232, -93.7000), (42.0232, -93.6680), (42.0235, -93.6510), (42.0251, -93.6135)],
    [(42.0251, -93.6135), (42.0316, -93.6115), (42.0488, -93.6185), (42.0600, -93.6370)],
    [(42.0266, -93.6465), (42.0400, -93.6480), (42.0525, -93.6445)],
    [(42.0232, -93.6680), (42.0335, -93.6760), (42.0335, -93.6880)],
    [(42.0251, -93.6135), (42.0080, -93.6110), (41.9905, -93.6080)],
]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def bus_stops(spacing_km=0.4):
    stops = []
    for route in BUS_ROUTES:
        for (a_lat, a_lon), (b_lat, b_lon) in zip(route[:-1], route[1:]):
            n = max(int(haversine_km(a_lat, a_lon, b_lat, b_lon) / spacing_km), 1)
            for t in np.linspace(0, 1, n + 1):
                stops.append((a_lat + t * (b_lat - a_lat), a_lon + t * (b_lon - a_lon)))
    return stops


def nearest_km(lat, lon, points):
    lat, lon = np.asarray(lat), np.asarray(lon)
    d = np.column_stack([haversine_km(lat, lon, p[0], p[1]) for p in points])
    return d.min(axis=1)


def amenity_points():
    return {**AMENITIES, "transit": bus_stops()}
