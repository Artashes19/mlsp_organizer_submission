MIN_DISTANCE_M = 0.125
INITIAL_PIXEL_SIZE_M = 0.25
TARGET_SIZE = 256
OUT_NORM = 160.0

INPUT_REFLECTANCE_CHANNEL = 0
INPUT_TRANSMITTANCE_CHANNEL = 1
INPUT_DISTANCE_CHANNEL = 2

CHANNEL_ORDER = [
    "reflectance",
    "transmittance",
    "distance",
    "antenna_gain",
    "freq_sin_1",
    "freq_cos_1",
    "freq_sin_2",
    "freq_cos_2",
    "mask",
    "floor_plan",
    "sparse",
]

NUM_CHANNELS = len(CHANNEL_ORDER)

NORMALIZATION_STATS = {
    "r": {"mean_nz": 3.236292362213135, "std_nz": 2.8495296239852905},
    "t": {"mean_nz": 5.5926265716552735, "std_nz": 5.444438934326172},
    "d": {"log_mean": 3.5391982793807983, "log_std": 0.7967258393764496},
    "s": {"mean_nz": 110.1460952758789, "std_nz": 42.0374641418457},
    "g": {"mean_nz": -20.010560989379883, "std_nz": 10.754088401794434},
}
