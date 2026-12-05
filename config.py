import torch

SEEDS = [0, 42, 123]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

STATE_DIM = 3
COND_DIM = 3

N_PAIRS = 6
LATENT_DIM = 2 * N_PAIRS

HIDDEN = 96
GRU_HIDDEN = 96

N_AUX = 8
DT = 0.1
N_STEPS = 120
EPS = 1.0
DELTA = 0.5

N_TRAIN = 1000
N_VAL = 150
N_TEST = 100
N_TEST_UNSEEN = 100

PARAM_RANGES = {
    "g": (0.5, 1.5),
    "kappa": (0.05, 0.50),
    "omega": (0.5, 1.5),
}

UNSEEN_RANGES = {
    "g": (1.6, 2.0),
    "kappa": (0.02, 0.04),
    "omega": (1.6, 2.0),
}

OBSERVE_EVERY = 2

BATCH_SIZE = 32

EPOCHS = 600

LR = 1.5e-3
WEIGHT_DECAY = 1e-5

PATIENCE = 50

PHYS_WEIGHT = 0.03
SMOOTH_WEIGHT = 0.003

LONG_HORIZON_WEIGHT = 0.90

POLE_REG_WEIGHT = 0.002

TRAIN_MODELS = [
    "hybrid",
    "markov",
    "gru",
    "transformer",
    "fcn",
]

EXTRAP_FRACTION = 0.5

INTERNAL_DT = 0.05
