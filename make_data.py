import numpy as np
from scipy.linalg import expm
import config as C

def sx(): return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
def sy(): return np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
def sz(): return np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
def destroy(n):
    a = np.zeros((n, n), dtype=np.complex128)
    for k in range(1, n): a[k - 1, k] = np.sqrt(k)
    return a

def liouvillian(H, collapse_ops):
    d = H.shape[0]
    I = np.eye(d, dtype=np.complex128)
    L = -1j * (np.kron(I, H) - np.kron(H.T, I))
    for Lop in collapse_ops:
        LdL = Lop.conj().T @ Lop
        L += (np.kron(Lop.conj(), Lop) - 0.5 * np.kron(I, LdL) - 0.5 * np.kron(LdL.T, I))
    return L

def partial_trace_bath(rho, ds, db):
    return np.trace(rho.reshape(ds, db, ds, db), axis1=1, axis2=3)

def bloch_from_rho(rho):
    return np.array([np.trace(rho @ sx()).real, np.trace(rho @ sy()).real, np.trace(rho @ sz()).real], dtype=np.float32)

def random_bloch(rng):
    v = rng.normal(size=3)
    v = v / (np.linalg.norm(v) + 1e-12)
    r = rng.random() ** (1.0 / 3.0)
    return (r * v).astype(np.float32)

def qubit_rho_from_bloch(r):
    I = np.eye(2, dtype=np.complex128)
    return 0.5 * (I + r[0] * sx() + r[1] * sy() + r[2] * sz())

def build_propagator(g, kappa, omega):
    ds, db = 2, C.N_AUX
    d = ds * db
    I2, Ib = np.eye(ds, dtype=np.complex128), np.eye(db, dtype=np.complex128)
    a = destroy(db)
    H = (0.5 * C.EPS * np.kron(sz(), Ib) + 0.5 * C.DELTA * np.kron(sx(), Ib) +
         omega * np.kron(I2, a.conj().T @ a) + g * np.kron(sx(), a + a.conj().T))
    collapse = [np.sqrt(kappa) * np.kron(I2, a)]
    prop = expm(liouvillian(H, collapse) * C.DT)
    return prop, d, ds, db

def generate_one(prop, d, ds, db, r0):
    states = np.zeros((C.N_STEPS, 3), dtype=np.float32)
    bath = np.zeros((db, db), dtype=np.complex128)
    bath[0, 0] = 1.0
    rho = np.kron(qubit_rho_from_bloch(r0), bath)
    vec = rho.reshape(-1, order="F")
    for t in range(C.N_STEPS):
        rho = vec.reshape((d, d), order="F")
        rho = 0.5 * (rho + rho.conj().T)
        tr = np.trace(rho)
        if np.abs(tr) > 1e-12: rho = rho / tr
        states[t] = bloch_from_rho(partial_trace_bath(rho, ds, db))
        vec = rho.reshape(-1, order="F")
        if t != C.N_STEPS - 1: vec = prop @ vec
    return states

def sample_params(ranges, rng):
    return np.array([rng.uniform(*ranges["g"]), rng.uniform(*ranges["kappa"]), rng.uniform(*ranges["omega"])], dtype=np.float32)

def generate_set(n, ranges, rng):
    states = np.zeros((n, C.N_STEPS, 3), dtype=np.float32)
    params = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        p = sample_params(ranges, rng)
        prop, d, ds, db = build_propagator(float(p[0]), float(p[1]), float(p[2]))
        states[i] = generate_one(prop, d, ds, db, random_bloch(rng))
        params[i] = p
        if (i + 1) % max(1, n // 4) == 0: print(f"  {i + 1}/{n}")
    return states, params

def main():
    rng = np.random.default_rng(0)
    print("Generating train set..."); train, train_params = generate_set(C.N_TRAIN, C.PARAM_RANGES, rng)
    print("Generating val set..."); val, val_params = generate_set(C.N_VAL, C.PARAM_RANGES, rng)
    print("Generating test set (in-distribution)..."); test, test_params = generate_set(C.N_TEST, C.PARAM_RANGES, rng)
    print("Generating test set (unseen bath)..."); test_u, test_u_params = generate_set(C.N_TEST_UNSEEN, C.UNSEEN_RANGES, rng)
    
    p_mid = np.array([1.0, 0.25, 1.0], dtype=np.float32) # Medium memory for BLP
    prop, d, ds, db = build_propagator(float(p_mid[0]), float(p_mid[1]), float(p_mid[2]))
    s1, s2 = generate_one(prop, d, ds, db, random_bloch(rng)), generate_one(prop, d, ds, db, random_bloch(rng))
    
    times = (np.arange(C.N_STEPS) * C.DT).astype(np.float32)
    np.savez_compressed("nonmarkov_data.npz",
        train=train, train_params=train_params, val=val, val_params=val_params,
        test=test, test_params=test_params, test_unseen=test_u, test_unseen_params=test_u_params,
        blp_states=np.stack([s1, s2]), blp_params=p_mid, times=times)
    print("Saved nonmarkov_data.npz")

if __name__ == "__main__": main()