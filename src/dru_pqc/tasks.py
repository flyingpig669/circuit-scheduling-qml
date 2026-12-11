"""Non-Image Interdisciplinary Benchmark Suite for Standard DRU-PQC.

Zero image classification datasets. 100% deterministic and offline-reproducible:
  1. fourier_1d (alpha in {0.0, 1.0, 2.0}): Multi-frequency 1D regression (exact FFT tracking)
  2. mackey_glass: Chaotic nonlinear time-series forecasting (tau=17, d=6, chronological split)
  3. burgers_pde: 1D viscous Burgers PDE shock-front field regression (d=2)
  4. cluster_ising: 1D Quantum Many-Body Cluster-Ising ground-state entanglement regression (ED, L=6, d=6)
  5. hypersphere_8d: High-dimensional nonlinear concentric 4-shell classification (d=8, Perez-Salinas/Topel style)
  6. breast_cancer_8d: Real-world clinical tabular classification (top 8 PCA features, d=8, binary)
"""
import numpy as np
from scipy.linalg import eigh
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def make_fourier_1d(alpha: float = 0.0, max_freq: int = 12, n_train: int = 128, n_test: int = 128, seed: int = 42):
    rng = np.random.default_rng(seed)
    freqs = np.arange(1, max_freq + 1, dtype=np.float64)
    amps = freqs ** (-alpha)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=max_freq)

    def eval_f(x):
        return np.sum(amps[None, :] * np.cos(x[:, None] * freqs[None, :] + phases[None, :]), axis=-1)

    x_grid = np.linspace(0.0, 2.0 * np.pi, n_train + n_test, endpoint=False)
    y_grid = eval_f(x_grid)
    scale = 0.8 / max(np.max(np.abs(y_grid)), 1e-8)
    y_grid = (y_grid * scale).astype(np.float32)

    x_tr = x_grid[0::2, None].astype(np.float32)
    y_tr = y_grid[0::2]
    x_te = x_grid[1::2, None].astype(np.float32)
    y_te = y_grid[1::2]
    return {
        "name": f"fourier_1d_a{alpha}",
        "task_type": "regression",
        "d_in": 1,
        "x_train": x_tr, "y_train": y_tr,
        "x_test": x_te, "y_test": y_te,
        "x_full_grid": x_grid[:, None].astype(np.float32),
        "y_full_grid": y_grid,
        "meta": {"alpha": alpha, "max_freq": max_freq},
    }


def make_mackey_glass(tau: int = 17, d_in: int = 6, stride: int = 2, horizon: int = 10, n_train: int = 600, n_test: int = 300):
    beta, gamma, n_pow = 0.2, 0.1, 10
    dt = 0.1
    sub = int(round(1.0 / dt))
    delay_steps = tau * sub
    burn = 1000 * sub
    total_units = 1000 + n_train + n_test + d_in * stride + horizon + 50
    total_steps = total_units * sub

    x = np.zeros(total_steps, dtype=np.float64)
    x[: delay_steps + 1] = 1.2
    for t in range(delay_steps, total_steps - 1):
        xt = x[t]
        xtau = x[t - delay_steps]
        dx = beta * xtau / (1.0 + xtau ** n_pow) - gamma * xt
        x[t + 1] = xt + dt * dx

    series = x[burn::sub]
    need = n_train + n_test + (d_in - 1) * stride + horizon
    series = series[:need]
    mu = series[: n_train + (d_in - 1) * stride].mean()
    sd = series[: n_train + (d_in - 1) * stride].std() + 1e-8
    s_norm = (series - mu) / sd

    X, Y = [], []
    start = (d_in - 1) * stride
    for idx in range(start, start + n_train + n_test):
        feat = [s_norm[idx - k * stride] for k in range(d_in)]
        X.append(feat)
        Y.append(s_norm[idx + horizon])
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    X = (np.pi * np.tanh(X / 2.0)).astype(np.float32)
    y_max = max(float(np.max(np.abs(Y[:n_train]))), 1e-6)
    Y = np.clip(0.75 * Y / y_max, -0.95, 0.95).astype(np.float32)

    return {
        "name": "mackey_glass",
        "task_type": "regression",
        "d_in": d_in,
        "x_train": X[:n_train], "y_train": Y[:n_train],
        "x_test": X[n_train : n_train + n_test], "y_test": Y[n_train : n_train + n_test],
        "meta": {"tau": tau, "horizon": horizon, "stride": stride},
    }


def make_burgers_pde(nu: float = 0.03, nx: int = 64, nt: int = 200, n_train: int = 512, n_test: int = 512, seed: int = 42):
    x = np.linspace(-1.0, 1.0, nx, endpoint=False)
    dx = 2.0 / nx
    dt = 1.0 / nt
    sub = 20
    dt_sub = dt / sub
    u = -np.sin(np.pi * x)
    sol = np.zeros((nt + 1, nx), dtype=np.float64)
    sol[0] = u
    for k in range(1, nt + 1):
        for _ in range(sub):
            ux = (np.roll(u, -1) - np.roll(u, 1)) / (2.0 * dx)
            uxx = (np.roll(u, -1) - 2.0 * u + np.roll(u, 1)) / (dx * dx)
            u = u + dt_sub * (-u * ux + nu * uxx)
        sol[k] = u

    t_grid = np.linspace(0.0, 1.0, nt + 1)
    TT, XX = np.meshgrid(t_grid, x, indexing="ij")
    pts = np.stack([XX.ravel() * np.pi, (2.0 * TT.ravel() - 1.0) * np.pi], axis=-1).astype(np.float32)
    vals = (0.8 * sol.ravel()).astype(np.float32)

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(vals), size=n_train + n_test, replace=False)
    return {
        "name": "burgers_pde",
        "task_type": "regression",
        "d_in": 2,
        "x_train": pts[idx[:n_train]], "y_train": vals[idx[:n_train]],
        "x_test": pts[idx[n_train:]], "y_test": vals[idx[n_train:]],
        "meta": {"nu": nu},
    }


def make_cluster_ising(L: int = 6, n_samples: int = 480, seed: int = 42):
    I2 = np.eye(2, dtype=np.float64)
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)

    def kron_ops(op_map):
        res = np.array([[1.0]], dtype=np.float64)
        for q in range(L):
            res = np.kron(res, op_map.get(q, I2))
        return res

    H_zz = sum(kron_ops({i: Z, (i + 1) % L: Z}) for i in range(L))
    H_x = sum(kron_ops({i: X}) for i in range(L))
    H_zxz = sum(kron_ops({(i - 1) % L: Z, i: X, (i + 1) % L: Z}) for i in range(L))
    O_z2 = sum(kron_ops({i: Z, (i + 2) % L: Z}) for i in range(L)) / L
    O_xx = sum(kron_ops({i: X, (i + 1) % L: X}) for i in range(L)) / L
    O_z3 = sum(kron_ops({i: Z, (i + 3) % L: Z}) for i in range(L)) / L

    rng = np.random.default_rng(seed)
    h1s = rng.uniform(0.0, 2.2, size=n_samples)
    h2s = rng.uniform(-1.5, 1.5, size=n_samples)

    feats, entropies = [], []
    for h1, h2 in zip(h1s, h2s):
        H = -H_zz - h1 * H_x - h2 * H_zxz
        _, evecs = eigh(H, subset_by_index=[0, 0])
        psi = evecs[:, 0]
        feats.append([
            float(psi @ (H_x / L) @ psi),
            float(psi @ (H_zz / L) @ psi),
            float(psi @ (H_zxz / L) @ psi),
            float(psi @ O_z2 @ psi),
            float(psi @ O_xx @ psi),
            float(psi @ O_z3 @ psi),
        ])
        mat = psi.reshape(1 << (L // 2), 1 << (L // 2))
        svals = np.linalg.svd(mat, compute_uv=False)
        p = np.maximum(svals ** 2, 1e-15)
        entropies.append(float(-np.sum(p * np.log2(p))))

    X_raw = np.asarray(feats, dtype=np.float64)
    y_raw = np.asarray(entropies, dtype=np.float64)
    X_tr, X_te, y_tr, y_te = train_test_split(X_raw, y_raw, test_size=0.33, random_state=seed)
    scaler = StandardScaler().fit(X_tr)
    X_tr = (np.pi * np.tanh(scaler.transform(X_tr) / 2.0)).astype(np.float32)
    X_te = (np.pi * np.tanh(scaler.transform(X_te) / 2.0)).astype(np.float32)
    y_lo, y_hi = float(y_tr.min()), float(y_tr.max())
    y_tr = (1.6 * (y_tr - y_lo) / max(y_hi - y_lo, 1e-8) - 0.8).astype(np.float32)
    y_te = (1.6 * (y_te - y_lo) / max(y_hi - y_lo, 1e-8) - 0.8).astype(np.float32)
    return {
        "name": "cluster_ising_svn",
        "task_type": "regression",
        "d_in": 6,
        "x_train": X_tr, "y_train": y_tr,
        "x_test": X_te, "y_test": y_te,
        "meta": {"L": L},
    }


def make_hypersphere_8d(d_in: int = 8, n_train: int = 600, n_test: int = 400, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_tot = n_train + n_test
    X = rng.normal(0.0, 1.0, size=(n_tot, d_in))
    r = np.linalg.norm(X, axis=-1)
    q1, q2, q3 = np.quantile(r, [0.25, 0.50, 0.75])
    y = (((r < q1) | ((r >= q2) & (r < q3))).astype(np.float32) * 2.0 - 1.0)
    X = (np.pi * np.tanh(X / 2.0)).astype(np.float32)
    return {
        "name": "hypersphere_8d",
        "task_type": "binary",
        "d_in": d_in,
        "x_train": X[:n_train], "y_train": y[:n_train],
        "x_test": X[n_train:], "y_test": y[n_train:],
        "meta": {"shells": 4},
    }


def make_breast_cancer_8d(seed: int = 42):
    data = load_breast_cancer()
    X_tr, X_te, y_tr, y_te = train_test_split(
        data.data, data.target, test_size=0.30, random_state=seed, stratify=data.target
    )
    scaler = StandardScaler().fit(X_tr)
    pca = PCA(n_components=8, random_state=seed).fit(scaler.transform(X_tr))
    X_tr = (np.pi * np.tanh(pca.transform(scaler.transform(X_tr)) / 2.5)).astype(np.float32)
    X_te = (np.pi * np.tanh(pca.transform(scaler.transform(X_te)) / 2.5)).astype(np.float32)
    y_tr = (y_tr.astype(np.float32) * 2.0 - 1.0)
    y_te = (y_te.astype(np.float32) * 2.0 - 1.0)
    return {
        "name": "breast_cancer_8d",
        "task_type": "binary",
        "d_in": 8,
        "x_train": X_tr, "y_train": y_tr,
        "x_test": X_te, "y_test": y_te,
        "meta": {"source": "sklearn.breast_cancer"},
    }
