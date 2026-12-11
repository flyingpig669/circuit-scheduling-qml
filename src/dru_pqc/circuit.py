"""Hardware-Efficient Standard Data Re-uploading PQC in JAX (O(n * 2^n) tensor statevector).

100% standard textbook architecture (Perez-Salinas 2020 local DRU + Schuld 2021 / Cerezo 2021
brick-wall or ring entangling variational blocks). Zero proprietary/image-classification code.

Conserved resources across all schedules with sum(u_m)=R, sum(b_m)=B:
  - n qubits
  - R purely local data re-uploading layers:  R_Z(phi_1) R_Y(phi_0) R_X(w * x_{j mod d})
  - B entangling variational blocks:          Brick-wall CZ (or Ring CZ / Ring CNOT) o R_Z R_Y R_X
  - Total params: 2*n*R (encoding local angles) + 3*n*B (variational entangling angles)
  - Total 2-qubit gates: identical across all schedules
  - Theoretical Fourier support Omega: strictly identical across all schedules
"""
from typing import List, Tuple
import jax
import jax.numpy as jnp

jax.config.update("jax_default_matmul_precision", "highest")


def _rx(theta):
    c = jnp.cos(0.5 * theta)
    s = -1j * jnp.sin(0.5 * theta)
    return jnp.stack([jnp.stack([c, s], axis=-1), jnp.stack([s, c], axis=-1)], axis=-2)


def _ry(theta):
    c = jnp.cos(0.5 * theta)
    s = jnp.sin(0.5 * theta)
    return jnp.stack([jnp.stack([c, -s], axis=-1), jnp.stack([s, c], axis=-1)], axis=-2)


def _rz(theta):
    e_m = jnp.exp(-0.5j * theta)
    e_p = jnp.exp(0.5j * theta)
    z = jnp.zeros_like(e_m)
    return jnp.stack([jnp.stack([e_m, z], axis=-1), jnp.stack([z, e_p], axis=-1)], axis=-2)


def _apply_1q_all(state, gates):
    """Apply per-qubit 2x2 unitary `gates` of shape (..., n, 2, 2) to state (..., 2^n)."""
    n = gates.shape[-3]
    lead = state.shape[:-1]
    flat = state
    for q in range(n):
        left = 1 << q
        right = 1 << (n - 1 - q)
        g = gates[..., q, :, :]
        view = flat.reshape(lead + (left, 2, right))
        flat = jnp.einsum("...ij,...ljr->...lir", g, view).reshape(lead + (1 << n,))
    return flat


def _cz_phase_vector(n: int, pairs: List[Tuple[int, int]]) -> jnp.ndarray:
    idx = jnp.arange(1 << n, dtype=jnp.int32)
    parity = jnp.zeros(1 << n, dtype=jnp.int32)
    for a, b in pairs:
        bit_a = (idx >> (n - 1 - a)) & 1
        bit_b = (idx >> (n - 1 - b)) & 1
        parity = parity ^ (bit_a & bit_b)
    return jnp.where(parity == 1, -1.0, 1.0).astype(jnp.complex64)


def _cnot_permutation(n: int, pairs: List[Tuple[int, int]]) -> jnp.ndarray:
    idx = jnp.arange(1 << n, dtype=jnp.int32)
    perm = idx
    for ctrl, tgt in reversed(pairs):
        c_shift = n - 1 - ctrl
        t_shift = n - 1 - tgt
        ctrl_bit = (perm >> c_shift) & 1
        perm = perm ^ (ctrl_bit << t_shift)
    return perm


class StandardDRUPQC:
    def __init__(
        self,
        n_qubits: int,
        schedule: List[Tuple[int, int]],
        entangler: str = "brickwall_cz",
        input_scale: float = 1.0,
    ):
        self.n_qubits = int(n_qubits)
        self.schedule = list(schedule)
        self.R = sum(u for u, _ in schedule)
        self.B = sum(b for _, b in schedule)
        self.entangler = entangler
        self.input_scale = float(input_scale)

        self.cz_phases = []
        self.cnot_perms = []
        for k in range(self.B):
            if entangler == "brickwall_cz":
                if self.n_qubits == 2:
                    pairs = [(0, 1)]
                elif k % 2 == 0:
                    pairs = [(q, q + 1) for q in range(0, self.n_qubits - 1, 2)]
                else:
                    pairs = [(q, (q + 1) % self.n_qubits) for q in range(1, self.n_qubits, 2)]
                self.cz_phases.append(_cz_phase_vector(self.n_qubits, pairs))
            elif entangler == "ring_cz":
                pairs = [(q, (q + 1) % self.n_qubits) for q in range(self.n_qubits)]
                self.cz_phases.append(_cz_phase_vector(self.n_qubits, pairs))
            elif entangler == "ring_cnot":
                stride = (k % max(1, self.n_qubits - 1)) + 1
                pairs = [(q, (q + stride) % self.n_qubits) for q in range(self.n_qubits)]
                self.cnot_perms.append(_cnot_permutation(self.n_qubits, pairs))
            else:
                raise ValueError(f"Unknown entangler: {entangler}")

        if self.cz_phases:
            self.cz_phases = jnp.stack(self.cz_phases, axis=0)
        if self.cnot_perms:
            self.cnot_perms = jnp.stack(self.cnot_perms, axis=0)

        idx = jnp.arange(1 << self.n_qubits, dtype=jnp.int32)
        z_list = []
        for q in range(self.n_qubits):
            bit = (idx >> (self.n_qubits - 1 - q)) & 1
            z_list.append(jnp.where(bit == 0, 1.0, -1.0).astype(jnp.float32))
        self.z_diag = jnp.stack(z_list, axis=0)
        self.z_global_diag = jnp.prod(self.z_diag, axis=0)

    def init_params(self, key, init_scale: float = 1.0):
        k1, k2 = jax.random.split(key)
        lim = jnp.pi * init_scale
        return {
            "enc_angles": jax.random.uniform(k1, (self.R, self.n_qubits, 2), minval=-lim, maxval=lim),
            "var_angles": jax.random.uniform(k2, (self.B, self.n_qubits, 3), minval=-lim, maxval=lim),
        }

    def n_params(self) -> int:
        return int(self.R * self.n_qubits * 2 + self.B * self.n_qubits * 3)

    def _tile_input(self, x):
        if x.ndim == 1:
            x = x[:, None]
        d = x.shape[-1]
        idx = jnp.arange(self.n_qubits) % d
        return x[..., idx] * self.input_scale

    def statevector_batch(self, params, x):
        x_q = self._tile_input(x)
        bsz = x_q.shape[0]
        state = jnp.zeros((bsz, 1 << self.n_qubits), dtype=jnp.complex64).at[:, 0].set(1.0 + 0.0j)

        enc_angles = params["enc_angles"]
        var_angles = params["var_angles"]
        rx_x = _rx(x_q)

        def apply_u(st, u_idx):
            ry = _ry(enc_angles[u_idx, :, 0])
            rz = _rz(enc_angles[u_idx, :, 1])
            local_rot = jnp.einsum("nij,njk->nik", rz, ry)
            g = jnp.einsum("nij,bnjk->bnik", local_rot, rx_x)
            return _apply_1q_all(st, g)

        def apply_b(st, b_idx):
            if self.entangler in ("brickwall_cz", "ring_cz"):
                st = st * self.cz_phases[b_idx][None, :]
            else:
                st = st[:, self.cnot_perms[b_idx]]
            rx = _rx(var_angles[b_idx, :, 0])
            ry = _ry(var_angles[b_idx, :, 1])
            rz = _rz(var_angles[b_idx, :, 2])
            g = jnp.einsum("nij,njk,nkl->nil", rz, ry, rx)
            g_b = jnp.broadcast_to(g[None, ...], (bsz, self.n_qubits, 2, 2))
            return _apply_1q_all(st, g_b)

        u_off, b_off = 0, 0
        for u_cnt, b_cnt in self.schedule:
            for du in range(u_cnt):
                state = apply_u(state, u_off + du)
            for db in range(b_cnt):
                state = apply_b(state, b_off + db)
            u_off += u_cnt
            b_off += b_cnt
        return state

    def local_z_expvals(self, params, x):
        psi = self.statevector_batch(params, x)
        probs = jnp.real(psi * jnp.conj(psi))
        return probs @ self.z_diag.T

    def readout(self, params, x, mode: str = "z0"):
        psi = self.statevector_batch(params, x)
        probs = jnp.real(psi * jnp.conj(psi))
        if mode == "z0":
            return probs @ self.z_diag[0]
        elif mode == "z_mean":
            return jnp.mean(probs @ self.z_diag.T, axis=-1)
        elif mode == "z_all":
            return probs @ self.z_diag.T
        elif mode == "z_global":
            return probs @ self.z_global_diag
        else:
            raise ValueError(f"Unknown readout mode: {mode}")


def apply_circuit_batch(model: StandardDRUPQC, params, x):
    return model.statevector_batch(params, x)


def local_z_expvals(model: StandardDRUPQC, params, x):
    return model.local_z_expvals(params, x)


def global_z_expval(model: StandardDRUPQC, params, x):
    return model.readout(params, x, mode="z_global")
