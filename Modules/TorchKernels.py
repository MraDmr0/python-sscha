"""
SSCHA Fourier-space kernels implemented with PyTorch.

Same interface and conventions as fourier_gradient.jl (numpy arrays in,
numpy arrays out, 1-based itau and opposite-q indices), so that this class
can be returned by sscha.FourierBackend in place of the Julia backend.
"""
import math
import os

import numpy as np
import torch

K_TO_RY = 6.336857346553283e-06

class TorchKernels(object):
    """SSCHA Fourier kernels with PyTorch. Same interface as fourier_gradient.jl.
 
    The device is chosen once, when the object is created:
      "auto"           the GPU of the local MPI rank if CUDA is available, else CPU
      "cpu"            CPU
      "cuda"           the GPU of the local MPI rank (error if CUDA is not available)
      "cuda:N"         GPU N (error if it does not exist)
    """

    def __init__(self, device="auto"):
        device = str(device).strip().lower()

        if device == "auto":
            self.device = self._local_gpu() if torch.cuda.is_available() else torch.device("cpu")
        elif device == "cpu":
            self.device = torch.device("cpu")
        elif device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("SSCHA_TORCH_DEVICE={} but CUDA is not available".format(device))
            dev = torch.device(device)
            if dev.index is None:                       # "cuda" without index
                dev = self._local_gpu()
            elif dev.index >= torch.cuda.device_count():
                raise RuntimeError("{} does not exist ({} GPUs visible)".format(
                    device, torch.cuda.device_count()))
            self.device = dev
        else:
            raise ValueError("Unknown torch device '{}'".format(device))

    # -------------------------------------------------------------- device
    @staticmethod
    def _local_rank():
        """Rank of this process inside its node (0 without MPI)."""
        for var in ("OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID",
                    "SLURM_LOCALID", "MV2_COMM_WORLD_LOCAL_RANK"):
            if var in os.environ:
                return int(os.environ[var])
        try:
            from mpi4py import MPI
            return MPI.COMM_WORLD.Split_type(MPI.COMM_TYPE_SHARED).Get_rank()
        except Exception:
            return 0

    def _local_gpu(self):
        """One GPU per local MPI rank, round robin."""
        return torch.device("cuda", self._local_rank() % torch.cuda.device_count())

    def describe(self):
        """Used by FourierBackend.name() for the log line."""
        if self.device.type == "cuda":
            return "{} ({})".format(self.device, torch.cuda.get_device_name(self.device))
        return "cpu ({} threads)".format(torch.get_num_threads())

    # ------------------------------------------------------------------ utils
    def _t(self, a, dtype=None):
        """numpy array -> torch tensor on `device` (no copy on CPU if dtype matches)."""
        t = torch.from_numpy(np.ascontiguousarray(a)).to(self.device)
        if dtype is not None:
            t = t.to(dtype)
        return t

    @staticmethod
    def _np(t):
        """torch tensor -> numpy array on CPU."""
        return t.detach().cpu().numpy()

    def _phases(self, q_list, r_lat, sign):
        """exp(sign * i 2pi q.R) with shape (nat_sc, nq), on self.device."""
        q = self._t(q_list, torch.float64)          # (nq, 3)
        R = self._t(r_lat, torch.float64)           # (nat_sc, 3)
        arg = 2.0 * math.pi * (R @ q.T)                     # (nat_sc, nq)
        return torch.polar(torch.ones_like(arg), sign * arg)

    # ---------------------------------------------------------- Upsilon matrix
    def get_upsilon_fourier(self, w_q, pols_q, masses, temperature,
                            w_min_threshold=1e-12):
        """
        w_q (3nat, nq), pols_q (3nat, 3nat, nq), masses (nat), T [K]
        -> Y (3nat, 3nat, nq) complex
        """
      

        w    = self._t(w_q, torch.float64)                       # (3nat, nq)
        pols = self._t(pols_q, torch.complex128)              # (3nat, 3nat, nq)
        m    = self._t(masses, torch.float64)
        T    = float(temperature) * K_TO_RY

        skip = w < w_min_threshold
        w = torch.where(skip, torch.zeros_like(w), w)
        if T > 0:
            # avoid inf/nan on skipped modes; they are zeroed below anyway
            w_safe = torch.where(skip, torch.ones_like(w), w)
            n_w = 1.0 / torch.expm1(w_safe / T)
        else:
            n_w = torch.zeros_like(w)
        factor = 2.0 * w / (1.0 + 2.0 * n_w)
        factor = torch.where(skip, torch.zeros_like(factor), factor)  # (3nat, nq)

        # Y[:, :, q] = pols[:, :, q] diag(factor[:, q]) pols[:, :, q]^H
        P = pols.permute(2, 0, 1)                             # (nq, 3nat, 3nat)
        F = factor.T.to(torch.complex128)                     # (nq, 3nat)
        Y = (P * F[:, None, :]) @ P.conj().transpose(1, 2)    # (nq, 3nat, 3nat)

        sm = torch.sqrt(m).repeat_interleave(3).to(torch.complex128)
        Y = Y * sm[None, :, None] * sm[None, None, :]
        return self._np(Y.permute(1, 2, 0).contiguous())

    # ------------------------------------------------------ matrix x vectors
    def multiply_matrix_vector_fourier(self, Yq, u_tilde):
        """
        Yq (3nat, 3nat, nq), u_tilde (n, 3nat, nq)
        -> v (n, 3nat, nq),  v[i,k,q] = sum_h Y[k,h,q] u[i,h,q]
        """
      

        Y = self._t(Yq, torch.complex128).permute(2, 0, 1)        # (nq, k, h)
        u = self._t(u_tilde, torch.complex128).permute(2, 0, 1)   # (nq, n, h)
        v = u @ Y.transpose(1, 2)                                         # (nq, n, k)
        return self._np(v.permute(1, 2, 0).contiguous())

    def multiply_vector_vector_fourier(self, vector1, vector2):
        """(n, 3nat, nq) x (n, 3nat, nq) -> (n,), sum_{k,q} Re(conj(v1) v2)"""
        

        n = vector1.shape[0]
        a = self._t(vector1, torch.complex128)
        b = self._t(vector2, torch.complex128)
        r = torch.linalg.vecdot(a.reshape(n, -1), b.reshape(n, -1)).real  # conj on a
        return self._np(r)

    # ----------------------------------------------------------------- gradient
    def get_gradient_fourier(self, v_tilde, delta_f_tilde, weights, minus_q_index):
        """
        v_tilde, delta_f_tilde (n, 3nat, nq), weights (n), minus_q_index (nq, 1-based)
        -> grad (nq, 3nat, 3nat) complex, grad_err (nq, 3nat, 3nat) real
        """
      

        v = self._t(v_tilde, torch.complex128).permute(2, 0, 1)        # (nq, n, j)
        f = self._t(delta_f_tilde, torch.complex128).permute(2, 0, 1)  # (nq, n, k)
        w = self._t(weights, torch.float64)                            # (n)
        mq = torch.as_tensor(np.asarray(minus_q_index, dtype=np.int64) - 1,
                             device=self.device)

        # G[q, j, k] = sum_i w_i v[i,j,q] conj(f[i,k,q])
        vw = v * w[None, :, None]
        G = vw.transpose(1, 2) @ f.conj()                              # (nq, j, k)
        # E[q, j, k] = sum_i w_i |v[i,j,q]|^2 |f[i,k,q]|^2
        E = ((v.abs() ** 2) * w[None, :, None]).transpose(1, 2) @ (f.abs() ** 2)

        # Hermitian + time-reversal symmetrization, as in fourier_gradient.jl
        G1 = G + G.conj().transpose(1, 2)
        G = 0.25 * (G1 + G1[mq].transpose(1, 2))
        return self._np(G.contiguous()), self._np(E.contiguous())

    # -------------------------------------------------------- r <-> q transforms
    def vector_r2q(self, v_sc, q_list, itau, r_lat):
        """
        v_sc (n, 3nat_sc) real, q_list (nq, 3), itau (nat_sc, 1-based), r_lat (nat_sc, 3)
        -> v_q (n, 3nat, nq)
        """
       
        v = self._t(v_sc, torch.float64)
        n = v.shape[0]
        nq = np.shape(q_list)[0]
        nat_sc = np.shape(r_lat)[0]
        nat = nat_sc // nq
        idx = torch.as_tensor(np.asarray(itau, dtype=np.int64) - 1, device=self.device)
        ph = self._phases(q_list, r_lat, -1.0)               # (nat_sc, nq)

        v3 = v.view(n, nat_sc, 3).to(torch.complex128)
        out = torch.zeros((n, 3 * nat, nq), dtype=torch.complex128, device=self.device)
        for jq in range(nq):
            contrib = v3 * ph[None, :, jq, None]                     # (n, nat_sc, 3)
            acc = torch.zeros((n, nat, 3), dtype=torch.complex128, device=self.device)
            acc.index_add_(1, idx, contrib)
            out[:, :, jq] = acc.reshape(n, 3 * nat)
        out /= math.sqrt(nq)
        return self._np(out)

    def vector_q2r(self, v_q, q_list, itau, r_lat):
        """
        v_q (n, 3nat, nq) -> v_sc (n, 3nat_sc) real
        """
        
        vq = self._t(v_q, torch.complex128)
        n = vq.shape[0]
        nq = np.shape(q_list)[0]
        nat_sc = np.shape(r_lat)[0]
        nat = nat_sc // nq
        idx = torch.as_tensor(np.asarray(itau, dtype=np.int64) - 1, device=self.device)
        ph = self._phases(q_list, r_lat, +1.0)               # (nat_sc, nq)

        vq3 = vq.view(n, nat, 3, nq)
        out = torch.zeros((n, nat_sc, 3), dtype=torch.complex128, device=self.device)
        for jq in range(nq):
            out += vq3[:, idx, :, jq] * ph[None, :, jq, None]
        out = torch.real(out).reshape(n, 3 * nat_sc) / math.sqrt(nq)
        return self._np(out.contiguous())

    # ---------------------------------------------------------------- opposite q
    @staticmethod
    def get_opposite_q(q_list, bg, far=3):
        """q_list (nq, 3), bg (3, 3) rows = reciprocal vectors -> 1-based indices"""
        q_list = np.asarray(q_list, dtype=np.float64)
        bg = np.asarray(bg, dtype=np.float64)
        rng = np.arange(-far, far + 2)  # same range as Julia's -far:far+1
        G = (rng[:, None, None, None] * bg[0] + rng[None, :, None, None] * bg[1]
             + rng[None, None, :, None] * bg[2]).reshape(-1, 3)
        nq = q_list.shape[0]
        out = np.full(nq, -1, dtype=np.int64)
        for i in range(nq):
            for j in range(nq):
                d = np.abs(-q_list[i] - (q_list[j] + G)).max(axis=1)
                if np.any(d < 1e-6):
                    out[i] = j + 1
                    break
            if out[i] == -1:
                raise ValueError(f"The opposite q for {q_list[i]} has not been found")
        return out