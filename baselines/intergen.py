"""InterGen (tr3e/InterGen) adapter: DDIM-50, x0-prediction, two persons.

State is [1, T, 524] in InterGen's normalised feature space; `to_agent` /
`from_agent` convert to and from de-normalised features, which is what the agent
should read (first 66 dims per person are 22 joints x 3 global positions, metres).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

LAYOUT = (
    "float32 [1, T, 2, 262], 30 fps, de-normalised. Axis 2 = person. Per person and frame: "
    "[0:66] 22 joints x 3 global xyz positions in metres (y up), [66:132] 22 joint velocities x 3, "
    "[132:258] 21 joint rotations x 6D, [258:262] foot contact labels."
)


class InterGenAdapter:
    def __init__(
        self,
        repo: "str | Path",
        ckpt: "Optional[str | Path]" = None,
        device: str = "cuda:0",
        strategy: str = "ddim50",
        max_gpu_gb: Optional[float] = 2.0,
    ):
        repo = Path(repo).resolve()
        ckpt = Path(ckpt).resolve() if ckpt is not None else None
        sys.path.insert(0, str(repo))
        cwd = os.getcwd()
        os.chdir(repo)  # InterGen loads ./data/*.npy relative to its repo root
        try:
            self._build(repo, ckpt, device, strategy, max_gpu_gb)
        finally:
            os.chdir(cwd)

    def _build(self, repo, ckpt, device, strategy, max_gpu_gb) -> None:
        from configs import get_config  # type: ignore
        from models import InterGen, ClassifierFreeSampleModel, MotionDiffusion  # type: ignore
        from models.gaussian_diffusion import ModelMeanType, ModelVarType, LossType, space_timesteps  # type: ignore

        self.device = torch.device(device)
        if max_gpu_gb and self.device.type == "cuda":
            # Optional hard cap on this process's GPU memory.
            total = torch.cuda.get_device_properties(self.device).total_memory
            torch.cuda.set_per_process_memory_fraction(max_gpu_gb * 2**30 / total, self.device)

        cfg = get_config(str(repo / "configs" / "model.yaml"))
        cfg.defrost()
        cfg.STRATEGY = strategy
        cfg.freeze()
        self.model = InterGen(cfg)
        self.loaded_ckpt = False
        if ckpt is not None:
            state = torch.load(str(ckpt), map_location="cpu", weights_only=False)["state_dict"]
            state = {k[len("model.") :] if k.startswith("model.") else k: v for k, v in state.items()}
            self.load_report = self.model.load_state_dict(state, strict=False)
            self.loaded_ckpt = True
        self.model.to(self.device).eval()

        dec = self.model.decoder
        self.nfeats = dec.nfeats
        self.diffusion = MotionDiffusion(
            use_timesteps=space_timesteps(dec.diffusion_steps, strategy),
            betas=dec.betas,
            motion_rep=dec.motion_rep,
            model_mean_type=ModelMeanType.START_X,
            model_var_type=ModelVarType.FIXED_SMALL,
            loss_type=LossType.MSE,
            rescale_timesteps=False,
        )
        self.num_steps = self.diffusion.num_timesteps
        self.cfg_model = ClassifierFreeSampleModel(dec.net, dec.cfg_weight)
        self.mean = np.load(repo / "data" / "global_mean.npy").astype(np.float32)
        self.std = np.load(repo / "data" / "global_std.npy").astype(np.float32)
        self.cond = None

    # --- conditioning / init -------------------------------------------------
    def set_prompt(self, prompt: str) -> None:
        with torch.no_grad():
            self.cond = self.model.text_process({"text": [prompt]})["cond"]

    def init_noise(self, num_frames: int, seed: int) -> np.ndarray:
        g = torch.Generator().manual_seed(seed)
        return torch.randn(1, num_frames, self.nfeats * 2, generator=g).numpy()

    # --- sampler pieces ------------------------------------------------------
    def predict_x0(self, x: np.ndarray, step: int) -> np.ndarray:
        xt, t = self._t(x), self._step(step)
        with torch.no_grad():
            out = self.diffusion.p_mean_variance(
                self.cfg_model, xt, t, clip_denoised=False, model_kwargs={"mask": None, "cond": self.cond}
            )
        return out["pred_xstart"].float().cpu().numpy()

    def step_from_x0(self, x: np.ndarray, x0: np.ndarray, step: int, x0_for_eps: Optional[np.ndarray] = None) -> np.ndarray:
        """Deterministic DDIM (eta=0) update, same as InterGen's ddim_sample.

        `x0_for_eps`: take the noise estimate from this prediction instead of `x0`
        (i.e. keep the model's own eps when `x0` has been revised).
        """
        d = self.diffusion
        ref = x0 if x0_for_eps is None else x0_for_eps
        eps = (np.sqrt(1.0 / d.alphas_cumprod[step]) * x - ref) / np.sqrt(1.0 / d.alphas_cumprod[step] - 1.0)
        a_prev = d.alphas_cumprod_prev[step]
        return (x0 * np.sqrt(a_prev) + np.sqrt(1.0 - a_prev) * eps).astype(np.float32)

    def edit_gain(self, step: int, keep_eps: bool = False) -> float:
        """Fraction of an x0 edit that reaches x_{t-1} in one DDIM step."""
        d = self.diffusion
        a, a_prev = d.alphas_cumprod[step], d.alphas_cumprod_prev[step]
        return float(np.sqrt(a_prev) - (0.0 if keep_eps else np.sqrt(1.0 - a_prev) * np.sqrt(a / (1.0 - a))))

    def denoise_step(self, x: np.ndarray, step: int) -> np.ndarray:
        return self.step_from_x0(x, self.predict_x0(x, step), step)

    # --- agent-facing view ---------------------------------------------------
    def to_agent(self, x: np.ndarray) -> np.ndarray:
        b, t, _ = x.shape
        return (x.reshape(b, t, 2, self.nfeats) * self.std + self.mean).astype(np.float32)

    def from_agent(self, v: np.ndarray) -> np.ndarray:
        b, t = v.shape[:2]
        return ((v - self.mean) / self.std).reshape(b, t, 2 * self.nfeats).astype(np.float32)

    def _t(self, x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(self.device)

    def _step(self, step: int) -> torch.Tensor:
        return torch.tensor([step], device=self.device, dtype=torch.long)
