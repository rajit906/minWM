"""Action-CFG consistency distillation model (Stage 2b-ACFG).

Instead of adding a Jacobian regularizer (Counterfactual Forcing), this bakes
action adherence directly into the distillation TARGET via guidance over the
camera-action branch:

    v_guided = v_uncond
             + w_text   * (v_cond - v_uncond)          # standard text CFG
             + w_action * (v_cond - v_cond_static)     # action CFG

where v_cond_static is the teacher's prediction under the same text prompt but
a static ("no motion") camera trajectory. The action-CFG term extrapolates away
from the action-agnostic prediction, so the Euler-step target over-expresses
the commanded camera motion. The student then distills adherence for free —
no extra loss term, no student-side extra passes.

Cost: 3 teacher passes per step (baseline CD: 2, Counterfactual Forcing: 4).
Student/EMA passes identical to baseline (1 + 1).

The static trajectory stays in-distribution for the teacher (static or
near-static clips exist in training data), unlike dropping viewmats entirely
(viewmats=None disables PRoPE, which the camera models never saw in training).
"""

from typing import Optional, Tuple
import torch
import random

from model.camera_naive_consistency import CameraNaiveConsistency


class CameraACFGConsistency(CameraNaiveConsistency):
    def generator_loss(
        self,
        conditional_dict,
        unconditional_dict,
        clean_latent,
        ema_model,
        viewmats: Optional[torch.Tensor] = None,
        Ks: Optional[torch.Tensor] = None,
        viewmats_static: Optional[torch.Tensor] = None,
        action_guidance_scale: float = 2.0,
    ) -> Tuple[torch.Tensor, dict]:
        from algorithms.consistency_distillation import consistency_loss

        assert viewmats_static is not None, "viewmats_static required for action-CFG"

        clean_latent = clean_latent.to(self.device).to(torch.bfloat16)
        B, num_frames = clean_latent.shape[:2]
        timestep_idx = random.randrange(self.discrete_cd_N - 1)

        t = self.scheduler.timesteps[timestep_idx]
        timestep = t * torch.ones([B, num_frames], device=self.device, dtype=torch.bfloat16)
        t_next = self.scheduler.timesteps[timestep_idx + 1]
        timestep_next = t_next * torch.ones([B, num_frames], device=self.device, dtype=torch.bfloat16)

        noise = torch.randn_like(clean_latent)
        latent_t = self.scheduler.add_noise(
            clean_latent, noise=noise,
            timestep=t * torch.ones([1], device=self.device)
        ).to(torch.bfloat16)

        with torch.no_grad():
            # Teacher: 3 passes — cond+action, uncond-text+action, cond+static-camera
            v_cond, _ = self.teacher(
                latent_t, conditional_dict, timestep, clean_x=clean_latent,
                viewmats=viewmats, Ks=Ks)
            v_uncond, _ = self.teacher(
                latent_t, unconditional_dict, timestep, clean_x=clean_latent,
                viewmats=viewmats, Ks=Ks)
            v_cond_static, _ = self.teacher(
                latent_t, conditional_dict, timestep, clean_x=clean_latent,
                viewmats=viewmats_static, Ks=Ks)

            # Dual guidance: text CFG + action CFG, then one Euler step
            v_guided = (
                v_uncond
                + self.guidance_scale * (v_cond - v_uncond)
                + action_guidance_scale * (v_cond - v_cond_static)
            )
            dt = (timestep - timestep_next) / 1000.0
            while dt.dim() < v_guided.dim():
                dt = dt.unsqueeze(-1)
            latent_t_next = latent_t - dt * v_guided

        if self.generator.model.block_mask is None and self.teacher.model.block_mask is not None:
            self.generator.model.block_mask = self.teacher.model.block_mask
            self.generator_ema.model.block_mask = self.teacher.model.block_mask

        _, cm_pred_t = self.generator(
            latent_t, conditional_dict, timestep, clean_x=clean_latent,
            viewmats=viewmats, Ks=Ks)

        with torch.no_grad():
            ema_model.copy_to(self.generator_ema)
            _, cm_pred_t_next = self.generator_ema(
                latent_t_next, conditional_dict, timestep_next, clean_x=clean_latent,
                viewmats=viewmats, Ks=Ks)

        with torch.enable_grad():
            loss = consistency_loss(cm_pred_t, cm_pred_t_next, reduction="mean")

        # Monitoring: relative size of the action-guidance signal. If
        # action_delta_norm collapses toward 0, the teacher is action-agnostic
        # and the method has nothing to amplify.
        action_delta_norm = (v_cond - v_cond_static).float().norm() / (v_cond.float().norm() + 1e-8)
        text_delta_norm = (v_cond - v_uncond).float().norm() / (v_cond.float().norm() + 1e-8)

        log_dict = {
            "unnormalized_loss": consistency_loss(cm_pred_t, cm_pred_t_next, reduction="none").mean(dim=[1, 2, 3, 4]).detach(),
            "action_delta_norm": action_delta_norm.detach(),
            "text_delta_norm": text_delta_norm.detach(),
        }

        return loss, log_dict
