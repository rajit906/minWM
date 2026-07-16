"""Counterfactual Forcing consistency distillation model (Stage 2b-CF).

Extends CameraNaiveConsistency with a Counterfactual Jacobian loss that forces
the student to match the teacher's sensitivity to camera-action changes, curing
Action Neglect without modifying Stage 3 (DMD).

New loss:
    loss_cf = MSE(student_delta, teacher_delta)
    where delta = prediction(target_action) - prediction(counterfactual_action)

Total:
    loss = loss_cd + lambda_cf * loss_cf
"""

import random
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from algorithms.consistency_distillation import teacher_cfg_euler_step, consistency_loss
from model.camera_naive_consistency import CameraNaiveConsistency


class CameraCFConsistency(CameraNaiveConsistency):
    """Consistency distillation with Counterfactual Jacobian loss."""

    def generator_loss(
        self,
        conditional_dict,
        unconditional_dict,
        clean_latent,
        ema_model,
        viewmats: Optional[torch.Tensor] = None,
        Ks: Optional[torch.Tensor] = None,
        viewmats_cf: Optional[torch.Tensor] = None,
        lambda_cf: float = 1.0,
    ) -> Tuple[torch.Tensor, dict]:

        if viewmats_cf is None:
            raise ValueError("viewmats_cf must be provided for CameraCFConsistency")

        clean_latent = clean_latent.to(self.device).to(torch.bfloat16)
        B, num_frames = clean_latent.shape[:2]
        timestep_idx = random.randrange(self.discrete_cd_N - 1)

        t = self.scheduler.timesteps[timestep_idx]
        t_next = self.scheduler.timesteps[timestep_idx + 1]
        timestep = t * torch.ones([B, num_frames], device=self.device, dtype=torch.bfloat16)
        timestep_next = t_next * torch.ones([B, num_frames], device=self.device, dtype=torch.bfloat16)

        noise = torch.randn_like(clean_latent)
        latent_t = self.scheduler.add_noise(
            clean_latent, noise=noise,
            timestep=t * torch.ones([1], device=self.device)
        ).to(torch.bfloat16)

        # 4 teacher passes: 2 target + 2 counterfactual (all frozen, no grad)
        with torch.no_grad():
            v_cond, _ = self.teacher(
                latent_t, conditional_dict, timestep, clean_x=clean_latent,
                viewmats=viewmats, Ks=Ks)
            v_uncond, _ = self.teacher(
                latent_t, unconditional_dict, timestep, clean_x=clean_latent,
                viewmats=viewmats, Ks=Ks)
            v_cond_cf, _ = self.teacher(
                latent_t, conditional_dict, timestep, clean_x=clean_latent,
                viewmats=viewmats_cf, Ks=Ks)
            v_uncond_cf, _ = self.teacher(
                latent_t, unconditional_dict, timestep, clean_x=clean_latent,
                viewmats=viewmats_cf, Ks=Ks)

            latent_t_next = teacher_cfg_euler_step(
                v_cond=v_cond, v_uncond=v_uncond, latent_t=latent_t,
                t=timestep, t_next=timestep_next,
                guidance_scale=self.guidance_scale, timestep_scale=1000.0)
            latent_t_next_cf = teacher_cfg_euler_step(
                v_cond=v_cond_cf, v_uncond=v_uncond_cf, latent_t=latent_t,
                t=timestep, t_next=timestep_next,
                guidance_scale=self.guidance_scale, timestep_scale=1000.0)

        # Propagate block_mask from teacher to student/ema (lazy init, identical shape)
        if self.generator.model.block_mask is None and self.teacher.model.block_mask is not None:
            self.generator.model.block_mask = self.teacher.model.block_mask
            self.generator_ema.model.block_mask = self.teacher.model.block_mask

        # 2 student passes: target + counterfactual
        _, cm_pred_t = self.generator(
            latent_t, conditional_dict, timestep, clean_x=clean_latent,
            viewmats=viewmats, Ks=Ks)
        _, cm_pred_t_cf = self.generator(
            latent_t, conditional_dict, timestep, clean_x=clean_latent,
            viewmats=viewmats_cf, Ks=Ks)

        # Free fragmented allocations from student passes before EMA forward.
        torch.cuda.empty_cache()

        # 2 EMA passes: target + counterfactual (both frozen, no grad)
        with torch.no_grad():
            ema_model.copy_to(self.generator_ema)
            _, cm_pred_t_next = self.generator_ema(
                latent_t_next, conditional_dict, timestep_next, clean_x=clean_latent,
                viewmats=viewmats, Ks=Ks)
            _, cm_pred_t_next_cf = self.generator_ema(
                latent_t_next_cf, conditional_dict, timestep_next, clean_x=clean_latent,
                viewmats=viewmats_cf, Ks=Ks)

        assert (cm_pred_t.shape == cm_pred_t_cf.shape
                == cm_pred_t_next.shape == cm_pred_t_next_cf.shape), (
            f"Shape mismatch: {cm_pred_t.shape} {cm_pred_t_cf.shape} "
            f"{cm_pred_t_next.shape} {cm_pred_t_next_cf.shape}"
        )

        with torch.enable_grad():
            loss_cd = consistency_loss(cm_pred_t, cm_pred_t_next, reduction="mean")

            teacher_delta = (cm_pred_t_next - cm_pred_t_next_cf).detach()
            student_delta = cm_pred_t - cm_pred_t_cf
            loss_cf = F.mse_loss(student_delta.float(), teacher_delta.float())

            loss = loss_cd + lambda_cf * loss_cf

        log_dict = {
            "loss_cd": loss_cd.detach(),
            "loss_cf": loss_cf.detach(),
            "unnormalized_loss": consistency_loss(
                cm_pred_t, cm_pred_t_next, reduction="none"
            ).mean(dim=[1, 2, 3, 4]).detach(),
        }

        return loss, log_dict
