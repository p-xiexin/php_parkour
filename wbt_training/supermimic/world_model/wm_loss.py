"""世界模型的序列损失与验证指标。"""
import torch
from torch import nn


class WorldModelLoss(nn.Module):
    def __init__(self, model, geometry, depth_encoder, *, depth_weight=1., depth_stat_rate=.01):
        super().__init__()
        self.model = model
        self.geometry = geometry
        self.depth_encoder = depth_encoder
        self.depth_weight, self.depth_stat_rate = depth_weight, depth_stat_rate
        self.fit_metrics = {}
        self.depth_metrics = {}
        # 参考序列准备留在图外，编译边界与原序列损失一致。
        self._compiled_loss = torch.compile(
            self.loss_terms, fullgraph=True, dynamic=False,
            options={"triton.cudagraphs": False},
        )
        self._compiled_depth_loss = torch.compile(
            self.depth_loss_terms, fullgraph=True, dynamic=False,
            options={"triton.cudagraphs": False},
        )

    def forward(self, batch):
        return self._compiled_loss(self.prepare_batch(batch))

    def prepare_batch(self, batch):
        """Use recorded physical transitions; reference poses are not dynamics labels."""
        return {
            "initial_state": batch["state"][:, 0],
            "target_states": batch["next_state"],
            "applied_targets": batch["target_q"],
            "context": batch["context"],
            "origins": batch["env_origin"],
            "frames": batch["frame"],
            "mask": batch["mask"],
        }

    def depth_loss(self, batch):
        return self._compiled_depth_loss(self.prepare_depth_batch(batch))

    def prepare_depth_batch(self, batch):
        """真实图像的当前编码作停止梯度的视觉目标；CNN 由潜变量对齐训练。"""
        B, T = batch["mask"].shape
        live = batch["mask"].bool()
        d_next_norm = batch["next_depth"].float().reshape(B, T, 1, 58, 87)
        d_next_norm = torch.where(live[..., None, None, None], d_next_norm, 0.)
        d0_norm = batch["depth"][:, 0].float().reshape(B, 1, 58, 87)
        d0_norm = torch.where(live[:, :1, None, None], d0_norm, 0.)
        with torch.no_grad():
            z0_depth = self.depth_encoder(d0_norm)
            z_depth_tgt = self.depth_encoder(d_next_norm.flatten(0, 1)).reshape(B, T, -1)
            z_depth_prev = torch.cat((z0_depth[:, None], z_depth_tgt[:, :-1]), 1)
            self.model.update_depth_statistics(z_depth_tgt, z_depth_tgt-z_depth_prev,
                                               live, self.depth_stat_rate)
        return dict(initial_state=batch["state"][:, 0], initial_depth=z0_depth,
                    target_depth=z_depth_tgt, applied_targets=batch["target_q"],
                    context=batch["context"], origins=batch["env_origin"], frames=batch["frame"],
                    mask=live)

    def depth_loss_terms(self, batch):
        """多步视觉残差监督；不更新图像编码器，物理损失单独计算。"""
        model = self.model
        live_seq = batch["mask"]
        s_hat = torch.where(live_seq[:, :1], batch["initial_state"], 0.)
        z_depth_hat = batch["initial_depth"].detach()
        z_depth_tgt = batch["target_depth"].detach()
        w = live_seq[..., None].float()
        n = w.sum().clamp_min(1)
        mu = (z_depth_tgt*w).sum((0, 1))/n
        var = ((z_depth_tgt-mu).square()*w).sum((0, 1)).mean()/n
        var = var.clamp_min(1e-6)
        loss_z_seq = []
        for t in range(batch["applied_targets"].shape[1]):
            live = live_seq[:, t]
            u = torch.where(live[:, None], batch["applied_targets"][:, t], 0.)
            xi = torch.where(live[:, None], batch["context"][:, t], 0.)
            p_origin_w = torch.where(live[:, None], batch["origins"][:, t], 0.)
            f = torch.where(live, batch["frames"][:, t], 0)
            h_terrain = self.geometry(s_hat, p_origin_w, f)
            s_wm, _, z = model.encode_inputs(s_hat, u, h_terrain, xi)
            z_next_hat = model.predict_depth(z, z_depth_hat)
            e_norm = (z_next_hat-z_depth_tgt[:, t]).square().mean(-1)/var
            loss_z_seq.append(torch.where(live, e_norm, 0.))
            # 物理轨迹只提供视觉预测的条件；不由视觉误差反传到动力学 MLP。
            with torch.no_grad():
                s_next_hat = model(s_wm, z)
            s_hat = torch.where(live[:, None], s_next_hat, s_hat)
            z_depth_hat = torch.where(live[:, None], z_next_hat, z_depth_hat.detach())
        loss_z = torch.stack(loss_z_seq).sum()/n
        self.depth_metrics = {"world_depth_loss": loss_z.detach()}
        return self.depth_weight*loss_z

    def loss_terms(self, batch):
        """Mean Bryson-scaled pose/joint error over valid targets and 70 channels."""
        model = self.model
        u_seq = batch["applied_targets"]
        s_hat = batch["initial_state"]
        u_prev = u_seq[:, 0]
        xi_prev = batch["context"][:, 0]
        p_origin_prev_w = batch["origins"][:, 0]
        f_prev = batch["frames"][:, 0]
        loss_wm_seq = []
        e2_norm_seq = []
        e2_phys_seq = []

        for t in range(u_seq.shape[1]):
            live = batch["mask"][:, t].bool()
            # Hold the last valid control/context when a window reaches a boundary.
            u = torch.where(live[:, None], u_seq[:, t], u_prev)
            xi = torch.where(live[:, None], batch["context"][:, t], xi_prev)
            p_origin_w = torch.where(live[:, None], batch["origins"][:, t], p_origin_prev_w)
            f = torch.where(live, batch["frames"][:, t], f_prev)
            z_terrain = self.geometry(s_hat, p_origin_w, f)
            s_wm, _, z = model.encode_inputs(s_hat, u, z_terrain, xi)
            s_next_hat = model(s_wm, z)

            # 终止步的重置前目标保留；边界后的填充目标不进入误差计算。
            s_target = torch.where(live[:, None], batch["target_states"][:, t], s_next_hat.detach())
            e_norm = model.state_error(s_next_hat, s_target)
            loss_s = e_norm.square().mean(-1)
            loss_s = torch.where(live, loss_s, 0.)
            loss_wm_seq.append(loss_s)
            # 物理 RMSE 单独计算；根速度只做诊断，不参与监督损失。
            with torch.no_grad():
                e2_norm_seq.append(torch.where(live[:, None], e_norm.detach().square(), 0.).sum(0))
                e_phys = model.physical_state_error(s_next_hat.detach(), s_target.detach())
                e2_phys_seq.append(torch.where(live[:, None], e_phys.square(), 0.).sum(0))

            s_hat = torch.where(live[:, None], s_next_hat, s_hat.detach())
            u_prev, xi_prev = u, xi
            p_origin_prev_w, f_prev = p_origin_w, f

        n_state = batch["mask"].bool().sum()
        loss = torch.stack(loss_wm_seq).sum() / n_state.clamp_min(1)
        with torch.no_grad():
            e2_norm = torch.stack(e2_norm_seq).sum(0)
            e2_phys = torch.stack(e2_phys_seq).sum(0)
            self.fit_metrics = {
                "world_state_loss": loss.detach(),
                "world_step_loss": loss.detach(),
            }
            offset = 0
            for name, size in (("root_position", 3), ("root_orientation", 9),
                               ("joint_position", 29), ("joint_velocity", 29)):
                self.fit_metrics[f"world_{name}_normalized_loss"] = e2_norm[offset:offset+size].mean() / n_state
                offset += size
            # 每组按有效物理目标和维数取均值；无物理目标时保留 NaN。
            offset = 0
            for name, size in (
                ("root_position", 3), ("root_orientation", 3),
                ("root_linear_velocity", 3), ("root_angular_velocity", 3),
                ("joint_position", 29), ("joint_velocity", 29),
            ):
                group = slice(offset, offset + size)
                self.fit_metrics[f"world_{name}_rmse"] = (e2_phys[group].mean() / n_state).sqrt()
                offset += size
        return loss

    @torch.no_grad()
    def validate(self, sampled):
        """Report state errors from the same replay population used for training."""
        model = self.model
        batch = self.prepare_batch(sampled)
        horizon = batch['applied_targets'].shape[1]
        s0 = batch["initial_state"]
        s_hat = s0
        state_mask = batch["mask"].bool()
        n_state = state_mask.sum()
        mse_seq, zero_seq, pos_seq, rot_seq = [], [], [], []
        for t in range(horizon):
            live = batch["mask"][:, t].bool()
            z_terrain = self.geometry(s_hat, batch["origins"][:, t], batch["frames"][:, t])
            s_wm, _, z = model.encode_inputs(s_hat, batch["applied_targets"][:, t],
                                             z_terrain, batch["context"][:, t])
            predicted = model(s_wm, z)
            s_hat = torch.where(live[:, None], predicted, s_hat)
            valid = state_mask[:, t]
            s_tgt = torch.where(valid[:, None], batch["target_states"][:, t], s_hat)
            mse_seq.append(torch.where(valid, model.state_error(s_hat, s_tgt).square().mean(-1), 0.))
            zero_seq.append(torch.where(valid, model.state_error(s0, s_tgt).square().mean(-1), 0.))
            pos_seq.append(torch.where(valid, (s_hat[:, :3]-s_tgt[:, :3]).square().mean(-1), 0.))
            rot_seq.append(torch.where(valid, model.physical_state_error(s_hat, s_tgt)[:, 3:6].norm(dim=-1), 0.))
        # No valid physical targets yields NaN, not a misleading zero-error report.
        mse_norm = torch.stack(mse_seq).sum()/n_state
        mse_zero = torch.stack(zero_seq).sum()/n_state
        return {
            "normalized_error": float(mse_norm),
            "zero_delta_error": float(mse_zero),
            "improvement": float(1-mse_norm/mse_zero.clamp_min(1e-8)),
            "root_rmse_m": float((torch.stack(pos_seq).sum()/n_state).sqrt()),
            "root_rotation_error_rad": float(torch.stack(rot_seq).sum()/n_state),
            "state_samples": int(n_state),
        }
