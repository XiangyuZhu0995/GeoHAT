import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from geohat.policy.v_module import DINOv2Encoder, DINOv3Encoder
from geohat.policy.decoder import DiTBlock
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from timm.models.vision_transformer import Mlp


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=5000):
        super(LearnablePositionalEncoding, self).__init__()
        self.embed_dim = embed_dim
        self.max_len = max_len
        self.position_embedding = nn.Embedding(max_len, embed_dim)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        position_ids = torch.arange(seq_len, dtype=torch.long, device=x.device)  # (seq_len,)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)  # (batch_size, seq_len)
        position_encoding = self.position_embedding(position_ids)  # (batch_size, seq_len, embed_dim)
        return position_encoding


class PointMap3DPosEncoding(nn.Module):
    def __init__(
        self,
        hidden_dim,
        patch_size=14,
        num_bands=4,
        init_scale=0.1,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.num_bands = num_bands

        # 3D Fourier features: xyz + sin/cos(xyz * freq)
        in_dim = 3 + 3 * num_bands * 2 + 1  # + valid_ratio

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.scale = nn.Parameter(torch.tensor(init_scale))

        freqs = 2.0 ** torch.arange(num_bands).float() * torch.pi
        self.register_buffer("freqs", freqs)

    def patchify_xyz_valid(self, pointmaps):
        """
        pointmaps: (B, V, 4, H, W), channels = [x, y, z, valid]
        return:
            patch_xyz:   (B, V * L, 3)
            valid_ratio: (B, V * L, 1)
        """
        B, V, C, H, W = pointmaps.shape
        assert C == 4

        pointmaps = pointmaps.reshape(B * V, C, H, W)
        xyz = pointmaps[:, :3]  # (B * V, 3, H, W)
        valid = pointmaps[:, 3:4]  # (B * V, 1, H, W)

        P = self.patch_size * self.patch_size

        xyz_unfold = F.unfold(
            xyz * valid,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )  # (B * V, 3 * P, L)

        valid_unfold = F.unfold(
            valid,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )  # (B * V, P, L)

        L = valid_unfold.shape[-1]

        xyz_unfold = xyz_unfold.view(B * V, 3, P, L)
        valid_unfold = valid_unfold.view(B * V, 1, P, L)

        valid_sum = valid_unfold.sum(dim=2).clamp_min(1.0)  # (B * V, 1, L)

        patch_xyz = xyz_unfold.sum(dim=2) / valid_sum  # (B * V, 3, L)
        valid_ratio = valid_unfold.mean(dim=2)  # (B * V, 1, L)

        patch_xyz = patch_xyz.transpose(1, 2).reshape(B, V * L, 3)
        valid_ratio = valid_ratio.transpose(1, 2).reshape(B, V * L, 1)

        return patch_xyz, valid_ratio

    def fourier_encode(self, xyz):
        """
        xyz: (B, N, 3), should be normalized roughly to [-1, 1]
        """
        xb = xyz[..., None] * self.freqs  # (B, N, 3, num_bands)
        sin = xb.sin().flatten(-2)
        cos = xb.cos().flatten(-2)
        return torch.cat([xyz, sin, cos], dim=-1)

    def forward(self, pointmaps):
        patch_xyz, valid_ratio = self.patchify_xyz_valid(pointmaps)

        xyz_feat = self.fourier_encode(patch_xyz)
        feat = torch.cat([xyz_feat, valid_ratio], dim=-1)

        pe = self.mlp(feat)

        return pe, valid_ratio


class GeoHAT(nn.Module):
    def __init__(
        self,
        image_size = 128,
        patch_size = 14,
        hidden_dim = 512,
        nheads = 8, 
        dino_version = "v2",
        mlp_ratio = 4.0,
        arm_depth = 12,
        base_depth = 12,
        pred_horizon = 16,
        arm_dim = 11,
        base_dim = 2,
        proprioception_dim = 31,
        num_inference_steps = 10,
        device = "cuda",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.arm_dim = arm_dim
        self.base_dim = base_dim
        self.pred_horizon = pred_horizon
        self.num_inference_steps = num_inference_steps
        self.patches = (image_size // patch_size) ** 2
        self.device = device
        self.register_buffer("preprocess_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("preprocess_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

        self.time_emb = SinusoidalPosEmb(hidden_dim)
        self.arm_embed = nn.Linear(arm_dim, hidden_dim)
        self.base_embed = nn.Linear(base_dim, hidden_dim)
        self.proprioception_embed = Mlp(in_features=proprioception_dim, hidden_features=hidden_dim * 4, out_features=hidden_dim, act_layer=lambda: nn.GELU(approximate="tanh"), drop=0)

        if dino_version == "v3":
            self.vision_encoder = DINOv3Encoder(out_dim=hidden_dim, finetune="lora", dtype=torch.float32) # (B, L, D)
        else:
            self.vision_encoder = DINOv2Encoder(out_dim=hidden_dim, finetune="lora", dtype=torch.float32)

        self.rgb_3d_pos_embed = PointMap3DPosEncoding(hidden_dim, patch_size)

        self.gate_mlp = nn.Linear(2 * hidden_dim + 1, hidden_dim)
        nn.init.zeros_(self.gate_mlp.weight)
        init_gate = 0.1
        bias = math.log(init_gate / (1.0 - init_gate))
        nn.init.constant_(self.gate_mlp.bias, bias)

        self.step_pos_embed = nn.Embedding(pred_horizon, hidden_dim)
        self.token_type_embed = nn.Embedding(2, hidden_dim)

        self.noise_scheduler = DDIMScheduler(
            num_train_timesteps=100, beta_schedule='squaredcos_cap_v2', clip_sample=False, prediction_type='sample'
        )

        self.wb_blocks = nn.ModuleList([
            DiTBlock(hidden_dim, nheads, mlp_ratio=mlp_ratio) for _ in range(arm_depth + base_depth)
        ])

        self.arm_head = nn.Linear(hidden_dim, arm_dim)
        self.base_head = nn.Linear(hidden_dim, base_dim)

    def sample_noise(self, action, timesteps):
        noise = torch.randn_like(action)
        noisy_action = self.noise_scheduler.add_noise(action, noise, timesteps)
        return noisy_action

    def compute_loss(self, input_imgs, input_pointmaps, proprioception, actions):
        input_imgs = torch.as_tensor(input_imgs, dtype=torch.float32).to(self.device)
        B, V, C, H, W = input_imgs.shape
        imgs_reshaped = input_imgs.view(B * V, C, H, W)
        norm_imgs = (imgs_reshaped - self.preprocess_mean) / self.preprocess_std
        rgb_tokens = self.vision_encoder(norm_imgs).reshape(B, -1, self.hidden_dim) # (B, 2L, D)
        
        input_pointmaps = torch.as_tensor(input_pointmaps, dtype=torch.float32).to(self.device)
        pointmaps_reshaped = input_pointmaps.view(B, V, 4, H, W)
        pmp_tokens, valid_ratio = self.rgb_3d_pos_embed(pointmaps_reshaped)

        gate = torch.sigmoid(self.gate_mlp(torch.cat([rgb_tokens, pmp_tokens, valid_ratio], dim=-1)))

        obs_embed = rgb_tokens + gate * pmp_tokens

        actions = torch.as_tensor(actions, dtype=torch.float32).to(self.device)
        arm_actions, base_actions = actions[:, :, :11], actions[:, :, -2:]

        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (actions.shape[0],), device=self.device
        ).long()
        time_embed = self.time_emb(timesteps).unsqueeze(1)

        proprioception_embed = self.proprioception_embed(proprioception) # (B, 1, D)

        condition_embed = (time_embed + proprioception_embed).squeeze(1)

        noisy_arm_actions = self.sample_noise(arm_actions, timesteps)
        noisy_base_actions = self.sample_noise(base_actions, timesteps)

        noisy_arm_action_embed = self.arm_embed(noisy_arm_actions) # (B, T, D)
        noisy_base_action_embed = self.base_embed(noisy_base_actions)

        step_ids = torch.arange(self.pred_horizon, device=self.device).unsqueeze(0).expand(B, -1)
        arm_type_ids = torch.zeros((B, self.pred_horizon), dtype=torch.long, device=self.device)
        base_type_ids = torch.ones((B, self.pred_horizon), dtype=torch.long, device=self.device)

        noisy_arm_action_embeddings = (
            noisy_arm_action_embed
            + self.step_pos_embed(step_ids)
            + self.token_type_embed(arm_type_ids)
        )

        noisy_base_action_embeddings = (
            noisy_base_action_embed
            + self.step_pos_embed(step_ids)
            + self.token_type_embed(base_type_ids)
        )

        joint_action_embeddings = torch.stack([noisy_arm_action_embeddings, noisy_base_action_embeddings], dim=2) # (B, T, 2, D)
        joint_action_embeddings = joint_action_embeddings.reshape(B, -1, self.hidden_dim) # (B, 2T, D)
        x, v, c = joint_action_embeddings, obs_embed, condition_embed
        for wb_block in self.wb_blocks:
            x = wb_block(x, v, c)

        x = x.view(B, self.pred_horizon, 2, self.hidden_dim)
        arm_actions_pred = self.arm_head(x[:, :, 0, :])
        base_actions_pred = self.base_head(x[:, :, 1, :])

        arm_loss = (arm_actions_pred - arm_actions).square().mean()
        base_loss = (base_actions_pred - base_actions).square().mean()
        action_loss = 1.0 * arm_loss + 1.0 * base_loss

        return action_loss, arm_loss, base_loss

    def predict_action(self, input_imgs, input_pointmaps, proprioception):
        with torch.no_grad():
            arm_noisy_action = torch.randn((input_imgs.shape[0], self.pred_horizon, self.arm_dim), device=self.device)
            base_noisy_action = torch.randn((input_imgs.shape[0], self.pred_horizon, self.base_dim), device=self.device)

            input_imgs = torch.as_tensor(input_imgs, dtype=torch.float32).to(self.device)
            B, V, C, H, W = input_imgs.shape
            imgs_reshaped = input_imgs.view(B * V, C, H, W)
            norm_imgs = (imgs_reshaped - self.preprocess_mean) / self.preprocess_std
            rgb_tokens = self.vision_encoder(norm_imgs).reshape(B, -1, self.hidden_dim) # (B, L, D)

            input_pointmaps = torch.as_tensor(input_pointmaps, dtype=torch.float32).to(self.device)
            pointmaps_reshaped = input_pointmaps.view(B, V, 4, H, W)

            pmp_tokens, valid_ratio = self.rgb_3d_pos_embed(pointmaps_reshaped)

            gate = torch.sigmoid(
                self.gate_mlp(
                    torch.cat([rgb_tokens, pmp_tokens, valid_ratio], dim=-1)
                )
            )
            
            obs_embed = rgb_tokens + gate * pmp_tokens

            proprioception = torch.as_tensor(proprioception, dtype=torch.float32).to(self.device)
            proprioception_embed = self.proprioception_embed(proprioception) # (B, 1, D)

            self.noise_scheduler.set_timesteps(self.num_inference_steps)
            for t in self.noise_scheduler.timesteps:
                timesteps = torch.full(
                    (input_imgs.shape[0],),
                    t,
                    device=input_imgs.device,
                    dtype=torch.long,
                )
                time_embed = self.time_emb(timesteps).unsqueeze(1)

                condition_embed = (time_embed + proprioception_embed).squeeze(1)

                noisy_arm_action_embed = self.arm_embed(arm_noisy_action) # (B, T, D)
                noisy_base_action_embed = self.base_embed(base_noisy_action)

                step_ids = torch.arange(self.pred_horizon, device=self.device).unsqueeze(0).expand(B, -1)
                arm_type_ids = torch.zeros((B, self.pred_horizon), dtype=torch.long, device=self.device)
                base_type_ids = torch.ones((B, self.pred_horizon), dtype=torch.long, device=self.device)

                noisy_arm_action_embeddings = (
                    noisy_arm_action_embed
                    + self.step_pos_embed(step_ids)
                    + self.token_type_embed(arm_type_ids)
                )

                noisy_base_action_embeddings = (
                    noisy_base_action_embed
                    + self.step_pos_embed(step_ids)
                    + self.token_type_embed(base_type_ids)
                )

                joint_action_embeddings = torch.stack([noisy_arm_action_embeddings, noisy_base_action_embeddings], dim=2) # (B, T, 2, D)
                joint_action_embeddings = joint_action_embeddings.reshape(B, -1, self.hidden_dim) # (B, 2T, D)
                x, v, c = joint_action_embeddings, obs_embed, condition_embed
                for wb_block in self.wb_blocks:
                    x = wb_block(x, v, c)

                x = x.view(B, self.pred_horizon, 2, self.hidden_dim)
                arm_actions_pred = self.arm_head(x[:, :, 0, :])
                base_actions_pred = self.base_head(x[:, :, 1, :])

                arm_noisy_action = self.noise_scheduler.step(model_output=arm_actions_pred, timestep=t, sample=arm_noisy_action).prev_sample
                base_noisy_action = self.noise_scheduler.step(model_output=base_actions_pred, timestep=t, sample=base_noisy_action).prev_sample

            return torch.cat([arm_noisy_action, base_noisy_action], dim=-1)
