"""参考/指令编码器、共享控制器与分支价值网络。"""
from __future__ import annotations

import torch
from torch import nn
from holosoma.agents.modules.depth_backbone import DepthOnlyFCBackbone58x87Small


class Policy(nn.Module):
    def __init__(self, history_length=10, reference_dim=67, action_dim=29, latent_dim=32,
                 depth_dim=32, encoder_hidden=(256, 256), decoder_hidden=(512, 256, 128)):
        super().__init__()
        self.history_length, self.reference_dim = history_length, reference_dim
        self.action_dim, self.latent_dim, self.depth_dim = action_dim, latent_dim, depth_dim
        self.encoder_hidden, self.decoder_hidden = tuple(encoder_hidden), tuple(decoder_hidden)
        self.proprio_dim = 3 * action_dim + 6
        self.config = dict(history_length=history_length, reference_dim=reference_dim,
                           action_dim=action_dim, latent_dim=latent_dim, depth_dim=depth_dim,
                           encoder_hidden=self.encoder_hidden, decoder_hidden=self.decoder_hidden)
        d_history = history_length * self.proprio_dim

        # PHP 图像预处理和 CNN 保留；融合前约束视觉尺度，预测目标使用同一编码。
        self.depth_encoder = DepthOnlyFCBackbone58x87Small(depth_dim)
        self.depth_encoder = nn.Sequential(
            self.depth_encoder, nn.LayerNorm(depth_dim, elementwise_affine=False), nn.Tanh())

        # 指令在有界状态特征之后注入；两分支仍输出相同维度的目标 latent。
        for name, d_in in (("reference_encoder", reference_dim),
                           ("command_encoder", d_history + depth_dim)):
            layers = []
            for i, width in enumerate(self.encoder_hidden):
                if name == "command_encoder" and i == len(self.encoder_hidden)-1:
                    layers.extend((nn.Linear(d_in, width), nn.LayerNorm(width, elementwise_affine=False), nn.Tanh()))
                else:
                    layers.extend((nn.Linear(d_in, width), nn.LayerNorm(width), nn.GELU()))
                d_in = width
            if name == "command_encoder":
                layers.extend((nn.Linear(d_in + 3, latent_dim), nn.Tanh()))
                self.command_encoder = nn.Sequential(*layers)
            else:
                layers.extend((nn.Linear(d_in, latent_dim), nn.Tanh()))
                setattr(self, name, nn.Sequential(*layers))

        # 控制器只读取本体历史与 latent，不接受参考帧或地形旁路。
        layers = []
        d_in = d_history + latent_dim
        for width in self.decoder_hidden:
            layers.extend((nn.Linear(d_in, width), nn.LayerNorm(width), nn.GELU()))
            d_in = width
        layers.append(nn.Linear(d_in, action_dim))
        self.decoder = nn.Sequential(*layers)
        with torch.no_grad():
            self.decoder[-1].weight.mul_(.01)
            self.decoder[-1].bias.zero_()

    def reference_latent(self, goal):
        return self.reference_encoder(goal)

    def encode_depth(self, depth):
        return self.depth_encoder(depth)

    def command_latent(self, history, command, latent):
        # 有界视觉与本体先融合，速度指令在最后一层显式注入。
        z_depth_clip = latent.clamp(-1., 1.)
        z = torch.cat((history.flatten(-2), z_depth_clip), -1)
        for i, layer in enumerate(self.command_encoder):
            if i == len(self.command_encoder)-2:
                z = torch.cat((z, command), -1)
            z = layer(z)
        return z

    def reference(self, history, goal):
        z = self.reference_encoder(goal)
        return self.decoder(torch.cat((history.flatten(-2), z), -1))

    def command_from_latent(self, history, command, latent):
        z = self.command_latent(history, command, latent)
        return self.decoder(torch.cat((history.flatten(-2), z), -1))

    def command(self, history, command, depth):
        return self.command_from_latent(history, command, self.depth_encoder(depth))

    def training_modules(self, branch):
        return ((self.reference_encoder, self.decoder),
                (self.depth_encoder, self.command_encoder))[branch]

    def parameter_groups(self, branch):
        modules = self.training_modules(branch)
        # Only intermediate MLP matrices use Muon; CNN and input/output layers use Adam.
        mlps = (self.reference_encoder, self.decoder) if branch == 0 else (self.command_encoder,)
        muon = [seq[3*i].weight for seq in mlps for i in range(1, (len(seq)-1)//3)]
        ids = {id(p) for p in muon}
        adam = [p for module in modules for p in module.parameters() if id(p) not in ids]
        return adam, muon


class ValueNetwork(nn.Sequential):
    def __init__(self, input_dim, hidden=(256, 128)):
        layers = []
        for width in hidden:
            layers.extend((nn.Linear(input_dim, width), nn.LayerNorm(width), nn.GELU()))
            input_dim = width
        layers.append(nn.Linear(input_dim, 1))
        super().__init__(*layers)

    def parameter_groups(self):
        muon = [self[3*i].weight for i in range(1, (len(self)-1)//3)]
        ids = {id(p) for p in muon}
        return [p for p in self.parameters() if id(p) not in ids], muon
