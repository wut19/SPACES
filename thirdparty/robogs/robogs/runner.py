import sys
import os
current_file_dir = os.path.dirname(__file__)


workspace_dir = os.path.dirname(current_file_dir)


sys.path.append(workspace_dir)

import warnings
import json
import math
import os
import time
from dataclasses import dataclass, field
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union
from fused_ssim import fused_ssim
import imageio
import nerfview
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import tyro
import viser
import yaml
from vis.utils.colmap import Dataset, Parser
from vis.utils.traj import (
    generate_interpolated_path,
    generate_ellipse_path_z,
    generate_spiral_path,
)
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from typing_extensions import Literal, assert_never
from vis.utils.misc import AppearanceOptModule, CameraOptModule, knn, rgb_to_sh, set_random_seed
from vis.utils.lib_bilagrid import (
    BilateralGrid,
    slice,
    color_correct,
    total_variation_loss,
)
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from fused_ssim import fused_ssim
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from vis.gsplat_trainer import Config, Parser, Dataset

from gsplat.compression import PngCompression
from gsplat.distributed import cli
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy
from gsplat.optimizers import SelectiveAdam



from robogs.engine.mujoco.mujoco_fk_deform import (
    build_semantic_tensor_cache,
    deform_robot_mujoco_trajectory,
    load_joint_trajectory,
)
from robogs.engine.mujoco.robot_config import (
    config_initial_pose_path,
    config_mjcf_path,
    config_trajectory_path,
    load_config_initial_pose,
    load_robot_config,
    robot_config_joint_names,
    semantic_body_map_from_config,
)



from deform_util import quaternion_to_matrix, matrix_to_quaternion, sh_rotation_torch

import gc
from assign import load_ply_sam, load_ply, save_ply_sam

def create_splats_with_optimizers(
    parser: Parser,
    init_type: str = "sfm",
    init_num_pts: int = 100_000,
    init_extent: float = 3.0,
    init_opacity: float = 0.1,
    init_scale: float = 1.0,
    scene_scale: float = 1.0,
    sh_degree: int = 3,
    sparse_grad: bool = False,
    visible_adam: bool = False,
    batch_size: int = 1,
    feature_dim: Optional[int] = None,
    device: str = "cuda",
    world_rank: int = 0,
    world_size: int = 1,
) -> Tuple[torch.nn.ParameterDict, Dict[str, torch.optim.Optimizer]]:
    if init_type == "sfm":
        points = torch.from_numpy(parser.points).float()
        rgbs = torch.from_numpy(parser.points_rgb / 255.0).float()
    elif init_type == "random":
        points = init_extent * scene_scale * (torch.rand((init_num_pts, 3)) * 2 - 1)
        rgbs = torch.rand((init_num_pts, 3))
    else:
        raise ValueError("Please specify a correct init_type: sfm or random")

    # Initialize the GS size to be the average dist of the 3 nearest neighbors
    dist2_avg = (knn(points, 4)[:, 1:] ** 2).mean(dim=-1)  # [N,]
    dist_avg = torch.sqrt(dist2_avg)
    scales = torch.log(dist_avg * init_scale).unsqueeze(-1).repeat(1, 3)  # [N, 3]

    # Distribute the GSs to different ranks (also works for single rank)
    points = points[world_rank::world_size]
    rgbs = rgbs[world_rank::world_size]
    scales = scales[world_rank::world_size]

    N = points.shape[0]
    quats = torch.rand((N, 4))  # [N, 4]
    opacities = torch.logit(torch.full((N,), init_opacity))  # [N,]

    params = [
        # name, value, lr
        ("means", torch.nn.Parameter(points), 1.6e-4 * scene_scale),
        ("scales", torch.nn.Parameter(scales), 5e-3),
        ("quats", torch.nn.Parameter(quats), 1e-3),
        ("opacities", torch.nn.Parameter(opacities), 5e-2),
    ]

    if feature_dim is None:
        # color is SH coefficients.
        colors = torch.zeros((N, (sh_degree + 1) ** 2, 3))  # [N, K, 3]
        colors[:, 0, :] = rgb_to_sh(rgbs)
        params.append(("sh0", torch.nn.Parameter(colors[:, :1, :]), 2.5e-3))
        params.append(("shN", torch.nn.Parameter(colors[:, 1:, :]), 2.5e-3 / 20))
    else:
        # features will be used for appearance and view-dependent shading
        features = torch.rand(N, feature_dim)  # [N, feature_dim]
        params.append(("features", torch.nn.Parameter(features), 2.5e-3))
        colors = torch.logit(rgbs)  # [N, 3]
        params.append(("colors", torch.nn.Parameter(colors), 2.5e-3))

    splats = torch.nn.ParameterDict({n: v for n, v, _ in params}).to(device)
    # Scale learning rate based on batch size, reference:
    # https://www.cs.princeton.edu/~smalladi/blog/2024/01/22/SDEs-ScalingRules/
    # Note that this would not make the training exactly equivalent, see
    # https://arxiv.org/pdf/2402.18824v1
    BS = batch_size * world_size
    optimizer_class = None
    if sparse_grad:
        optimizer_class = torch.optim.SparseAdam
    elif visible_adam:
        optimizer_class = SelectiveAdam
    else:
        optimizer_class = torch.optim.Adam
    optimizers = {
        name: optimizer_class(
            [{"params": splats[name], "lr": lr * math.sqrt(BS), "name": name}],
            eps=1e-15 / math.sqrt(BS),
            # TODO: check betas logic when BS is larger than 10 betas[0] will be zero.
            betas=(1 - BS * (1 - 0.9), 1 - BS * (1 - 0.999)),
        )
        for name, _, lr in params
    }
    return splats, optimizers


class Runner:
    """Engine for training and testing."""

    def __init__(
        self, local_rank: int, world_rank, world_size: int, cfg: Config
    ) -> None:
        set_random_seed(42 + local_rank)

        self.cfg = cfg
        self.world_rank = world_rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = f"cuda:{local_rank}"
        render_only = getattr(cfg, "semantic_ply_path", None) is not None
        fixed_render_only = (
            render_only
            and str(getattr(cfg, "render_camera_source", "dataset")).strip().lower() == "fixed"
        )
        if (cfg.data_dir is None or not str(cfg.data_dir).strip()) and not fixed_render_only:
            raise ValueError("--data-dir is required unless render-only fixed cameras provide K/width/height.")
        if cfg.result_dir is None or not str(cfg.result_dir).strip():
            raise ValueError("--result-dir is required or must be set by the caller.")
        cfg.data_dir = str(cfg.data_dir).strip() if cfg.data_dir is not None else None
        cfg.result_dir = str(cfg.result_dir).strip()

        # Where to dump results.
        os.makedirs(cfg.result_dir, exist_ok=True)
        self.write_training_artifacts = bool(getattr(cfg, "write_training_artifacts", not render_only))

        if self.write_training_artifacts:
            self.ckpt_dir = f"{cfg.result_dir}/ckpts"
            os.makedirs(self.ckpt_dir, exist_ok=True)
            self.stats_dir = f"{cfg.result_dir}/stats"
            os.makedirs(self.stats_dir, exist_ok=True)
            self.render_dir = f"{cfg.result_dir}/renders"
            os.makedirs(self.render_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=f"{cfg.result_dir}/tb")
        else:
            self.ckpt_dir = None
            self.stats_dir = None
            self.render_dir = None
            self.writer = None

        self.parser = None
        if cfg.data_dir is not None:
            self.parser = Parser(
                data_dir=cfg.data_dir,
                factor=int(getattr(cfg, "data_factor", 1)),
                normalize=False,
                test_every=int(getattr(cfg, "test_every", 8)),
            )
        if render_only:
            self.trainset = None
            self.valset = None
            self.scene_scale = (
                self.parser.scene_scale * 1.1 * float(getattr(cfg, "global_scale", 1.0))
                if self.parser is not None
                else 1.0
            )
            self.splats = torch.nn.ParameterDict().to(self.device)
            self.optimizers = {}
            self.strategy_state = None
            self.compression_method = None
            self.pose_optimizers = []
            self.app_optimizers = []
            self.bil_grid_optimizers = []
            self.ssim = None
            self.psnr = None
            self.lpips = None
            print("Scene scale:", self.scene_scale)
            print("Render-only runner initialized.")
            return

        self.trainset = Dataset(
            self.parser,
            split="train",
            patch_size=cfg.patch_size,
            load_depths=cfg.depth_loss,
        )
        self.valset = Dataset(self.parser, split="val")
        self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
        print("Scene scale:", self.scene_scale)

        # Model
        feature_dim = 32 if cfg.app_opt else None
        self.splats, self.optimizers = create_splats_with_optimizers(
            self.parser,
            init_type=cfg.init_type,
            init_num_pts=cfg.init_num_pts,
            init_extent=cfg.init_extent,
            init_opacity=cfg.init_opa,
            init_scale=cfg.init_scale,
            scene_scale=self.scene_scale,
            sh_degree=cfg.sh_degree,
            sparse_grad=cfg.sparse_grad,
            visible_adam=cfg.visible_adam,
            batch_size=cfg.batch_size,
            feature_dim=feature_dim,
            device=self.device,
            world_rank=world_rank,
            world_size=world_size,
        )
        print("Model initialized. Number of GS:", len(self.splats["means"]))

        # Densification Strategy
        self.cfg.strategy.check_sanity(self.splats, self.optimizers)

        if isinstance(self.cfg.strategy, DefaultStrategy):
            self.strategy_state = self.cfg.strategy.initialize_state(
                scene_scale=self.scene_scale
            )
        elif isinstance(self.cfg.strategy, MCMCStrategy):
            self.strategy_state = self.cfg.strategy.initialize_state()
        else:
            assert_never(self.cfg.strategy)

        # Compression Strategy
        self.compression_method = None
        if cfg.compression is not None:
            if cfg.compression == "png":
                self.compression_method = PngCompression()
            else:
                raise ValueError(f"Unknown compression strategy: {cfg.compression}")

        self.pose_optimizers = []
        if cfg.pose_opt:
            self.pose_adjust = CameraOptModule(len(self.trainset)).to(self.device)
            self.pose_adjust.zero_init()
            self.pose_optimizers = [
                torch.optim.Adam(
                    self.pose_adjust.parameters(),
                    lr=cfg.pose_opt_lr * math.sqrt(cfg.batch_size),
                    weight_decay=cfg.pose_opt_reg,
                )
            ]
            if world_size > 1:
                self.pose_adjust = DDP(self.pose_adjust)

        if cfg.pose_noise > 0.0:
            self.pose_perturb = CameraOptModule(len(self.trainset)).to(self.device)
            self.pose_perturb.random_init(cfg.pose_noise)
            if world_size > 1:
                self.pose_perturb = DDP(self.pose_perturb)

        self.app_optimizers = []
        if cfg.app_opt:
            assert feature_dim is not None
            self.app_module = AppearanceOptModule(
                len(self.trainset), feature_dim, cfg.app_embed_dim, cfg.sh_degree
            ).to(self.device)
            # initialize the last layer to be zero so that the initial output is zero.
            torch.nn.init.zeros_(self.app_module.color_head[-1].weight)
            torch.nn.init.zeros_(self.app_module.color_head[-1].bias)
            self.app_optimizers = [
                torch.optim.Adam(
                    self.app_module.embeds.parameters(),
                    lr=cfg.app_opt_lr * math.sqrt(cfg.batch_size) * 10.0,
                    weight_decay=cfg.app_opt_reg,
                ),
                torch.optim.Adam(
                    self.app_module.color_head.parameters(),
                    lr=cfg.app_opt_lr * math.sqrt(cfg.batch_size),
                ),
            ]
            if world_size > 1:
                self.app_module = DDP(self.app_module)

        self.bil_grid_optimizers = []
        if cfg.use_bilateral_grid:
            self.bil_grids = BilateralGrid(
                len(self.trainset),
                grid_X=cfg.bilateral_grid_shape[0],
                grid_Y=cfg.bilateral_grid_shape[1],
                grid_W=cfg.bilateral_grid_shape[2],
            ).to(self.device)
            self.bil_grid_optimizers = [
                torch.optim.Adam(
                    self.bil_grids.parameters(),
                    lr=2e-3 * math.sqrt(cfg.batch_size),
                    eps=1e-15,
                ),
            ]

        render_only = getattr(cfg, "ckpt", None) is not None and getattr(cfg, "semantic_ply_path", None) is not None
        if render_only:
            self.ssim = None
            self.psnr = None
            self.lpips = None
        else:
            # Losses & Metrics.
            self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
            self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)

            if cfg.lpips_net == "alex":
                self.lpips = LearnedPerceptualImagePatchSimilarity(
                    net_type="alex", normalize=True
                ).to(self.device)
            elif cfg.lpips_net == "vgg":
                # The 3DGS official repo uses lpips vgg, which is equivalent with the following:
                self.lpips = LearnedPerceptualImagePatchSimilarity(
                    net_type="vgg", normalize=False
                ).to(self.device)
            else:
                raise ValueError(f"Unknown LPIPS network: {cfg.lpips_net}")

        # Viewer
        if not self.cfg.disable_viewer:
            self.server = viser.ViserServer(port=cfg.port, verbose=False)
            self.viewer = nerfview.Viewer(
                server=self.server,
                render_fn=self._viewer_render_fn,
                mode="training",
            )

    def rasterize_splats(
        self,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        masks: Optional[Tensor] = None,
        **kwargs,
    ) -> Tuple[Tensor, Tensor, Dict]:
        means = self.splats["means"]  # [N, 3]
        # quats = F.normalize(self.splats["quats"], dim=-1)  # [N, 4]
        # rasterization does normalization internally
        quats = self.splats["quats"]  # [N, 4]
        scales = torch.exp(self.splats["scales"])  # [N, 3]
        opacities = torch.sigmoid(self.splats["opacities"])  # [N,]

        image_ids = kwargs.pop("image_ids", None)
        if self.cfg.app_opt:
            colors = self.app_module(
                features=self.splats["features"],
                embed_ids=image_ids,
                dirs=means[None, :, :] - camtoworlds[:, None, :3, 3],
                sh_degree=kwargs.pop("sh_degree", self.cfg.sh_degree),
            )
            colors = colors + self.splats["colors"]
            colors = torch.sigmoid(colors)
        else:
            colors = torch.cat([self.splats["sh0"], self.splats["shN"]], 1)  # [N, K, 3]

        render_colors, render_alphas, info = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=torch.linalg.inv(camtoworlds),  # [C, 4, 4]
            Ks=Ks,  # [C, 3, 3]
            width=width,
            height=height,
            packed=self.cfg.packed,
            absgrad=(
                self.cfg.strategy.absgrad
                if isinstance(self.cfg.strategy, DefaultStrategy)
                else False
            ),
            sparse_grad=self.cfg.sparse_grad,
            rasterize_mode=rasterize_mode,
            distributed=self.world_size > 1,
            camera_model=self.cfg.camera_model,
            **kwargs,
        )
        if masks is not None:
            render_colors[~masks] = 0
        return render_colors, render_alphas, info
    


    def rasterize_splats_test(
        self,

        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        masks: Optional[Tensor] = None,

        sh_degree: int = 3,
    ) -> Tuple[Tensor, Tensor, Dict]:
        means = self.splats["means"]  # [N, 3]
        # quats = F.normalize(self.splats["quats"], dim=-1)  # [N, 4]
        # rasterization does normalization internally
        quats = self.splats["quats"]  # [N, 4]
        scales = torch.exp(self.splats["scales"])  # [N, 3]
        opacities = torch.sigmoid(self.splats["opacities"])  # [N,]
        # scales = self.splats["scales"]  # [N, 3]
        # opacities = self.splats["opacities"]  # [N,]

        colors = torch.cat([self.splats["sh0"], self.splats["shN"]], 1)  # [N, K, 3]

        render_colors, render_alphas, info = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=torch.linalg.inv(camtoworlds),  # [C, 4, 4]
            Ks=Ks,  # [C, 3, 3]
            width=width,
            height=height,
            packed=False,
            absgrad=(False),
            sparse_grad=False,
            rasterize_mode='classic',
            distributed=False,
            camera_model='pinhole',
            sh_degree=sh_degree,
        )
        if masks is not None:
            render_colors[~masks] = 0
        return render_colors, render_alphas, info

    def train(self):
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank
        world_size = self.world_size

        # Dump cfg.
        if world_rank == 0:
            with open(f"{cfg.result_dir}/cfg.yml", "w") as f:
                yaml.dump(vars(cfg), f)

        max_steps = cfg.max_steps
        init_step = 0

        schedulers = [
            # means has a learning rate schedule, that end at 0.01 of the initial value
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["means"], gamma=0.01 ** (1.0 / max_steps)
            ),
        ]
        if cfg.pose_opt:
            # pose optimization has a learning rate schedule
            schedulers.append(
                torch.optim.lr_scheduler.ExponentialLR(
                    self.pose_optimizers[0], gamma=0.01 ** (1.0 / max_steps)
                )
            )
        if cfg.use_bilateral_grid:
            # bilateral grid has a learning rate schedule. Linear warmup for 1000 steps.
            schedulers.append(
                torch.optim.lr_scheduler.ChainedScheduler(
                    [
                        torch.optim.lr_scheduler.LinearLR(
                            self.bil_grid_optimizers[0],
                            start_factor=0.01,
                            total_iters=1000,
                        ),
                        torch.optim.lr_scheduler.ExponentialLR(
                            self.bil_grid_optimizers[0], gamma=0.01 ** (1.0 / max_steps)
                        ),
                    ]
                )
            )

        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )
        trainloader_iter = iter(trainloader)

        # Training loop.
        global_tic = time.time()
        pbar = tqdm.tqdm(range(init_step, max_steps))
        for step in pbar:
            if not cfg.disable_viewer:
                while self.viewer.state.status == "paused":
                    time.sleep(0.01)
                self.viewer.lock.acquire()
                tic = time.time()

            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloader)
                data = next(trainloader_iter)

            camtoworlds = camtoworlds_gt = data["camtoworld"].to(device)  # [1, 4, 4]
            Ks = data["K"].to(device)  # [1, 3, 3]
            pixels = data["image"].to(device) / 255.0  # [1, H, W, 3]
            num_train_rays_per_step = (
                pixels.shape[0] * pixels.shape[1] * pixels.shape[2]
            )
            image_ids = data["image_id"].to(device)
            masks = data["mask"].to(device) if "mask" in data else None  # [1, H, W]
            if cfg.depth_loss:
                points = data["points"].to(device)  # [1, M, 2]
                depths_gt = data["depths"].to(device)  # [1, M]

            height, width = pixels.shape[1:3]

            if cfg.pose_noise:
                camtoworlds = self.pose_perturb(camtoworlds, image_ids)

            if cfg.pose_opt:
                camtoworlds = self.pose_adjust(camtoworlds, image_ids)

            # sh schedule
            sh_degree_to_use = min(step // cfg.sh_degree_interval, cfg.sh_degree)

            # forward
            renders, alphas, info = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree_to_use,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                image_ids=image_ids,
                render_mode="RGB+ED" if cfg.depth_loss else "RGB",
                masks=masks,
            )
            if renders.shape[-1] == 4:
                colors, depths = renders[..., 0:3], renders[..., 3:4]
            else:
                colors, depths = renders, None

            if cfg.use_bilateral_grid:
                grid_y, grid_x = torch.meshgrid(
                    (torch.arange(height, device=self.device) + 0.5) / height,
                    (torch.arange(width, device=self.device) + 0.5) / width,
                    indexing="ij",
                )
                grid_xy = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
                colors = slice(self.bil_grids, grid_xy, colors, image_ids)["rgb"]

            if cfg.random_bkgd:
                bkgd = torch.rand(1, 3, device=device)
                colors = colors + bkgd * (1.0 - alphas)

            self.cfg.strategy.step_pre_backward(
                params=self.splats,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=step,
                info=info,
            )

            # loss
            l1loss = F.l1_loss(colors, pixels)
            ssimloss = 1.0 - fused_ssim(
                colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), padding="valid"
            )
            loss = l1loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda
            if cfg.depth_loss:
                # query depths from depth map
                points = torch.stack(
                    [
                        points[:, :, 0] / (width - 1) * 2 - 1,
                        points[:, :, 1] / (height - 1) * 2 - 1,
                    ],
                    dim=-1,
                )  # normalize to [-1, 1]
                grid = points.unsqueeze(2)  # [1, M, 1, 2]
                depths = F.grid_sample(
                    depths.permute(0, 3, 1, 2), grid, align_corners=True
                )  # [1, 1, M, 1]
                depths = depths.squeeze(3).squeeze(1)  # [1, M]
                # calculate loss in disparity space
                disp = torch.where(depths > 0.0, 1.0 / depths, torch.zeros_like(depths))
                disp_gt = 1.0 / depths_gt  # [1, M]
                depthloss = F.l1_loss(disp, disp_gt) * self.scene_scale
                loss += depthloss * cfg.depth_lambda
            if cfg.use_bilateral_grid:
                tvloss = 10 * total_variation_loss(self.bil_grids.grids)
                loss += tvloss

            # regularizations
            if cfg.opacity_reg > 0.0:
                loss = (
                    loss
                    + cfg.opacity_reg
                    * torch.abs(torch.sigmoid(self.splats["opacities"])).mean()
                )
            if cfg.scale_reg > 0.0:
                loss = (
                    loss
                    + cfg.scale_reg * torch.abs(torch.exp(self.splats["scales"])).mean()
                )

            loss.backward()

            desc = f"loss={loss.item():.3f}| " f"sh degree={sh_degree_to_use}| "
            if cfg.depth_loss:
                desc += f"depth loss={depthloss.item():.6f}| "
            if cfg.pose_opt and cfg.pose_noise:
                # monitor the pose error if we inject noise
                pose_err = F.l1_loss(camtoworlds_gt, camtoworlds)
                desc += f"pose err={pose_err.item():.6f}| "
            pbar.set_description(desc)

            # write images (gt and render)
            # if world_rank == 0 and step % 800 == 0:
            #     canvas = torch.cat([pixels, colors], dim=2).detach().cpu().numpy()
            #     canvas = canvas.reshape(-1, *canvas.shape[2:])
            #     imageio.imwrite(
            #         f"{self.render_dir}/train_rank{self.world_rank}.png",
            #         (canvas * 255).astype(np.uint8),
            #     )

            if world_rank == 0 and cfg.tb_every > 0 and step % cfg.tb_every == 0:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                self.writer.add_scalar("train/loss", loss.item(), step)
                self.writer.add_scalar("train/l1loss", l1loss.item(), step)
                self.writer.add_scalar("train/ssimloss", ssimloss.item(), step)
                self.writer.add_scalar("train/num_GS", len(self.splats["means"]), step)
                self.writer.add_scalar("train/mem", mem, step)
                if cfg.depth_loss:
                    self.writer.add_scalar("train/depthloss", depthloss.item(), step)
                if cfg.use_bilateral_grid:
                    self.writer.add_scalar("train/tvloss", tvloss.item(), step)
                if cfg.tb_save_image:
                    canvas = torch.cat([pixels, colors], dim=2).detach().cpu().numpy()
                    canvas = canvas.reshape(-1, *canvas.shape[2:])
                    self.writer.add_image("train/render", canvas, step)
                self.writer.flush()

            # save checkpoint before updating the model
            if step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                stats = {
                    "mem": mem,
                    "ellipse_time": time.time() - global_tic,
                    "num_GS": len(self.splats["means"]),
                }
                print("Step: ", step, stats)
                with open(
                    f"{self.stats_dir}/train_step{step:04d}_rank{self.world_rank}.json",
                    "w",
                ) as f:
                    json.dump(stats, f)
                data = {"step": step, "splats": self.splats.state_dict()}
                if cfg.pose_opt:
                    if world_size > 1:
                        data["pose_adjust"] = self.pose_adjust.module.state_dict()
                    else:
                        data["pose_adjust"] = self.pose_adjust.state_dict()
                if cfg.app_opt:
                    if world_size > 1:
                        data["app_module"] = self.app_module.module.state_dict()
                    else:
                        data["app_module"] = self.app_module.state_dict()
                torch.save(
                    data, f"{self.ckpt_dir}/ckpt_{step}_rank{self.world_rank}.pt"
                )

            # Turn Gradients into Sparse Tensor before running optimizer
            if cfg.sparse_grad:
                assert cfg.packed, "Sparse gradients only work with packed mode."
                gaussian_ids = info["gaussian_ids"]
                for k in self.splats.keys():
                    grad = self.splats[k].grad
                    if grad is None or grad.is_sparse:
                        continue
                    self.splats[k].grad = torch.sparse_coo_tensor(
                        indices=gaussian_ids[None],  # [1, nnz]
                        values=grad[gaussian_ids],  # [nnz, ...]
                        size=self.splats[k].size(),  # [N, ...]
                        is_coalesced=len(Ks) == 1,
                    )

            if cfg.visible_adam:
                gaussian_cnt = self.splats.means.shape[0]
                if cfg.packed:
                    visibility_mask = torch.zeros_like(
                        self.splats["opacities"], dtype=bool
                    )
                    visibility_mask.scatter_(0, info["gaussian_ids"], 1)
                else:
                    visibility_mask = (info["radii"] > 0).any(0)

            # optimize
            for optimizer in self.optimizers.values():
                if cfg.visible_adam:
                    optimizer.step(visibility_mask)
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.pose_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.app_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.bil_grid_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()

            # Run post-backward steps after backward and optimizer
            if isinstance(self.cfg.strategy, DefaultStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    packed=cfg.packed,
                )
            elif isinstance(self.cfg.strategy, MCMCStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    lr=schedulers[0].get_last_lr()[0],
                )
            else:
                assert_never(self.cfg.strategy)

            # eval the full set
            if step in [i - 1 for i in cfg.eval_steps]:
                self.eval(step)
                self.render_traj(step)

            # run compression
            if cfg.compression is not None and step in [i - 1 for i in cfg.eval_steps]:
                self.run_compression(step=step)

            if not cfg.disable_viewer:
                self.viewer.lock.release()
                num_train_steps_per_sec = 1.0 / (time.time() - tic)
                num_train_rays_per_sec = (
                    num_train_rays_per_step * num_train_steps_per_sec
                )
                # Update the viewer state.
                self.viewer.state.num_train_rays_per_sec = num_train_rays_per_sec
                # Update the scene.
                self.viewer.update(step, num_train_rays_per_step)



            
        # Helper function for rendering
    def render_step(self, xyz_out, rots_out, scales_out, opacities_out, fdc_out, fextra_out, device, camtoworlds, Ks, width, height, masks, cfg, stage, step, 
                    frame,
                    out_path,
                    filename: Optional[str] = None):
        self.splats["means"] = torch.from_numpy(xyz_out).to(device).float()
        self.splats["quats"] = torch.from_numpy(rots_out).to(device)
        self.splats["scales"] = torch.from_numpy(self._renderable_scales(scales_out)).to(device)
        self.splats["opacities"] = torch.from_numpy(opacities_out).to(device).view(-1)

        self.splats['sh0'] = torch.from_numpy(fdc_out).to(device)
        self.splats['shN'] = torch.from_numpy(fextra_out).transpose(1, 2).to(device)
        sh_coeff_count = int(self.splats["sh0"].shape[1] + self.splats["shN"].shape[1])
        sh_degree = int(round(math.sqrt(sh_coeff_count) - 1))
        if (sh_degree + 1) ** 2 != sh_coeff_count:
            raise ValueError(f"Cannot infer SH degree from {sh_coeff_count} coefficients.")

        renders, render_alphas, _ = self.rasterize_splats_test(
            camtoworlds=camtoworlds,
            Ks=Ks,
            width=width,
            height=height,
            sh_degree=sh_degree,
            masks=masks,
        )

        colors = torch.clamp(renders[..., :3], 0.0, 1.0)
        canvas = colors.squeeze(0).cpu().numpy()
        canvas = (canvas * 255).astype(np.uint8)

        if filename is None:
            filename = f"{frame}_{stage}_step{step:03d}.png"
        imageio.imwrite(os.path.join(out_path, filename), canvas)

        # SPACES patch: also write the per-pixel accumulated alpha (opacity
        # of the composited Gaussians). Downstream tools (e.g.
        # spaces.rendering.render_cei_episode --composite) use this as the
        # foreground mask, which is far more accurate than luminance
        # thresholding on the black-background render.
        try:
            a = torch.clamp(render_alphas, 0.0, 1.0)
            if a.dim() >= 4 and a.shape[-1] == 1:
                a = a.squeeze(-1)
            if a.dim() >= 3:
                a = a.squeeze(0)
            alpha_map = (a.cpu().numpy() * 255).astype(np.uint8)
            base, ext = os.path.splitext(filename)
            imageio.imwrite(os.path.join(out_path, f"{base}_alpha{ext or '.png'}"), alpha_map)
        except Exception as _e:  # never break rendering if the sidecar fails
            pass

        # Cleanup
        keys_to_delete = ['means', 'quats', 'scales', 'opacities', 'sh0', 'shN']
        for key in keys_to_delete:
            if key in self.splats:
                del self.splats[key]

    @staticmethod
    def _renderable_scales(scales: np.ndarray) -> np.ndarray:
        scales = np.asarray(scales, dtype=np.float32)
        if scales.ndim != 2:
            raise ValueError(f"Expected scales with shape [N, D], got {scales.shape}")
        if scales.shape[1] == 3:
            return scales
        if scales.shape[1] == 2:
            thin_scale = np.min(scales, axis=1, keepdims=True) - np.float32(6.0)
            return np.concatenate([scales, thin_scale], axis=1)
        raise ValueError(f"Expected 2DGS or 3DGS scales with 2 or 3 columns, got {scales.shape[1]}")

    @torch.no_grad()
    def eval(self, step: int, stage: str = "val", ply_file: str = None, outpath: str = None):
        """Entry for evaluation."""
        print("Running evaluation...")
        cfg = self.cfg
        device = self.device

        if outpath is None:
            raise ValueError("outpath parameter cannot be None")

        if os.path.exists(outpath):
            warnings.warn(f"Output path '{outpath}' already exists. Files may be overwritten.")
        else:
            os.makedirs(outpath)

        render_dataset = self._get_eval_render_dataset() if self.parser is not None else None
        render_output_frame = str(getattr(cfg, "render_output_frame", "scene")).strip().lower()
        if render_output_frame not in {"scene", "robot"}:
            raise ValueError(f"Unknown render_output_frame: {render_output_frame}")
        render_camera_source = str(getattr(cfg, "render_camera_source", "dataset")).strip().lower()
        if render_camera_source == "dataset" and render_output_frame != "scene":
            raise ValueError("Dataset cameras are in scene/COLMAP frame, so use --render-output-frame scene.")
        view_specs = self._select_eval_render_camera_specs(render_dataset, device)

        torch.cuda.synchronize()

        xyz, features_dc, features_extra, opacities, scales, rots, semantic_id = load_ply_sam(ply_file)
        coordinate_bridge = self._load_semantic_coordinate_bridge()
        uses_fk = True
        if uses_fk and coordinate_bridge is None and render_output_frame == "scene":
            raise ValueError(
                "MuJoCo FK needs --semantic-transform-stats to map scene/COLMAP Gaussians into the MJCF frame "
                "and back before rendering with dataset cameras."
            )
        if coordinate_bridge is not None:
            xyz, features_extra, scales, rots = self._scene_to_robot_frame(
                xyz, features_dc, features_extra, scales, rots, coordinate_bridge
            )

        robot_ply_output = getattr(cfg, "semantic_robot_ply_output", None)
        if robot_ply_output:
            self._write_robot_frame_ply(
                xyz,
                features_dc,
                features_extra,
                opacities,
                scales,
                rots,
                semantic_id,
                robot_ply_output,
            )

        render_frame_stride = max(1, int(getattr(cfg, "render_frame_stride", 1)))
        render_max_frames_per_stage = max(0, int(getattr(cfg, "render_max_frames_per_stage", 0)))
        render_skip_existing = bool(getattr(cfg, "render_skip_existing", False))
        render_static_frame = bool(getattr(cfg, "render_static_frame", False))
        robot_config_path = getattr(cfg, "robot_semantic_config", None)
        robot_config = load_robot_config(robot_config_path) if robot_config_path else None
        robot_model_path = str(config_mjcf_path(robot_config)) if robot_config is not None else ""
        robot_joint_names = robot_config_joint_names(robot_config) if robot_config is not None else None

        if uses_fk:
            if robot_config is None:
                raise ValueError("MuJoCo FK needs --robot-semantic-config.")
            if not robot_model_path:
                raise ValueError("MuJoCo FK needs an MJCF path in --robot-semantic-config.")
            if robot_joint_names is None:
                raise ValueError("MuJoCo FK needs joint_names in --robot-semantic-config.")

        semantic_body_map = semantic_body_map_from_config(robot_config) if robot_config is not None else None

        robot_joint_trajectory_path = getattr(cfg, "robot_joint_trajectory", None)
        robot_initial_pose_path = getattr(cfg, "robot_initial_pose", None)
        robot_joint_trajectory = None
        robot_initial_pose = None
        if uses_fk:
            if robot_initial_pose_path is None and robot_config is not None:
                robot_initial_pose_path = str(config_initial_pose_path(robot_config))
            if not robot_initial_pose_path:
                raise ValueError("MuJoCo FK needs --robot-initial-pose or initial_pose in --robot-semantic-config.")
            robot_initial_pose = load_config_initial_pose(
                robot_config,
                override_path=robot_initial_pose_path,
            )
            if robot_joint_trajectory_path is None and robot_config is not None:
                robot_joint_trajectory_path = str(config_trajectory_path(robot_config))
            if not robot_joint_trajectory_path:
                raise ValueError("MuJoCo FK needs --robot-joint-trajectory or trajectory in --robot-semantic-config.")
            robot_joint_trajectory = load_joint_trajectory(
                robot_joint_trajectory_path,
                joint_names=robot_joint_names,
                trajectory_index=int(getattr(cfg, "robot_joint_trajectory_index", 0)),
            )
            trajectory_steps = int(robot_joint_trajectory.shape[0])
        semantic_cache = build_semantic_tensor_cache(
            xyz, features_dc, features_extra, opacities, scales, rots, semantic_id
        )
        print(
            "Eval semantic render settings: "
            f"views={list(view_specs.keys())}, "
            f"trajectory_steps={trajectory_steps}, render_static_frame={render_static_frame}, "
            f"stride={render_frame_stride}, max_per_stage={render_max_frames_per_stage or 'none'}, "
            f"fk_frame={'robot' if coordinate_bridge is not None else 'input'}, "
            f"render_frame={render_output_frame}, camera_source={render_camera_source}, "
            f"camera_config={getattr(cfg, 'render_camera_config', None) or 'none'}, "
            f"robot_semantic_config={robot_config_path or 'none'}, "
            f"fk=mujoco:{robot_model_path or 'none'}, "
            f"initial_pose={robot_initial_pose_path or 'none'}, "
            f"joint_trajectory={robot_joint_trajectory_path or 'none'}, "
            f"bridge_rotate_sh={bool(getattr(cfg, 'render_bridge_rotate_sh', False))}, "
            f"deform_rotate_sh={bool(getattr(cfg, 'render_deform_rotate_sh', False))}, "
            f"image_source={'fixed_camera_config' if render_dataset is None else 'images'}, "
            f"resolutions={sorted({(spec['width'], spec['height']) for spec in view_specs.values()})}, "
            "input_mask=False"
        )

        stages = []
        if render_static_frame:
            stages.append("static_robot_frame")
        stages.append("deform_robot")

        def make_stage_iter(stage_name):
            if stage_name == "static_robot_frame":
                return [(xyz, opacities, scales, features_extra, rots, features_dc.transpose(0, 2, 1), semantic_id)]
            if stage_name == "deform_robot":
                deform_kwargs = dict(
                    xyz=xyz,
                    features_dc=features_dc,
                    features_extra=features_extra,
                    opacities=opacities,
                    scales=scales,
                    rots=rots,
                    semantic_id=semantic_id,
                    semantic_cache=semantic_cache,
                    mjcf_path=robot_model_path,
                    joint_names=robot_joint_names,
                    semantic_body_map=semantic_body_map,
                    rotate_sh=bool(getattr(cfg, "render_deform_rotate_sh", False)),
                )
                if robot_joint_trajectory is not None:
                    return deform_robot_mujoco_trajectory(
                        **deform_kwargs,
                        q_trajectory=robot_joint_trajectory,
                        initial_q=robot_initial_pose,
                    )
                raise ValueError("MuJoCo FK dynamic render requires a joint trajectory file.")
            raise ValueError(f"Unknown eval deformation stage: {stage_name}")

        def stage_output_to_render_frame(xyz_out, fextra_out, rots_out, scales_out, fdc_out):
            if render_output_frame == "robot" or coordinate_bridge is None:
                return xyz_out, fextra_out, rots_out, scales_out
            return self._robot_to_scene_frame(
                xyz_out,
                fextra_out,
                rots_out,
                scales_out,
                fdc_out,
                coordinate_bridge,
            )

        def expected_stage_outputs(stage_name):
            if stage_name == "static_robot_frame":
                return 1
            if stage_name == "deform_robot":
                count = (trajectory_steps + render_frame_stride - 1) // render_frame_stride
                if render_max_frames_per_stage:
                    count = min(count, render_max_frames_per_stage)
                return count
            raise ValueError(f"Unknown eval deformation stage: {stage_name}")

        # SPACES: FRAME-OUTER, VIEW-INNER.
        #
        # This loop used to be view-outer, which re-ran the entire deformation --
        # MuJoCo FK plus the Gaussian transform, produced by ``stage_iter`` -- once per
        # view. Measured with the deform/render split below, that deform is 50-53% of a
        # render, so rendering an episode's two cameras cost 2*(deform + render) when it
        # need only cost deform + 2*render: about 26% of the pair.
        #
        # Deforming once and rasterising every view from the same frame is exact, not an
        # approximation: the deformed Gaussians depend on the joint trajectory alone,
        # never on the camera. Per-view state (output dir, camera matrices, resolution,
        # skip/rendered counters) simply moves inside.
        view_items = list(view_specs.items())
        for view_name, view_spec in view_items:
            os.makedirs(os.path.join(outpath, view_name), exist_ok=True)
        for stage_name in stages:
            rendered_count = {v: 0 for v, _ in view_items}
            skipped_count = {v: 0 for v, _ in view_items}
            stage_iter = make_stage_iter(stage_name)
            progress = tqdm.tqdm(
                total=expected_stage_outputs(stage_name),
                desc=f"eval/{'+'.join(v for v, _ in view_items)}/{stage_name}",
                unit="frame",
                file=sys.stdout,
                dynamic_ncols=True,
                mininterval=0.5,
            )
            # Split the per-frame cost into DEFORM (what stage_iter produces, now
            # amortised over every view) and RENDER (rasterise + GPU->CPU copy + PNG
            # encode/write, still per view).
            import time as _t_mod
            _t_deform = _t_render = 0.0
            _t_prev = _t_mod.perf_counter()
            with progress:
                for stage_step, (xyz_out, opacities_out, scales_out, fextra_out, rots_out, fdc_out, _sem_out) in enumerate(
                    stage_iter
                ):
                    _now = _t_mod.perf_counter(); _t_deform += _now - _t_prev; _t_prev = _now
                    if stage_step % render_frame_stride != 0:
                        continue
                    output_step = stage_step // render_frame_stride
                    if render_max_frames_per_stage and output_step >= render_max_frames_per_stage:
                        break

                    if stage_name == "static_robot_frame":
                        filename = "static_robot_frame.png"
                    else:
                        filename = f"{stage_name}_step{output_step:03d}.png"

                    # Skip only when EVERY view already has this frame; otherwise the
                    # frame is still needed and the deform has to happen anyway.
                    todo_views = [
                        (v, spec) for v, spec in view_items
                        if not (render_skip_existing
                                and os.path.exists(os.path.join(outpath, v, filename)))
                    ]
                    if not todo_views:
                        for v, _ in view_items:
                            skipped_count[v] += 1
                        progress.update(1)
                        progress.set_postfix(rendered=sum(rendered_count.values()),
                                             skipped=sum(skipped_count.values()))
                        continue
                    for v, _ in view_items:
                        if not any(v == tv for tv, _ in todo_views):
                            skipped_count[v] += 1

                    # Convert the deformed frame ONCE, then rasterise it per view.
                    xyz_render, fextra_render, rots_render, scales_render = stage_output_to_render_frame(
                        xyz_out,
                        fextra_out,
                        rots_out,
                        scales_out,
                        fdc_out,
                    )
                    _now = _t_mod.perf_counter(); _t_prev = _now   # setup counted as deform
                    for view_name, view_spec in todo_views:
                        self.render_step(
                            xyz_render,
                            rots_render,
                            scales_render,
                            opacities_out,
                            fdc_out,
                            fextra_render,
                            device,
                            view_spec["camtoworlds"],
                            view_spec["Ks"],
                            view_spec["width"],
                            view_spec["height"],
                            view_spec["masks"],
                            cfg,
                            stage_name,
                            output_step,
                            frame=output_step,
                            out_path=os.path.join(outpath, view_name),
                            filename=filename,
                        )
                        rendered_count[view_name] += 1
                    _now = _t_mod.perf_counter(); _t_render += _now - _t_prev; _t_prev = _now
                    progress.update(1)
                    progress.set_postfix(rendered=sum(rendered_count.values()),
                                         skipped=sum(skipped_count.values()))
            _tot = _t_deform + _t_render
            _nv = max(1, len(view_items))
            print(f"[spaces-split] views={'+'.join(v for v, _ in view_items)} "
                  f"stage={stage_name} deform={_t_deform:.1f}s render={_t_render:.1f}s "
                  f"({100 * _t_deform / max(_tot, 1e-9):.0f}% deform) "
                  f"frames={sum(rendered_count.values())} over {_nv} view(s); "
                  f"deform amortised {_nv}x", flush=True)
            for _v, _ in view_items:
                print(f"[eval/{_v}/{stage_name}] rendered {rendered_count[_v]} frames, "
                      f"skipped {skipped_count[_v]}", flush=True)

    def _get_eval_render_dataset(self):
        parser = self.parser
        if parser is None:
            raise ValueError("Dataset camera rendering requires --data-dir.")
        render_dataset = Dataset(parser, split="train", patch_size=None, load_depths=False)
        render_dataset.indices = np.arange(len(parser.image_names))
        return render_dataset

    def _parse_render_camera_indices(self, render_dataset) -> List[int]:
        requested = str(getattr(self.cfg, "render_camera_indices", "")).strip()
        if not requested:
            requested = str(int(getattr(self.cfg, "fixed_camera_index", 0)))
        if requested.lower() in {"all", "*"}:
            return list(range(len(render_dataset)))

        indices: List[int] = []
        for token in requested.split(","):
            token = token.strip()
            if not token:
                continue
            if "-" in token:
                start_text, end_text = token.split("-", 1)
                start = int(start_text)
                end = int(end_text)
                step = 1 if end >= start else -1
                indices.extend(range(start, end + step, step))
            else:
                indices.append(int(token))

        if not indices:
            raise ValueError("render_camera_indices did not contain any valid indices.")
        for index in indices:
            if index < 0 or index >= len(render_dataset):
                raise ValueError(
                    f"render_camera_indices contains {index}, but selected dataset split has "
                    f"{len(render_dataset)} frames."
                )
        return indices

    def _dataset_camera_spec(self, render_dataset, index: int, device: str):
        data = render_dataset[index]
        image = data["image"]
        height, width = image.shape[:2]
        return {
            "camtoworlds": data["camtoworld"].to(device).view(1, 4, 4),
            "Ks": data["K"].to(device).view(1, 3, 3),
            "width": int(width),
            "height": int(height),
            "masks": None,
        }

    def _select_eval_render_camera_specs(self, render_dataset, device: str):
        source = str(getattr(self.cfg, "render_camera_source", "dataset")).strip().lower()
        if source == "dataset":
            if render_dataset is None:
                raise ValueError("Dataset camera rendering requires --data-dir.")
            specs = {}
            for index in self._parse_render_camera_indices(render_dataset):
                specs[f"camera_{index:06d}"] = self._dataset_camera_spec(render_dataset, index, device)
            return specs
        if source == "fixed":
            sample_spec = None
            if render_dataset is not None:
                sample_index = int(getattr(self.cfg, "fixed_camera_index", 0))
                if sample_index < 0 or sample_index >= len(render_dataset):
                    raise ValueError(
                        f"fixed_camera_index {sample_index} is outside selected dataset split with "
                        f"{len(render_dataset)} frames."
                    )
                sample_spec = self._dataset_camera_spec(render_dataset, sample_index, device)
            return {
                view_name: self._fixed_camera_spec_from_config(view_name, view_config, sample_spec, device)
                for view_name, view_config in self._select_eval_render_view_configs().items()
            }
        raise ValueError(f"Unknown render_camera_source: {source}")

    def _render_camera_config_path(self) -> str:
        raw_path = getattr(self.cfg, "render_camera_config", None)
        if raw_path is None or not str(raw_path).strip():
            raise ValueError("--render-camera-config is required when --render-camera-source fixed.")
        path = str(raw_path).strip()
        if not path:
            raise ValueError("render_camera_config cannot be empty.")
        return path

    def _load_render_camera_config(self) -> dict:
        path = self._render_camera_config_path()
        cache = getattr(self, "_render_camera_config_cache", None)
        if cache is not None and cache[0] == path:
            return cache[1]
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Render camera config not found: {path}. "
                "Pass --render-camera-config with a valid JSON file."
            )
        with open(path, "r", encoding="utf-8") as f:
            config = json.load(f)
        if not isinstance(config, dict):
            raise ValueError(f"Render camera config must be a JSON object: {path}")
        self._render_camera_config_cache = (path, config)
        return config

    def _camera_matrix_to_tensor(self, name: str, matrix, device: str) -> Tensor:
        arr = np.asarray(matrix, dtype=np.float32)
        if arr.shape == (1, 4, 4):
            arr = arr[0]
        if arr.shape != (4, 4):
            raise ValueError(f"Camera '{name}' must be a 4x4 camtoworld matrix, got shape {arr.shape}.")
        return torch.as_tensor(arr, dtype=torch.float32, device=device).view(1, 4, 4)

    def _camera_intrinsics_to_tensor(self, name: str, matrix, device: str) -> Tensor:
        arr = np.asarray(matrix, dtype=np.float32)
        if arr.shape == (1, 3, 3):
            arr = arr[0]
        if arr.shape != (3, 3):
            raise ValueError(f"Camera '{name}' K must be a 3x3 intrinsic matrix, got shape {arr.shape}.")
        return torch.as_tensor(arr, dtype=torch.float32, device=device).view(1, 3, 3)

    def _camera_view_camtoworld(self, name: str, view_config):
        if isinstance(view_config, dict):
            for key in ("camtoworld", "c2w", "matrix"):
                if key in view_config:
                    return view_config[key]
            raise ValueError(f"Camera '{name}' config must contain 'camtoworld', 'c2w', or 'matrix'.")
        return view_config

    def _get_eval_render_view_configs(self) -> Dict[str, object]:
        config = self._load_render_camera_config()
        views = config.get("views")
        if not isinstance(views, dict) or not views:
            raise ValueError(
                f"Render camera config {self._render_camera_config_path()} must contain a non-empty 'views' object."
            )
        return {str(name): view_config for name, view_config in views.items()}

    def _get_eval_render_views(self, device: str) -> Dict[str, Tensor]:
        return {
            name: self._camera_matrix_to_tensor(
                name,
                self._camera_view_camtoworld(name, view_config),
                device,
            )
            for name, view_config in self._get_eval_render_view_configs().items()
        }

    def _select_eval_render_view_configs(self) -> Dict[str, object]:
        view_configs = self._get_eval_render_view_configs()
        requested = getattr(self.cfg, "render_views", "view1,view2")
        if requested.strip().lower() in {"all", "*"}:
            return view_configs

        names = [name.strip() for name in requested.split(",") if name.strip()]
        if not names:
            names = ["view1", "view2"]

        unknown = [name for name in names if name not in view_configs]
        if unknown:
            raise ValueError(
                f"Unknown render view(s): {unknown}. Available views: {sorted(view_configs)}"
            )
        return {name: view_configs[name] for name in names}

    def _select_eval_render_views(self, device: str) -> Dict[str, Tensor]:
        return {
            name: self._camera_matrix_to_tensor(
                name,
                self._camera_view_camtoworld(name, view_config),
                device,
            )
            for name, view_config in self._select_eval_render_view_configs().items()
        }

    def _fixed_camera_spec_from_config(self, name: str, view_config, sample_spec, device: str):
        camtoworlds = self._camera_matrix_to_tensor(
            name,
            self._camera_view_camtoworld(name, view_config),
            device,
        )
        Ks = sample_spec["Ks"] if sample_spec is not None else None
        width = sample_spec["width"] if sample_spec is not None else None
        height = sample_spec["height"] if sample_spec is not None else None
        masks = sample_spec["masks"] if sample_spec is not None else None

        if isinstance(view_config, dict):
            if "K" in view_config:
                Ks = self._camera_intrinsics_to_tensor(name, view_config["K"], device)
            if "width" in view_config:
                width = int(view_config["width"])
            if "height" in view_config:
                height = int(view_config["height"])
            if masks is not None and (width != sample_spec["width"] or height != sample_spec["height"]):
                masks = None

        if Ks is None or width is None or height is None:
            raise ValueError(
                f"Fixed camera '{name}' must provide K, width and height when --data-dir is omitted."
            )
        if width <= 0 or height <= 0:
            raise ValueError(f"Fixed camera '{name}' has invalid resolution {width}x{height}.")

        return {
            "camtoworlds": camtoworlds,
            "Ks": Ks,
            "width": width,
            "height": height,
            "masks": masks,
        }

    def _filter_semantic_subset(
        self,
        xyz,
        features_dc,
        features_extra,
        opacities,
        scales,
        rots,
        semantic_id,
        keep_ids,
    ):
        keep_ids = np.asarray(keep_ids)
        mask = np.isin(semantic_id.reshape(-1).astype(np.int32), keep_ids)
        return (
            xyz[mask],
            features_dc[mask],
            features_extra[mask],
            opacities[mask],
            scales[mask],
            rots[mask],
            semantic_id[mask],
        )

    @staticmethod
    def _quat_wxyz_to_matrix(quat) -> np.ndarray:
        q = np.asarray(quat, dtype=np.float64)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        w, x, y, z = q
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )

    def _load_semantic_coordinate_bridge(self):
        stats_path = getattr(self.cfg, "semantic_transform_stats", None)
        if not stats_path:
            return None
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        transform = stats.get("transform")
        if transform is None:
            raise ValueError(f"{stats_path} does not contain a 'transform' entry.")
        scale = float(transform["scale"])
        rotation = self._quat_wxyz_to_matrix(transform["rotation_quat"]).astype(np.float32)
        translation = np.asarray(transform["translation"], dtype=np.float32)
        if scale <= 0:
            raise ValueError(f"semantic transform scale must be positive, got {scale}")
        print(
            "Using semantic coordinate bridge: "
            f"{stats_path}, scale={scale:.6f}, translation={translation.tolist()}"
        )
        return {"scale": scale, "rotation": rotation, "translation": translation}

    @staticmethod
    def _rotate_quaternions_np(rots: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        if rots.shape[0] == 0:
            return rots
        rot_tensor = torch.as_tensor(rotation, dtype=torch.float32)
        quat_tensor = torch.as_tensor(rots, dtype=torch.float32)
        rot_mats = quaternion_to_matrix(quat_tensor)
        transformed = torch.matmul(rot_tensor[None, :, :], rot_mats)
        return matrix_to_quaternion(transformed).cpu().numpy()

    @staticmethod
    def _rotate_sh_np(features_extra: np.ndarray, features_dc: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        if features_extra.shape[0] == 0:
            return features_extra
        return sh_rotation_torch(
            torch.as_tensor(features_extra, dtype=torch.float32),
            torch.as_tensor(features_dc, dtype=torch.float32),
            torch.as_tensor(rotation, dtype=torch.float32),
        ).cpu().numpy()

    def _scene_to_robot_frame(
        self,
        xyz: np.ndarray,
        features_dc: np.ndarray,
        features_extra: np.ndarray,
        scales: np.ndarray,
        rots: np.ndarray,
        bridge,
    ):
        rotation = bridge["rotation"]
        scale = bridge["scale"]
        translation = bridge["translation"]
        xyz_robot = ((xyz.astype(np.float32) - translation) @ rotation) / scale
        log_scale = np.float32(np.log(scale))
        scales_robot = scales.astype(np.float32) - log_scale
        rots_robot = self._rotate_quaternions_np(rots, rotation.T)
        if bool(getattr(self.cfg, "render_bridge_rotate_sh", False)):
            fextra_robot = self._rotate_sh_np(features_extra, features_dc, rotation.T)
        else:
            fextra_robot = features_extra
        return xyz_robot, fextra_robot, scales_robot, rots_robot

    def _robot_to_scene_frame(
        self,
        xyz: np.ndarray,
        fextra: np.ndarray,
        rots: np.ndarray,
        scales: np.ndarray,
        fdc: np.ndarray,
        bridge,
    ):
        rotation = bridge["rotation"]
        scale = bridge["scale"]
        translation = bridge["translation"]
        xyz_scene = scale * (xyz.astype(np.float32) @ rotation.T) + translation
        log_scale = np.float32(np.log(scale))
        scales_scene = scales.astype(np.float32) + log_scale
        rots_scene = self._rotate_quaternions_np(rots, rotation)
        if bool(getattr(self.cfg, "render_bridge_rotate_sh", False)):
            fextra_scene = self._rotate_sh_np(fextra, fdc, rotation)
        else:
            fextra_scene = fextra
        return xyz_scene, fextra_scene, rots_scene, scales_scene

    def _write_robot_frame_ply(
        self,
        xyz: np.ndarray,
        features_dc: np.ndarray,
        features_extra: np.ndarray,
        opacities: np.ndarray,
        scales: np.ndarray,
        rots: np.ndarray,
        semantic_id: np.ndarray,
        path: str,
    ) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_ply_sam(
            xyz.astype(np.float32),
            features_dc.astype(np.float32),
            features_extra.astype(np.float32),
            opacities.astype(np.float32),
            semantic_id.astype(np.float32),
            scales.astype(np.float32),
            rots.astype(np.float32),
            path,
        )
        print(f"Wrote robot-frame semantic PLY: {path}")

    @torch.no_grad()
    def render_traj(self, step: int):
        """Entry for trajectory rendering."""
        print("Running trajectory rendering...")
        cfg = self.cfg
        device = self.device

        camtoworlds_all = self.parser.camtoworlds[5:-5]
        if cfg.render_traj_path == "interp":
            camtoworlds_all = generate_interpolated_path(
                camtoworlds_all, 1
            )  # [N, 3, 4]
        elif cfg.render_traj_path == "ellipse":
            height = camtoworlds_all[:, 2, 3].mean()
            camtoworlds_all = generate_ellipse_path_z(
                camtoworlds_all, height=height
            )  # [N, 3, 4]
        elif cfg.render_traj_path == "spiral":
            camtoworlds_all = generate_spiral_path(
                camtoworlds_all,
                bounds=self.parser.bounds * self.scene_scale,
                spiral_scale_r=self.parser.extconf["spiral_radius_scale"],
            )
        else:
            raise ValueError(
                f"Render trajectory type not supported: {cfg.render_traj_path}"
            )

        camtoworlds_all = np.concatenate(
            [
                camtoworlds_all,
                np.repeat(
                    np.array([[[0.0, 0.0, 0.0, 1.0]]]), len(camtoworlds_all), axis=0
                ),
            ],
            axis=1,
        )  # [N, 4, 4]

        camtoworlds_all = torch.from_numpy(camtoworlds_all).float().to(device)
        K = torch.from_numpy(list(self.parser.Ks_dict.values())[0]).float().to(device)
        width, height = list(self.parser.imsize_dict.values())[0]

        # save to video
        video_dir = f"{cfg.result_dir}/videos"
        os.makedirs(video_dir, exist_ok=True)
        writer = imageio.get_writer(f"{video_dir}/traj_{step}.mp4", fps=30)
        for i in tqdm.trange(len(camtoworlds_all), desc="Rendering trajectory"):
            camtoworlds = camtoworlds_all[i : i + 1]
            Ks = K[None]

            renders, _, _ = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB+ED",
            )  # [1, H, W, 4]
            colors = torch.clamp(renders[..., 0:3], 0.0, 1.0)  # [1, H, W, 3]
            depths = renders[..., 3:4]  # [1, H, W, 1]
            depths = (depths - depths.min()) / (depths.max() - depths.min())
            canvas_list = [colors, depths.repeat(1, 1, 1, 3)]

            # write images
            canvas = torch.cat(canvas_list, dim=2).squeeze(0).cpu().numpy()
            canvas = (canvas * 255).astype(np.uint8)
            writer.append_data(canvas)
        writer.close()
        print(f"Video saved to {video_dir}/traj_{step}.mp4")


    @torch.no_grad()
    def _viewer_render_fn(
        self, camera_state: nerfview.CameraState, img_wh: Tuple[int, int]
    ):
        """Callable function for the viewer."""
        W, H = img_wh
        c2w = camera_state.c2w
        K = camera_state.get_K(img_wh)
        c2w = torch.from_numpy(c2w).float().to(self.device)
        K = torch.from_numpy(K).float().to(self.device)

        render_colors, _, _ = self.rasterize_splats(
            camtoworlds=c2w[None],
            Ks=K[None],
            width=W,
            height=H,
            sh_degree=self.cfg.sh_degree,  # active all SH degrees
            radius_clip=3.0,  # skip GSs that have small image radius (in pixels)
        )  # [1, H, W, 3]
        return render_colors[0].cpu().numpy()
