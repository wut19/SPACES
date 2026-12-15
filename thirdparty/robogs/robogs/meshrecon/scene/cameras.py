#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import os
from PIL import Image
from utils.general_utils import PILtoTorch
from utils.graphics_utils import getWorld2View2, getProjectionMatrixShift, generate_K

class Camera(nn.Module):
    def __init__(self, colmap_id, R, T, FoVx, FoVy, image, gt_alpha_mask,
                 image_name, uid, principal_point_ndc, normal=None,
                 image_path=None, mask_path=None, normal_path=None,
                 resolution=None, lazy_load_images=False,
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device = "cuda"
                 ):
        super(Camera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name
        self.image_path = image_path
        self.mask_path = mask_path
        self.normal_path = normal_path
        self.lazy_load_images = lazy_load_images
        self.depth_prior = None
        self.depth_mask = None

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device" )
            self.data_device = torch.device("cuda")

        if self.lazy_load_images:
            if resolution is None:
                raise ValueError("resolution is required when lazy_load_images=True")
            self.image_width = resolution[0]
            self.image_height = resolution[1]
            self.original_image = None
            self.gt_alpha_mask = None
            self.normal_prior = None
            self.normal_mask = None
        else:
            self.original_image = image.clamp(0.0, 1.0).cpu()
            if normal is not None:
                self.normal_prior, self.normal_mask = self._normalize_normal(normal.cpu())
            else:
                self.normal_prior = None
                self.normal_mask = None
            self.image_width = self.original_image.shape[2]
            self.image_height = self.original_image.shape[1]

            if gt_alpha_mask is not None:
                self.gt_alpha_mask = self._prepare_mask(gt_alpha_mask)
                self.original_image *= self.gt_alpha_mask
            else:
                self.gt_alpha_mask = torch.ones((1, self.image_height, self.image_width), device="cpu")

        self.K = generate_K(fovX=self.FoVx, fovY=self.FoVy, width=self.image_width, height=self.image_height, principal_point_ndc=principal_point_ndc).to(self.data_device).to(torch.float32)

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda()
        self.projection_matrix = getProjectionMatrixShift(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy, width=self.image_width, height=self.image_height, principal_point_ndc=principal_point_ndc).transpose(0,1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

    def _prepare_mask(self, mask):
        mask = mask.clamp(0.0, 1.0).cpu()
        if mask.shape[0] > 1:
            mask = mask[:1]
        return mask

    def _normalize_normal(self, normal):
        normal_norm = torch.norm(normal, dim=0, keepdim=True)
        normal_mask = ~((normal_norm > 1.1) | (normal_norm < 0.9))
        return normal / normal_norm, normal_mask

    def _load_image_and_mask_cpu(self):
        if self.image_path is None:
            raise ValueError("image_path is required for on-demand image loading")

        with Image.open(self.image_path) as image:
            bands = image.split()
            if len(bands) > 3:
                original_image = torch.cat([PILtoTorch(im, (self.image_width, self.image_height)) for im in bands[:3]], dim=0)
                alpha_mask = PILtoTorch(bands[3], (self.image_width, self.image_height))
            else:
                original_image = PILtoTorch(image, (self.image_width, self.image_height))
                if self.mask_path:
                    with Image.open(self.mask_path) as mask_image:
                        alpha_mask = PILtoTorch(mask_image, (self.image_width, self.image_height))
                else:
                    alpha_mask = torch.ones((1, self.image_height, self.image_width), device="cpu")

        alpha_mask = self._prepare_mask(alpha_mask)
        return original_image.clamp(0.0, 1.0) * alpha_mask, alpha_mask

    def _load_normal_prior_cpu(self):
        if self.normal_path is None:
            return None, None

        if self.normal_path.endswith(".npy"):
            normal = torch.tensor(np.load(self.normal_path))
            normal = - (normal * 2 - 1)
            normal = F.interpolate(normal.unsqueeze(0), size=(self.image_height, self.image_width), mode='bicubic').squeeze(0)
        elif self.normal_path.endswith((".png", ".jpg", ".jpeg")):
            with Image.open(self.normal_path) as normal_image:
                normal = PILtoTorch(normal_image, (self.image_width, self.image_height))[:3]
            normal = - (normal * 2 - 1)
        else:
            return None, None

        normal = normal.permute(1, 2, 0) @ (torch.tensor(np.linalg.inv(self.R)).float())
        normal = normal.permute(2, 0, 1)
        return self._normalize_normal(normal)

    def get_image_and_mask(self, device):
        if self.lazy_load_images:
            image, alpha_mask = self._load_image_and_mask_cpu()
        else:
            image, alpha_mask = self.original_image, self.gt_alpha_mask
        return image.to(device, non_blocking=True), alpha_mask.to(device, non_blocking=True)

    def get_image(self, device):
        image, _ = self.get_image_and_mask(device)
        return image

    def get_alpha_mask(self, device):
        _, alpha_mask = self.get_image_and_mask(device)
        return alpha_mask

    def get_normal_prior(self, device):
        if self.lazy_load_images:
            normal_prior, normal_mask = self._load_normal_prior_cpu()
        else:
            normal_prior, normal_mask = self.normal_prior, self.normal_mask
        if normal_prior is None:
            return None, None
        return normal_prior.to(device, non_blocking=True), normal_mask.to(device, non_blocking=True)

class MiniCam:
    def __init__(self, width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform):
        self.image_width = width
        self.image_height = height
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3][:3]
