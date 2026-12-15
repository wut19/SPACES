# This file is derived from ProPainter (https://github.com/sczhou/ProPainter) and is
# licensed under ProPainter's S-Lab License 1.0, not under the Apache-2.0 license of the
# rest of SPACES (see THIRD_PARTY_NOTICES.md):
#
#   S-Lab License 1.0
#
#   Copyright 2023 S-Lab
#
#   Redistribution and use for non-commercial purpose in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
#   1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
#   2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
#   3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.\
#   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#   4. In the event that redistribution and/or use for commercial purpose in source or binary forms, with or without modification is required, please contact the contributor(s) of the work.
"""
In-process, **load-once** ProPainter engine.

The vendored ``thirdparty/ProPainter/inference_propainter.py`` builds its three
models (RAFT, recurrent flow completion, InpaintGenerator) and runs the whole
inference inside its ``__main__`` block, so it can only be used as a fresh
subprocess (reloading weights every call). This module re-exposes that pipeline
as a class that loads the models **once** and inpaints many videos, and accepts
**in-memory masks** (so a fused SAM3->ProPainter worker can skip the PNG
round-trip).

The vendored script is imported for its model classes + IO helpers and is left
**unmodified**, so the default subprocess path (``propainter_pipeline``) is
unaffected. The inference logic here mirrors that script closely.

⚠️  GPU path: this needs the ProPainter runtime (torch + the vendored ``model/``
package) and a CUDA GPU. It is exercised by the SPACES env, not by the CPU test
suite — validate numerically there before relying on it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np


def _ensure_propainter_on_path(propainter_dir: Path) -> None:
    p = str(propainter_dir)
    if p not in sys.path:
        sys.path.insert(0, p)


class ProPainterEngine:
    """Load ProPainter's models once; inpaint many videos with in-memory masks."""

    def __init__(self, propainter_dir: str | Path, device: Optional[str] = None,
                 use_half: bool = False):
        import torch

        self.propainter_dir = Path(propainter_dir).expanduser().resolve()
        script = self.propainter_dir / "inference_propainter.py"
        if not script.is_file():
            raise FileNotFoundError(f"ProPainter not found at {script}")
        _ensure_propainter_on_path(self.propainter_dir)

        # Import inside the ProPainter dir so its ``model``/``core`` packages resolve.
        import os
        cwd = os.getcwd()
        os.chdir(self.propainter_dir)
        try:
            from model.modules.flow_comp_raft import RAFT_bi
            from model.recurrent_flow_completion import RecurrentFlowCompleteNet
            from model.propainter import InpaintGenerator
            from model.misc import get_device
            from utils.download_util import load_file_from_url

            self.device = torch.device(device) if device else get_device()
            self.use_half = bool(use_half) and self.device != torch.device("cpu")
            url = "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/"

            ckpt = load_file_from_url(url=url + "raft-things.pth", model_dir="weights",
                                      progress=True, file_name=None)
            self.fix_raft = RAFT_bi(ckpt, self.device)

            ckpt = load_file_from_url(url=url + "recurrent_flow_completion.pth",
                                      model_dir="weights", progress=True, file_name=None)
            self.fix_flow_complete = RecurrentFlowCompleteNet(ckpt)
            for p in self.fix_flow_complete.parameters():
                p.requires_grad = False
            self.fix_flow_complete.to(self.device).eval()

            ckpt = load_file_from_url(url=url + "ProPainter.pth", model_dir="weights",
                                      progress=True, file_name=None)
            self.model = InpaintGenerator(model_path=ckpt).to(self.device).eval()

            if self.use_half:
                self.fix_flow_complete = self.fix_flow_complete.half()
                self.model = self.model.half()
        finally:
            os.chdir(cwd)

    # ── mask preparation (mirrors inference_propainter.read_mask, but from arrays) ──
    @staticmethod
    def _prepare_masks(mask_arrays: list[np.ndarray], size, flow_dilate: int, dilate: int):
        """From per-frame binary/greyscale mask arrays, build (flow_masks,
        masks_dilated) as PIL images, replicating the vendored dilation."""
        import scipy.ndimage
        from PIL import Image

        flow_masks, masks_dilated = [], []
        for m in mask_arrays:
            img = Image.fromarray(np.asarray(m).astype(np.uint8))
            if size is not None:
                img = img.resize(size, Image.NEAREST)
            arr = np.array(img.convert("L"))
            if flow_dilate > 0:
                fm = scipy.ndimage.binary_dilation(arr, iterations=flow_dilate).astype(np.uint8)
            else:
                fm = (arr > 0).astype(np.uint8)
            flow_masks.append(Image.fromarray(fm * 255))
            if dilate > 0:
                dm = scipy.ndimage.binary_dilation(arr, iterations=dilate).astype(np.uint8)
            else:
                dm = (arr > 0).astype(np.uint8)
            masks_dilated.append(Image.fromarray(dm * 255))
        return flow_masks, masks_dilated

    def inpaint(self, frames_pil, mask_arrays: list[np.ndarray], *,
                height: int = -1, width: int = -1, resize_ratio: float = 1.0,
                mask_dilation: int = 8, ref_stride: int = 10,
                neighbor_length: int = 10, subvideo_length: int = 80,
                raft_iter: int = 32) -> tuple[list[np.ndarray], float, tuple]:
        """Inpaint ``frames_pil`` (list of PIL RGB) given per-frame ``mask_arrays``.

        Returns ``(comp_frames_bgr_or_rgb, out_size)`` — actually
        ``(comp_frames, out_size)`` where comp_frames are HxWx3 uint8 RGB at
        ``out_size``. Mirrors the vendored inference block."""
        import torch
        from core.utils import to_tensors  # ProPainter helper

        # resize (multiple of 8), mirroring inference_propainter.resize_frames
        out_size = frames_pil[0].size
        if width != -1 and height != -1:
            out_size = (width, height)
        if resize_ratio != 1.0:
            out_size = (int(resize_ratio * out_size[0]), int(resize_ratio * out_size[1]))
        process_size = (out_size[0] - out_size[0] % 8, out_size[1] - out_size[1] % 8)
        if process_size != frames_pil[0].size:
            frames_pil = [f.resize(process_size) for f in frames_pil]
        w, h = process_size

        flow_masks, masks_dilated = self._prepare_masks(
            mask_arrays, process_size, mask_dilation, mask_dilation)
        # replicate a single mask over the clip length if needed
        if len(flow_masks) == 1:
            flow_masks = flow_masks * len(frames_pil)
            masks_dilated = masks_dilated * len(frames_pil)

        frames_inp = [np.array(f).astype(np.uint8) for f in frames_pil]
        frames = to_tensors()(frames_pil).unsqueeze(0) * 2 - 1
        flow_masks_t = to_tensors()(flow_masks).unsqueeze(0)
        masks_dilated_t = to_tensors()(masks_dilated).unsqueeze(0)
        frames = frames.to(self.device)
        flow_masks_t = flow_masks_t.to(self.device)
        masks_dilated_t = masks_dilated_t.to(self.device)

        video_length = frames.size(1)
        with torch.no_grad():
            if frames.size(-1) <= 640:
                short_clip_len = 12
            elif frames.size(-1) <= 720:
                short_clip_len = 8
            elif frames.size(-1) <= 1280:
                short_clip_len = 4
            else:
                short_clip_len = 2

            if frames.size(1) > short_clip_len:
                gf, gb = [], []
                for f in range(0, video_length, short_clip_len):
                    end_f = min(video_length, f + short_clip_len)
                    if f == 0:
                        flows_f, flows_b = self.fix_raft(frames[:, f:end_f], iters=raft_iter)
                    else:
                        flows_f, flows_b = self.fix_raft(frames[:, f - 1:end_f], iters=raft_iter)
                    gf.append(flows_f); gb.append(flows_b)
                    torch.cuda.empty_cache()
                gt_flows_bi = (torch.cat(gf, dim=1), torch.cat(gb, dim=1))
            else:
                gt_flows_bi = self.fix_raft(frames, iters=raft_iter)
                torch.cuda.empty_cache()

            if self.use_half:
                frames = frames.half()
                flow_masks_t = flow_masks_t.half()
                masks_dilated_t = masks_dilated_t.half()
                gt_flows_bi = (gt_flows_bi[0].half(), gt_flows_bi[1].half())

            flow_length = gt_flows_bi[0].size(1)
            if flow_length > subvideo_length:
                pf, pb = [], []
                pad_len = 5
                for f in range(0, flow_length, subvideo_length):
                    s_f = max(0, f - pad_len)
                    e_f = min(flow_length, f + subvideo_length + pad_len)
                    pad_s = max(0, f) - s_f
                    pad_e = e_f - min(flow_length, f + subvideo_length)
                    sub, _ = self.fix_flow_complete.forward_bidirect_flow(
                        (gt_flows_bi[0][:, s_f:e_f], gt_flows_bi[1][:, s_f:e_f]),
                        flow_masks_t[:, s_f:e_f + 1])
                    sub = self.fix_flow_complete.combine_flow(
                        (gt_flows_bi[0][:, s_f:e_f], gt_flows_bi[1][:, s_f:e_f]),
                        sub, flow_masks_t[:, s_f:e_f + 1])
                    pf.append(sub[0][:, pad_s:e_f - s_f - pad_e])
                    pb.append(sub[1][:, pad_s:e_f - s_f - pad_e])
                    torch.cuda.empty_cache()
                pred_flows_bi = (torch.cat(pf, dim=1), torch.cat(pb, dim=1))
            else:
                pred_flows_bi, _ = self.fix_flow_complete.forward_bidirect_flow(gt_flows_bi, flow_masks_t)
                pred_flows_bi = self.fix_flow_complete.combine_flow(gt_flows_bi, pred_flows_bi, flow_masks_t)
                torch.cuda.empty_cache()

            masked_frames = frames * (1 - masks_dilated_t)
            subvideo_img = min(100, subvideo_length)
            if video_length > subvideo_img:
                uf, um = [], []
                pad_len = 10
                for f in range(0, video_length, subvideo_img):
                    s_f = max(0, f - pad_len)
                    e_f = min(video_length, f + subvideo_img + pad_len)
                    pad_s = max(0, f) - s_f
                    pad_e = e_f - min(video_length, f + subvideo_img)
                    b, t, _, _, _ = masks_dilated_t[:, s_f:e_f].size()
                    sub_flows = (pred_flows_bi[0][:, s_f:e_f - 1], pred_flows_bi[1][:, s_f:e_f - 1])
                    prop, upd_local = self.model.img_propagation(
                        masked_frames[:, s_f:e_f], sub_flows, masks_dilated_t[:, s_f:e_f], "nearest")
                    uf_sub = frames[:, s_f:e_f] * (1 - masks_dilated_t[:, s_f:e_f]) + \
                        prop.view(b, t, 3, h, w) * masks_dilated_t[:, s_f:e_f]
                    um_sub = upd_local.view(b, t, 1, h, w)
                    uf.append(uf_sub[:, pad_s:e_f - s_f - pad_e])
                    um.append(um_sub[:, pad_s:e_f - s_f - pad_e])
                    torch.cuda.empty_cache()
                updated_frames = torch.cat(uf, dim=1)
                updated_masks = torch.cat(um, dim=1)
            else:
                b, t, _, _, _ = masks_dilated_t.size()
                prop, upd_local = self.model.img_propagation(
                    masked_frames, pred_flows_bi, masks_dilated_t, "nearest")
                updated_frames = frames * (1 - masks_dilated_t) + prop.view(b, t, 3, h, w) * masks_dilated_t
                updated_masks = upd_local.view(b, t, 1, h, w)
                torch.cuda.empty_cache()

        ori_frames = frames_inp
        comp_frames = [None] * video_length
        neighbor_stride = neighbor_length // 2
        ref_num = subvideo_length // ref_stride if video_length > subvideo_length else -1

        from tqdm import tqdm
        for f in tqdm(range(0, video_length, neighbor_stride)):
            neighbor_ids = list(range(max(0, f - neighbor_stride),
                                      min(video_length, f + neighbor_stride + 1)))
            ref_ids = _get_ref_index(f, neighbor_ids, video_length, ref_stride, ref_num)
            sel_imgs = updated_frames[:, neighbor_ids + ref_ids, :, :, :]
            sel_masks = masks_dilated_t[:, neighbor_ids + ref_ids, :, :, :]
            sel_upd = updated_masks[:, neighbor_ids + ref_ids, :, :, :]
            sel_flows = (pred_flows_bi[0][:, neighbor_ids[:-1], :, :, :],
                         pred_flows_bi[1][:, neighbor_ids[:-1], :, :, :])
            with torch.no_grad():
                l_t = len(neighbor_ids)
                pred_img = self.model(sel_imgs, sel_flows, sel_masks, sel_upd, l_t)
                pred_img = pred_img.view(-1, 3, h, w)
                pred_img = (pred_img + 1) / 2
                pred_img = pred_img.cpu().permute(0, 2, 3, 1).numpy() * 255
                bin_masks = masks_dilated_t[0, neighbor_ids, :, :, :].cpu().permute(0, 2, 3, 1).numpy().astype(np.uint8)
                for i in range(len(neighbor_ids)):
                    idx = neighbor_ids[i]
                    img = np.array(pred_img[i]).astype(np.uint8) * bin_masks[i] \
                        + ori_frames[idx] * (1 - bin_masks[i])
                    if comp_frames[idx] is None:
                        comp_frames[idx] = img
                    else:
                        comp_frames[idx] = (comp_frames[idx].astype(np.float32) * 0.5
                                            + img.astype(np.float32) * 0.5)
                    comp_frames[idx] = comp_frames[idx].astype(np.uint8)
            torch.cuda.empty_cache()

        import cv2
        comp_frames = [cv2.resize(f, out_size) for f in comp_frames]
        return comp_frames, out_size


def _get_ref_index(mid, neighbor_ids, length, ref_stride=10, ref_num=-1):
    ref_index = []
    if ref_num == -1:
        for i in range(0, length, ref_stride):
            if i not in neighbor_ids:
                ref_index.append(i)
    else:
        start = max(0, mid - ref_stride * (ref_num // 2))
        end = min(length, mid + ref_stride * (ref_num // 2))
        for i in range(start, end, ref_stride):
            if i not in neighbor_ids:
                if len(ref_index) > ref_num:
                    break
                ref_index.append(i)
    return ref_index
