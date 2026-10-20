import os
import random
from pathlib import Path

import json
import sys
import hydra
import h5py
from dacite import from_dict
from tqdm import tqdm

import numpy as np
import torch
import torch.optim as optim
from omegaconf import OmegaConf
from torch.utils.data.sampler import BatchSampler, RandomSampler
from typing import Dict, List, Literal, Optional, Union

from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel

from geohat.policy.model import GeoHAT
from geohat.utils import IterationBasedBatchSampler, worker_init_fn, load_pose_limits, normalize, get_pointmaps
from mshab.utils.array import to_tensor
from mshab.utils.dataset import ClosableDataLoader, ClosableDataset
from mshab.utils.time import NonOverlappingTimeProfiler


import logging
from datetime import datetime

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    print("Warning: tensorboard not installed, logging to tensorboard disabled")


def recursive_h5py_to_numpy(h5py_obs, slice=None):
    if isinstance(h5py_obs, h5py.Group) or isinstance(h5py_obs, dict):
        return dict(
            (k, recursive_h5py_to_numpy(h5py_obs[k], slice)) for k in h5py_obs.keys()
        )
    if isinstance(h5py_obs, list):
        return [recursive_h5py_to_numpy(x, slice) for x in h5py_obs]
    if isinstance(h5py_obs, tuple):
        return tuple(recursive_h5py_to_numpy(x, slice) for x in h5py_obs)
    if slice is not None:
        return h5py_obs[slice]
    return h5py_obs[:]


class Dataset(ClosableDataset):  # Load everything into memory
    def __init__(
        self,
        data_path,
        obs_horizon,
        pred_horizon,
        control_mode,
        trajs_per_obj="all",
        max_image_cache_size=0,
        truncate_trajectories_at_success=False,
        scene="set_table",
    ):
        data_path = Path(data_path)
        if data_path.is_dir():
            h5_fps = [
                data_path / fp for fp in os.listdir(data_path) if fp.endswith(".h5")
            ]
        else:
            h5_fps = [data_path]

        trajectories = dict(actions=[], observations=[])
        num_cached = 0
        self.h5_files = []
        for fp_num, fp in enumerate(h5_fps):
            min_proprio, max_proprio = load_pose_limits(task_name=fp.name.split(".")[0], scene=scene)
            proprio_scale, proprio_offset = normalize(min_proprio, max_proprio)

            f = h5py.File(fp, "r")
            num_uncached_this_file = 0

            if trajs_per_obj == "all":
                keys = list(f.keys())
            else:
                keys = random.sample(list(f.keys()), k=trajs_per_obj)

            for k in tqdm(keys, desc=f"hf file {fp_num}"):
                obs, act = f[k]["obs"], f[k]["actions"][:]

                if truncate_trajectories_at_success:
                    success: List[bool] = f[k]["success"][:].tolist()
                    success_cutoff = min(success.index(True) + 1, len(success))
                    del success
                else:
                    success_cutoff = len(act)

                # NOTE (arth): we always cache state obs and actions because they take up very little memory.
                #       mostly constraints are on images, since those take up much more memory
                state_obs_list = [
                    *recursive_h5py_to_numpy(
                        obs["agent"], slice=slice(success_cutoff + 1)
                    ).values(),
                    *recursive_h5py_to_numpy(
                        obs["extra"], slice=slice(success_cutoff + 1)
                    ).values(),
                    *recursive_h5py_to_numpy(
                        obs["sensor_param"]["fetch_head"], slice=slice(success_cutoff + 1)
                    ).values(),
                    *recursive_h5py_to_numpy(
                        obs["sensor_param"]["fetch_hand"], slice=slice(success_cutoff + 1)
                    ).values(),
                ]
                indices = [0, 1, 2, 3, 4, 5, 6, 8, 9, 11]
                state_obs_list = [
                    state_obs_list[i][:, None] if len(state_obs_list[i].shape) == 1 else state_obs_list[i].reshape(state_obs_list[i].shape[0], -1) if len(state_obs_list[i].shape) == 3 else state_obs_list[i] for i in indices
                ]
                state_obs = torch.from_numpy(np.concatenate(state_obs_list, axis=1))
                # don't cut off actions in case we are able to use in place of padding
                act = torch.from_numpy(act)

                pixel_obs = dict(
                    fetch_head_rgb=obs["sensor_data"]["fetch_head"]["rgb"],
                    fetch_hand_rgb=obs["sensor_data"]["fetch_hand"]["rgb"],
                    fetch_head_depth=obs["sensor_data"]["fetch_head"]["depth"],
                    fetch_hand_depth=obs["sensor_data"]["fetch_hand"]["depth"],
                )
                if (
                    max_image_cache_size == "all"
                    or len(act) <= max_image_cache_size - num_cached
                ):
                    pixel_obs = to_tensor(
                        recursive_h5py_to_numpy(
                            pixel_obs, slice=slice(success_cutoff + 1)
                        )
                    )
                    num_cached += len(act)
                else:
                    num_uncached_this_file += len(act)

                state_obs[:, :42] = proprio_scale * state_obs[:, :42] + proprio_offset
                trajectories["actions"].append(act)
                trajectories["observations"].append(dict(state=state_obs, **pixel_obs))

            if num_uncached_this_file == 0:
                f.close()
            else:
                self.h5_files.append(f)

        # Pre-compute all possible (traj_idx, start, end) tuples, this is very specific to Diffusion Policy
        if (
            "delta_pos" in control_mode
            or control_mode == "base_pd_joint_vel_arm_pd_joint_vel"
        ):
            self.pad_action_arm = torch.zeros(
                (trajectories["actions"][0].shape[1],)
            )
            # to make the arm stay still, we pad the action with 0 in 'delta_pos' control mode
            # gripper action needs to be copied from the last action
        else:
            raise NotImplementedError(f"Control Mode {control_mode} not supported")
        self.obs_horizon, self.pred_horizon = obs_horizon, pred_horizon = (
            obs_horizon,
            pred_horizon,
        )
        self.slices = []
        num_traj = len(trajectories["actions"])
        total_transitions = 0
        for traj_idx in range(num_traj):
            # NOTE (arth): since we cut off data at first success, we might have extra actions available
            #   after the end of slice which we can use instead of hand-made padded zero actions
            L = trajectories["observations"][traj_idx]["state"].shape[0] - 1
            total_transitions += L

            # |o|o|                             observations: 2
            # | |a|a|a|a|a|a|a|a|               actions executed: 8
            # |p|p|p|p|p|p|p|p|p|p|p|p|p|p|p|p| actions predicted: 16
            pad_before = obs_horizon - 1
            # Pad before the trajectory, so the first action of an episode is in "actions executed"
            # obs_horizon - 1 is the number of "not used actions"
            pad_after = pred_horizon - obs_horizon
            # Pad after the trajectory, so all the observations are utilized in training
            # Note that in the original code, pad_after = act_horizon - 1, but I think this is not the best choice
            self.slices += [
                (traj_idx, start, start + pred_horizon)
                for start in range(-pad_before, L - pred_horizon + pad_after)
            ]  # slice indices follow convention [start, end)

        print(
            f"Total transitions: {total_transitions}, Total obs sequences: {len(self.slices)}"
        )

        self.trajectories = trajectories

    def __getitem__(self, index):
        traj_idx, start, end = self.slices[index]
        L = self.trajectories["observations"][traj_idx]["state"].shape[0] - 1

        obs_traj = self.trajectories["observations"][traj_idx]
        obs_seq = {}
        for k, v in obs_traj.items():
            obs_seq[k] = v[
                max(0, start) : start + self.obs_horizon
            ]  # start+self.obs_horizon is at least 1
            if len(obs_seq[k].shape) == 4:
                obs_seq[k] = to_tensor(obs_seq[k]).permute(0, 3, 1, 2)  # FS, D, H, W
            if start < 0:  # pad before the trajectory
                pad_obs_seq = torch.stack([obs_seq[k][0]] * abs(start), dim=0)
                obs_seq[k] = torch.cat((pad_obs_seq, obs_seq[k]), dim=0)
            # don't need to pad obs after the trajectory, see the above char drawing

        act_seq = self.trajectories["actions"][traj_idx][max(0, start) : min(L, end)]
        if start < 0:  # pad before the trajectory
            act_seq = torch.cat([act_seq[0].repeat(-start, 1), act_seq], dim=0)
        if end > L:  # pad after the trajectory
            gripper_action = act_seq[-1, 7]  # assume gripper is with pos controller
            pad_action = self.pad_action_arm.clone()
            pad_action[7] = gripper_action
            act_seq = torch.cat([act_seq, pad_action.repeat(end - L, 1)], dim=0)
            # making the robot (arm and gripper) stay still
        assert (
            obs_seq["state"].shape[0] == self.obs_horizon
            and act_seq.shape[0] == self.pred_horizon
        )
        return {
            "observations": obs_seq,
            "actions": act_seq,
        }

    def __len__(self):
        return len(self.slices)

    def close(self):
        for h5_file in self.h5_files:
            h5_file.close()


def setup_logging(log_dir: str):
    """Setup logging configuration."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


@hydra.main(
    version_base=None,
    config_path=str(Path(__file__).parent.parent.parent.joinpath('configs')),
    config_name="geohat.yaml"
)
def main(cfg):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.deterministic = cfg.algo.torch_deterministic

    assert cfg.algo.obs_horizon + cfg.algo.act_horizon - 1 <= cfg.algo.pred_horizon
    assert (
        cfg.algo.obs_horizon >= 1
        and cfg.algo.act_horizon >= 1
        and cfg.algo.pred_horizon >= 1
    )

    # NOTE (arth): maybe require cuda since we only allow gpu sim anyways
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------------------------------------------------------------------------------
    # AGENT
    # -------------------------------------------------------------------------------------------------

    print("making agent and logger...", flush=True)

    agent = GeoHAT(proprioception_dim=cfg.proprio_dim).to(device)

    optimizer = optim.AdamW(
        params=agent.parameters(),
        lr=cfg.algo.lr,
        betas=(0.95, 0.999),
        weight_decay=1e-6,
    )

    # Cosine LR schedule with linear warmup
    lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=cfg.algo.num_iterations,
    )

    # Exponential Moving Average
    # accelerates training and improves stability
    # holds a copy of the model weights
    ema = EMAModel(parameters=agent.parameters(), power=0.75)
    ema_agent = GeoHAT(proprioception_dim=cfg.proprio_dim).to(device)

    # -------------------------------------------------------------------------------------------------
    # LOGGER
    # -------------------------------------------------------------------------------------------------

    def save(save_path):
        ema.copy_to(ema_agent.parameters())
        torch.save(
            {
                "agent": agent.state_dict(),
                "ema_agent": ema_agent.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
            },
            save_path,
        )

    def load(load_path):
        checkpoint = torch.load(load_path)
        agent.load_state_dict(checkpoint["agent"])
        ema_agent.load_state_dict(checkpoint["ema_agent"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])

    logger = setup_logging(str(cfg.logger.log_dir))

    if cfg.model_ckpt is not None:
        load(cfg.model_ckpt)
        logger.info(f"load ckpt from {cfg.model_ckpt}!")

    logger.info("agent and logger made!")

    writer = SummaryWriter(log_dir=str(cfg.tensorboard_dir)) if HAS_TENSORBOARD else None

    # -------------------------------------------------------------------------------------------------
    # DATASET
    # -------------------------------------------------------------------------------------------------

    logger.info("loading dataset...")

    dataset = Dataset(
        cfg.algo.data_dir_fp,
        obs_horizon=cfg.algo.obs_horizon,
        pred_horizon=cfg.algo.pred_horizon,
        control_mode="pd_joint_delta_pos",
        trajs_per_obj=cfg.algo.trajs_per_obj,
        max_image_cache_size=cfg.algo.max_image_cache_size,
        truncate_trajectories_at_success=cfg.algo.truncate_trajectories_at_success,
        scene=cfg.task,
    )
    sampler = RandomSampler(dataset, replacement=False)
    batch_sampler = BatchSampler(
        sampler, batch_size=cfg.algo.batch_size, drop_last=True
    )
    batch_sampler = IterationBasedBatchSampler(batch_sampler, cfg.algo.num_iterations)
    train_dataloader = ClosableDataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=cfg.algo.num_dataload_workers,
        worker_init_fn=lambda worker_id: worker_init_fn(worker_id, base_seed=cfg.seed),
        pin_memory=True,
        persistent_workers=(cfg.algo.num_dataload_workers > 0),
    )

    logger.info("dataset loaded!")

    # -------------------------------------------------------------------------------------------------
    # STARTING
    # -------------------------------------------------------------------------------------------------

    iteration = 0
    logger_start_log_step = cfg.logger.last_log_step + 1 if cfg.logger.last_log_step > 0 else 0

    def check_freq(freq):
        return (iteration + 1) % freq == 0

    agent.train()

    timer = NonOverlappingTimeProfiler()

    for iteration, data_batch in tqdm(
        enumerate(train_dataloader),
        initial=logger_start_log_step,
        total=cfg.algo.num_iterations,
    ):
        data_batch = to_tensor(data_batch, device=device, dtype=torch.float)
        if iteration + logger_start_log_step > cfg.algo.num_iterations:
            break

        head_rgb_batch = data_batch["observations"]["fetch_head_rgb"]
        head_depth_batch = data_batch["observations"]["fetch_head_depth"].squeeze(1).permute(0, 2, 3, 1)
        head_intrinsic_batch = data_batch["observations"]["state"][:, 0, 54:63].reshape(-1, 3, 3)

        hand_rgb_batch = data_batch["observations"]["fetch_hand_rgb"]
        hand_depth_batch = data_batch["observations"]["fetch_hand_depth"].squeeze(1).permute(0, 2, 3, 1)
        hand_intrinsic_batch = data_batch["observations"]["state"][:, 0, 75:84].reshape(-1, 3, 3)

        rgb_batch = torch.cat([head_rgb_batch, hand_rgb_batch], dim=1) / 255.0
        fetch_head_pointmaps = get_pointmaps(head_depth_batch, head_intrinsic_batch).permute(0, 3, 1, 2).unsqueeze(1)
        fetch_hand_pointmaps = get_pointmaps(hand_depth_batch, hand_intrinsic_batch).permute(0, 3, 1, 2).unsqueeze(1)
        pointmap_batch = torch.cat([fetch_head_pointmaps, fetch_hand_pointmaps], dim=1)
        proprioception_batch = data_batch["observations"]["state"][:, :, :cfg.proprio_dim]
        act_batch = data_batch["actions"]

        total_loss, arm_loss, base_loss = agent.compute_loss(
            input_imgs=rgb_batch,
            input_pointmaps=pointmap_batch,
            proprioception=proprioception_batch,
            actions=act_batch,
        )

        if writer is not None:
            writer.add_scalar('Loss/total', total_loss, iteration)
            writer.add_scalar('Loss/arm', arm_loss, iteration)
            writer.add_scalar('Loss/base', base_loss, iteration)

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        lr_scheduler.step()

        ema.step(agent.parameters())

        logger.info(f"losses: {total_loss.item()}")
        logger.info(f"charts: learning_rate={optimizer.param_groups[0]['lr']}")
        timer.end(key="train")

        if check_freq(cfg.algo.save_freq):
            os.makedirs(Path(cfg.model_path) / cfg.task, exist_ok=True)
            if cfg.algo.save_backup_ckpts:
                save(Path(cfg.model_path) / cfg.task / f"{iteration + cfg.logger.last_log_step}_ckpt.pt")
            timer.end(key="checkpoint")

    train_dataloader.close()
    if writer is not None:
        writer.close()

if __name__ == "__main__":
    main()
