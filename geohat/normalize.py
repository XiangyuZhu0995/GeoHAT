import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np


TRUNCATE_AT_SUCCESS = True
SUBTASK_DIR_NAMES = {"pick", "place", "open", "close", "navigate"}

AGENT_NAMES = ("qpos", "qvel")
EXTRA_NAMES = (
    "tcp_pose_wrt_base",
    "obj_pose_wrt_base",
    "goal_pos_wrt_base",
    "is_grasped",
)


def find_h5_files(root: Path):
    if root.is_file() and root.suffix == ".h5":
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = [
        path
        for path in sorted(root.rglob("*.h5"))
        if ".cache" not in path.parts
    ]
    if not files:
        raise FileNotFoundError(f"No .h5 files under {root}")
    return files


def entry_key(root: Path, h5_path: Path):
    scope = root.parent if root.is_file() else root
    parent = h5_path.parent.name
    if parent in SUBTASK_DIR_NAMES and scope.name not in SUBTASK_DIR_NAMES:
        return f"{parent}_{h5_path.stem}"
    return h5_path.stem


def flatten_state_part(data):
    data = np.asarray(data)
    if data.ndim == 1:
        return data[:, None]
    return data.reshape(data.shape[0], -1)


def get_proprio_from_traj(traj):
    parts = []
    for name in AGENT_NAMES:
        state_path = f"obs/agent/{name}"
        if state_path not in traj:
            raise KeyError(f"Missing '{state_path}'")
        parts.append(flatten_state_part(traj[state_path][:]))
    for name in EXTRA_NAMES:
        state_path = f"obs/extra/{name}"
        if state_path not in traj:
            raise KeyError(f"Missing '{state_path}'")
        parts.append(flatten_state_part(traj[state_path][:]))
    return np.concatenate(parts, axis=-1).astype(np.float32, copy=False)


def get_success_cutoff(traj, action_len):
    if not TRUNCATE_AT_SUCCESS or "success" not in traj:
        return action_len
    success = np.asarray(traj["success"][:], dtype=bool)
    success_idxs = np.flatnonzero(success)
    if len(success_idxs) == 0:
        return action_len
    return min(int(success_idxs[0]) + 1, action_len)


def update_bounds(cur_min, cur_max, values):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return cur_min, cur_max
    values_min = values.min(axis=0)
    values_max = values.max(axis=0)
    if cur_min is None:
        return values_min, values_max
    return np.minimum(cur_min, values_min), np.maximum(cur_max, values_max)


def round_list(values):
    return [float(f"{float(value):.3f}") for value in np.asarray(values).reshape(-1)]


def accumulate_h5(h5_path: Path):
    action_min = action_max = None
    proprio_min = proprio_max = None
    with h5py.File(h5_path, "r") as h5_file:
        for traj_name in h5_file.keys():
            traj = h5_file[traj_name]
            if "actions" not in traj:
                continue
            actions = traj["actions"][:]
            proprio = get_proprio_from_traj(traj)
            if len(actions) == 0 or len(proprio) == 0:
                continue
            cutoff = get_success_cutoff(traj, len(actions))
            proprio_cutoff = min(cutoff + 1, len(proprio))
            action_min, action_max = update_bounds(
                action_min, action_max, actions[:cutoff]
            )
            proprio_min, proprio_max = update_bounds(
                proprio_min, proprio_max, proprio[:proprio_cutoff]
            )
    if action_min is None or proprio_min is None:
        raise RuntimeError(f"No action/proprio rows in {h5_path}")
    return {
        "MIN_ACTION": round_list(action_min),
        "MAX_ACTION": round_list(action_max),
        "MIN_PROPRIO": round_list(proprio_min),
        "MAX_PROPRIO": round_list(proprio_max),
    }


def build_payload(root: Path):
    payload = {}
    files = find_h5_files(root)
    for index, h5_path in enumerate(files, start=1):
        key = entry_key(root, h5_path)
        print(f"({index}/{len(files)}) {key} <- {h5_path}", flush=True)
        payload[key] = accumulate_h5(h5_path)
    return payload


def compare_payload(generated, reference_path: Path):
    reference = json.loads(reference_path.read_text())
    generated_keys = set(generated)
    reference_keys = set(reference)
    missing = sorted(reference_keys - generated_keys)
    extra = sorted(generated_keys - reference_keys)
    mismatched = []
    matched_fields = 0
    for key in sorted(reference_keys & generated_keys):
        ref_entry = reference[key]
        gen_entry = generated[key]
        for field, ref_values in ref_entry.items():
            if field not in gen_entry:
                mismatched.append(f"{key}.{field}: missing from generated entry")
                continue
            ref_arr = np.asarray(ref_values, dtype=np.float32)
            gen_arr = np.asarray(gen_entry[field], dtype=np.float32)
            if ref_arr.shape != gen_arr.shape or not np.allclose(
                ref_arr, gen_arr, atol=5e-4, rtol=0
            ):
                if ref_arr.shape != gen_arr.shape:
                    detail = f"shape {gen_arr.shape} vs {ref_arr.shape}"
                else:
                    delta = np.max(np.abs(ref_arr - gen_arr))
                    detail = f"max abs diff {delta:.4f}"
                mismatched.append(f"{key}.{field}: {detail}")
            else:
                matched_fields += 1
    return {
        "missing_keys": missing,
        "extra_keys": extra,
        "mismatched": mismatched,
        "matched_fields": matched_fields,
    }


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Dataset directory or one .h5 file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="JSON file to write. Existing norm JSON files are not overwritten unless this path is one of them.",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Compare generated fields against an existing JSON.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    payload = build_payload(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=4) + "\n")
    print(f"Wrote {len(payload)} entries to {args.output}")
    if args.compare is not None:
        report = compare_payload(payload, args.compare)
        print(
            f"Compare {args.compare.name}: "
            f"matched_fields={report['matched_fields']} "
            f"missing_keys={report['missing_keys']} "
            f"extra_keys={report['extra_keys']} "
            f"mismatches={len(report['mismatched'])}"
        )
        for line in report["mismatched"][:40]:
            print(" ", line)
        if len(report["mismatched"]) > 40:
            print(f"  ... {len(report['mismatched']) - 40} more")
        return 1 if report["missing_keys"] or report["mismatched"] else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
