"""Build and verify an offline LeRobot dataset from K1 forward-walk archives."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True

from walk_features import BRAKE_SIGNAL_NAME, BASE_STATE_WIDTH, FORWARD_SPEED_NAME, forward_speed

PROJECT = Path(__file__).resolve().parent
CAMERA = "observation.images.camera1"
STATE = "observation.state"
FPS = 50
RGB_SHAPE = (256, 256, 3)
ACTION_HORIZON = 10


def project_path(path):
    path = (PROJECT / path).resolve()
    if not path.is_relative_to(PROJECT) or path == PROJECT:
        raise ValueError("Use paths inside the Module 06 directory")
    return path


def sources_for(raw_directories, extra):
    manifest = []
    for raw in raw_directories:
        with (raw / "manifest.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                metrics = row["metrics"]
                continuation = row.get("pair_id") and row.get("phase") == "walk"
                if metrics["replay_matches"] and (metrics["success"] or continuation):
                    path = (raw / row["path"]).resolve()
                    if path.parent != raw:
                        raise ValueError(f"Episode escapes its raw directory: {path}")
                    manifest.append((path, row))
    manifest.extend((path, None) for path in extra)
    if not manifest or len({path for path, _ in manifest}) != len(manifest):
        raise ValueError("Provide at least one episode and list each one once")
    return manifest


def episode_arrays(np, path, row, include_forward_speed=False, include_brake=False):
    with np.load(path, allow_pickle=False) as data:
        states, actions, images = data["state"], data["action"], data["rgb"]
        names, task = data["action_names"].tolist(), data["task"].item()
        version = data["schema_version"].item()
        goal = float(data["goal_m"].item()) if version == 2 else 2.0
        dt, stop = data["dt_s"].item(), data["stop_index"].item()
        if include_forward_speed:
            qpos, qvel = data["qpos"], data["qvel"]
    n = len(actions)
    continuation = bool(row and row.get("pair_id") and row.get("phase") == "walk")
    valid_stop = stop == -1 if continuation else 0 <= stop < n
    if (version not in (1, 2) or dt != 1 / FPS or not task.strip()
            or not 0.5 <= goal <= 5.0 or not valid_stop
            or actions.shape != (n, 12) or states.shape != (n, BASE_STATE_WIDTH)
            or actions.dtype != np.float32 or states.dtype != np.float32
            or images.dtype != np.uint8 or images.shape != (n, *RGB_SHAPE)
            or len(names) != 12 or len(set(names)) != 12
            or not np.isfinite(actions).all() or not np.isfinite(states).all()):
        raise ValueError(f"Invalid forward walk archive: {path}")
    if row is not None and (task != row["task"] or n != row["frames"] or goal != row["metrics"]["target_m"]):
        raise ValueError(f"Manifest does not match archive: {path}")
    frames = n if row is None else row.get("training_frames", n)
    if (not isinstance(frames, int) or not 1 <= frames <= n
            or (row and row.get("pair_id") and not include_brake)):
        raise ValueError(f"Invalid paired training window: {path}")
    if include_forward_speed:
        if qpos.shape != (n + 1, 29) or qvel.shape != (n + 1, 28):
            raise ValueError(f"Missing K1 trajectory samples: {path}")
        speed = forward_speed(qpos[:-1], qvel[:-1])
        if not np.isfinite(speed).all():
            raise ValueError(f"Invalid forward speed: {path}")
        states = np.column_stack((states, speed))
    if include_brake:
        # stop_index is the first teacher target under the zero-velocity command.
        brake = np.zeros(n, dtype=np.float32)
        if stop >= 0:
            brake[stop:] = 1.0
        states = np.column_stack((states, brake))
    return states[:frames], actions[:frames], images[:frames], names, task, goal


def verify_dataset(np, reader, sources, originals, action_names, include_forward_speed, include_brake=False):
    if (reader.fps != FPS or reader.meta.total_episodes != len(sources)
            or len(reader) != sum(row["frames"] for row in sources)
            or reader.features["action"]["names"] != action_names):
        raise ValueError("LeRobot dataset metadata failed verification")
    offset = 0
    sampled = 0
    pair_starts = {}
    all_states, all_actions = [], []
    for entry, (path, row) in zip(sources, originals):
        states, actions, images, _, task, _ = episode_arrays(np, path, row, include_forward_speed, include_brake)
        n = len(actions)
        all_states.append(states)
        all_actions.append(actions)
        checks = {0, n // 2, n - 1}
        if include_brake and states[:, -1].any():
            stop = int(np.flatnonzero(states[:, -1])[0])
            checks.update((max(0, stop - 1), stop))
        for i in sorted(checks):
            item = reader[offset + i]
            indices = np.arange(i, i + ACTION_HORIZON)
            expected = actions[np.minimum(indices, n - 1)]
            rgb = item[CAMERA].permute(1, 2, 0).numpy()
            if (item["task"] != task or item["episode_index"].item() != entry["episode_index"]
                    or item["frame_index"].item() != i
                    or abs(item["timestamp"].item() - i / FPS) > 1e-5
                    or not np.array_equal(item[STATE].numpy(), states[i])
                    or not np.array_equal(item["action"].numpy(), expected)
                    or not np.array_equal(item["action_is_pad"].numpy(), indices >= n)
                    or not np.array_equal(np.rint(rgb * 255).astype(np.uint8), images[i])):
                raise ValueError(f"LeRobot round-trip differs at {path.name}, frame {i}")
            if i == 0 and row and row.get("pair_id"):
                pair = pair_starts.setdefault(row["pair_id"], {})
                phase = row["phase"]
                if phase not in ("walk", "brake") or phase in pair:
                    raise ValueError(f"Invalid paired branch in {path}")
                pair[phase] = (item[STATE].numpy(), rgb.copy(), task)
            sampled += 1
        offset += n
    for pair_id, branches in pair_starts.items():
        if set(branches) != {"walk", "brake"}:
            raise ValueError(f"Missing branch for {pair_id}")
        walking, braking = branches["walk"], branches["brake"]
        if (walking[0][-1] != 0 or braking[0][-1] != 1 or walking[2] != braking[2]
                or not np.array_equal(walking[0][:-1], braking[0][:-1])
                or not np.array_equal(walking[1], braking[1])):
            raise ValueError(f"Paired inputs differ beyond the brake signal for {pair_id}")
    for key, arrays in ((STATE, all_states), ("action", all_actions)):
        values = np.concatenate(arrays).astype(np.float64)
        stats = reader.meta.stats[key]
        for name in ("mean", "std", "min", "max"):
            expected = getattr(values, name)(axis=0)
            if not np.allclose(np.asarray(stats[name]).reshape(-1), expected, atol=1e-6, rtol=1e-5):
                raise ValueError(f"LeRobot {key} {name} statistics differ from the source")
    return {"source_frames_checked": sampled, "action_chunk_steps_checked": ACTION_HORIZON,
            "paired_starts_checked": len(pair_starts)}


def convert(out, repo_id, originals, include_forward_speed, include_brake=False):
    # All temporary images, library files, and caches live in the workspace.
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
        scratch = Path(temp)
        for key in ("HF_HOME", "HF_DATASETS_CACHE", "XDG_CACHE_HOME", "TMPDIR"):
            cache = scratch / key.lower()
            cache.mkdir()
            os.environ[key] = str(cache)
        tempfile.tempdir = os.environ["TMPDIR"]
        os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                          HF_DATASETS_DISABLE_PROGRESS_BARS="1")

        import numpy as np
        import torch
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        torch.set_num_threads(1)
        _, _, _, names, _, _ = episode_arrays(np, *originals[0], include_forward_speed, include_brake)
        state_names = (
            [f"{name}.position_rad" for name in names]
            + [f"{name}.velocity_rad_s" for name in names]
            + ["base_roll_rad", "base_pitch_rad", "base_angular_velocity_x_rad_s",
               "base_angular_velocity_y_rad_s", "base_angular_velocity_z_rad_s",
               "forward_displacement_m", "lateral_displacement_m", "heading_displacement_rad"]
        )
        if include_forward_speed:
            state_names.append(FORWARD_SPEED_NAME)
        if include_brake:
            state_names.append(BRAKE_SIGNAL_NAME)
        features = {
            CAMERA: {"dtype": "image", "shape": RGB_SHAPE, "names": ["height", "width", "channels"]},
            STATE: {"dtype": "float32", "shape": (len(state_names),), "names": state_names},
            "action": {"dtype": "float32", "shape": (12,), "names": names},
        }
        stage = scratch / "dataset"
        writer = LeRobotDataset.create(repo_id, fps=FPS, features=features, root=stage,
                                       robot_type="booster_k1", use_videos=False, image_writer_threads=4)
        sources = []
        for i, (path, row) in enumerate(originals):
            states, actions, images, actual_names, task, goal = episode_arrays(
                np, path, row, include_forward_speed, include_brake
            )
            if actual_names != names:
                raise ValueError(f"Joint order differs in {path}")
            for state, action, image in zip(states, actions, images, strict=True):
                writer.add_frame({STATE: state, "action": action, CAMERA: image, "task": task})
            writer.save_episode()
            sources.append(dict(episode_index=i, source=str(path.relative_to(PROJECT)),
                                task=task, target_m=goal, frames=len(actions)))
            print(f"Converted {i + 1}/{len(originals)}: {path.name} ({len(actions)} frames)", flush=True)
        writer.finalize()

        reader = LeRobotDataset(repo_id, root=stage, download_videos=False,
                                delta_timestamps={"action": [i / FPS for i in range(ACTION_HORIZON)]})
        checks = verify_dataset(np, reader, sources, originals, names, include_forward_speed, include_brake)
        info = dict(repo_id=repo_id, episodes=len(sources), frames=len(reader),
                    fps=FPS, sources=sources, verification=checks, state_width=len(state_names),
                    forward_speed_input=include_forward_speed, brake_signal_input=include_brake)
        (stage / "conversion_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        if out.exists():
            raise FileExistsError(f"Dataset already exists: {out}")
        stage.rename(out)
        print(json.dumps({key: value for key, value in info.items() if key != "sources"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos", type=Path, action="append", default=[],
                        help="directory with a collector manifest, repeat to combine collections")
    parser.add_argument("--include", type=Path, nargs="+", default=[], help="additional verified RGB archives")
    parser.add_argument("--output", type=Path, default=Path("datasets/k1_forward_walk"))
    parser.add_argument("--repo-id", default="k1/forward_direct_walk")
    parser.add_argument("--forward-speed", action="store_true", help="append measured body-forward speed")
    parser.add_argument("--brake-signal", action="store_true",
                        help="append a brake request labelled from the teacher stop transition")
    args = parser.parse_args()
    try:
        out = project_path(args.output)
        if out.exists():
            raise FileExistsError(f"Dataset already exists: {out}")
        raw = [project_path(path) for path in args.demos]
        originals = sources_for(raw, [project_path(path) for path in args.include])
        convert(out, args.repo_id, originals, args.forward_speed or args.brake_signal, args.brake_signal)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
