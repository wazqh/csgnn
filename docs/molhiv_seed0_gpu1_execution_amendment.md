# MolHIV Seed-0 GPU 1 Execution Amendment

## Scope

This amendment approves only the execution device for the already approved `molhiv_seed0_integration_v3` matrix. It does not change variants, seeds, epoch count, optimizer, batch size, cache roots, result roots, study/comparison IDs, or test policy.

The base approval remains `configs/molhiv_seed0_integration_approval.yaml` from commit `4f8f9f91e2a126ea1c4ebfb4fc4277c607fa017b`.

## Reason

Physical GPU 0 was occupied by another user's active process:

- user: `lwang`
- pid: `2380693`
- memory: `35096 MiB`
- process: `python main_train.py`

No process was terminated. The previous execution attempt exited with code `3` before dataset/model construction.

## Approved Device

The approved execution device is physical GPU 1 only:

- `approved_physical_gpu_index=1`
- expected GPU name: `NVIDIA A100-PCIE-40GB`
- `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- `CUDA_VISIBLE_DEVICES=1`
- logical device inside Python: `cuda:0`

Physical GPU index `1` and logical CUDA index `0` are intentionally different. `CUDA_VISIBLE_DEVICES=1` exposes only physical GPU 1 to the process, so PyTorch must see exactly one CUDA device and `torch.cuda.current_device()` must be `0`.

## No Selection or Fallback

There is no automatic GPU selection. If physical GPU 1 is unavailable, occupied by a foreign compute process, above the memory/utilization threshold, or not named `NVIDIA A100-PCIE-40GB`, execution exits with code `3`.

There is no fallback to physical GPU 0 and no CPU fallback.

## Ownership Policy

The execution preflight inspects physical GPU 1 only. It rejects foreign compute processes on GPU 1 and reports PID, owner, used memory, elapsed time, and command. It never kills a process and never waits indefinitely.

Processes on physical GPU 0 are not blockers for this amended execution path.

## Safety Boundary

`integration-seed0-v3 --preflight-only` validates the base approval and this amendment and prints the physical/logical mapping without calling `nvidia-smi`, invoking CUDA, loading the dataset, constructing a model, or writing results.

`integration-seed0-v3 --host-gpu-preflight-only` may call `nvidia-smi -i 1` for read-only host ownership checks. It does not invoke PyTorch CUDA, load the dataset, or construct a model.

The approval remains seed-0 integration only. Pilot, final, and general GPU training approvals remain false.
