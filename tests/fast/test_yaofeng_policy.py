"""The historical yaofeng checkpoint still loads and runs through its module."""

from pathlib import Path

import pytest

pytest.importorskip("nmmo")
pytest.importorskip("pufferlib")

import torch

CHECKPOINT = Path(__file__).resolve().parents[2] / "policies" / "yaofeng_200M.pt"


def make_obs(policy, batch: int) -> torch.Tensor:
	"""A non-zero observation with only one legal move direction."""
	sizes = policy.policy.unflatten_context.obs_sz
	obs = torch.zeros(batch, sum(sizes), dtype=torch.float32)
	offset = 0
	for size in sizes[:12]:  # ActionTargets masks
		obs[:, offset : offset + size] = 1
		offset += size
	obs[:, offset] = 1  # AgentId
	offset += 1
	obs[:, offset] = 10  # CurrentTick
	offset += 1
	offset += sizes[14] + sizes[15] + sizes[16]  # Entity, Inventory, Market
	task_size = sizes[17]
	obs[:, offset : offset + task_size] = torch.linspace(-0.1, 0.1, task_size)
	offset += task_size
	tile_size = sizes[18]
	obs[:, offset : offset + tile_size] = torch.arange(tile_size) % 16
	move_offset = sum(sizes[:8])
	obs[:, move_offset : move_offset + sizes[8]] = 0
	obs[:, move_offset + 2] = 1
	return obs


def test_yaofeng_checkpoint_loads_and_runs_one_batched_forward():
	model = torch.load(CHECKPOINT, map_location="cpu", weights_only=False).eval()
	policy = model.policy
	batch = 2
	obs = make_obs(policy, batch)
	state = (
		torch.zeros(policy.recurrent.num_layers, batch, policy.recurrent.hidden_size),
		torch.zeros(policy.recurrent.num_layers, batch, policy.recurrent.hidden_size),
	)
	torch.manual_seed(0)
	with torch.no_grad():
		actions, logprob, entropy, value, next_state = model(obs, state)
	assert actions.shape == (batch, 12)
	assert actions[:, 8].tolist() == [2, 2]  # only legal move direction
	assert torch.isfinite(logprob).all()
	assert torch.isfinite(entropy).all()
	assert torch.isfinite(value).all()
	assert logprob.shape == (batch,)
	assert entropy.shape == (batch,)
	assert value.shape == (batch, 1)
	assert len(next_state) == 2
	assert next_state[0].shape == state[0].shape
	assert next_state[1].shape == state[1].shape
	assert not torch.equal(next_state[0], state[0])

	torch.manual_seed(0)
	with torch.no_grad():
		again = model(obs, state)
	assert torch.equal(actions, again[0])
	assert torch.allclose(logprob, again[1])
