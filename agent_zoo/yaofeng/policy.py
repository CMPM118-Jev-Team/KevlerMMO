"""Compact yaofeng policy matching the saved checkpoint's module layout."""

import pufferlib.emulation
import pufferlib.models
import torch
import torch.nn.functional as F
from nmmo.entity.entity import EntityState

EntityId = EntityState.State.attr_name_to_col["id"]
Attr = EntityState.State.attr_name_to_col


class Recurrent(pufferlib.models.RecurrentWrapper):
	def __init__(self, env, policy, input_size=256, hidden_size=256, num_layers=2):
		super().__init__(env, policy, input_size, hidden_size, num_layers)


def ortho(layer, gain=1.0):
	torch.nn.init.orthogonal_(layer.weight, gain=gain)
	torch.nn.init.constant_(layer.bias, 0)


class Policy(pufferlib.models.Policy):
	def __init__(self, env, input_size=256, hidden_size=256, task_size=2048):
		super().__init__(env)
		self.tile_encoder = TileEncoder(input_size)
		self.player_encoder = PlayerEncoder(input_size, hidden_size)
		self.item_encoder = ItemEncoder(input_size, hidden_size)
		self.inventory_encoder = InventoryEncoder(input_size, hidden_size)
		self.market_encoder = MarketEncoder(input_size, hidden_size)
		self.task_encoder = TaskEncoder(input_size, hidden_size, task_size)
		self.proj_fc = torch.nn.Linear(5 * input_size, hidden_size)
		self.action_decoder = ActionDecoder(input_size, hidden_size)
		self.value_head = torch.nn.Linear(hidden_size, 1)
		for layer in (self.proj_fc, self.value_head):
			ortho(layer)

	def encode_observations(self, flat):
		o = pufferlib.emulation.unpack_batched_obs(flat, self.unflatten_context)
		players, me = self.player_encoder(o["Entity"], o["AgentId"][:, 0])
		items = self.item_encoder(o["Inventory"])
		market_items = self.item_encoder(o["Market"])
		obs = torch.cat(
			[
				self.tile_encoder(o["Tile"]),
				me,
				self.inventory_encoder(items),
				self.market_encoder(market_items),
				self.task_encoder(o["Task"]),
			],
			-1,
		)
		return F.relu(self.proj_fc(obs)), (players, items, market_items, o["ActionTargets"])

	def decode_actions(self, hidden, lookup):
		return self.action_decoder(hidden, lookup), self.value_head(hidden)


class ResnetBlock(torch.nn.Module):
	def __init__(self, planes):
		super().__init__()
		self.model = torch.nn.Sequential(
			torch.nn.Conv2d(planes, planes, 3, padding=1),
			torch.nn.LayerNorm((planes, 15, 15)),
			torch.nn.ReLU(),
			torch.nn.Conv2d(planes, planes, 3, padding=1),
			torch.nn.LayerNorm((planes, 15, 15)),
		)

	def forward(self, x):
		return x + self.model(x)


class TileEncoder(torch.nn.Module):
	def __init__(self, input_size):
		super().__init__()
		self.type_embedding = torch.nn.Embedding(16, 62)
		self.tile_resnet = ResnetBlock(64)
		self.tile_conv_1 = torch.nn.Conv2d(64, 32, 3)
		self.tile_conv_2 = torch.nn.Conv2d(32, 8, 3)
		self.tile_fc = torch.nn.Linear(8 * 11 * 11, input_size)
		self.tile_norm = torch.nn.LayerNorm(input_size)
		ortho(self.tile_fc)

	def forward(self, tile):
		x = torch.cat(
			(tile[:, :, :2] / 128 - 0.5, self.type_embedding(tile[:, :, 2].long().clip(0, 15))),
			-1,
		)
		n, _, f = x.shape
		x = F.relu(self.tile_resnet(x.transpose(1, 2).view(n, f, 15, 15).float()))
		x = F.relu(self.tile_conv_2(F.relu(self.tile_conv_1(x))))
		return F.relu(self.tile_norm(self.tile_fc(x.contiguous().view(n, -1))))


class MLPBlock(torch.nn.Module):
	def __init__(self, input_size, hidden_size, output_size):
		super().__init__()
		layers = [
			torch.nn.Linear(input_size, hidden_size),
			torch.nn.ReLU(),
			torch.nn.Linear(hidden_size, output_size),
		]
		for layer in layers:
			if isinstance(layer, torch.nn.Linear):
				ortho(layer)
		self.model = torch.nn.Sequential(*layers)

	def forward(self, x):
		return self.model(x)


class PlayerEncoder(torch.nn.Module):
	def __init__(self, input_size, hidden_size):
		super().__init__()
		self.entity_dim = 31
		self.embedding = torch.nn.Embedding(31 * 256, 32)
		self.embedding_idx = [EntityId, Attr["attacker_id"]]
		self.no_embedding_idx = [
			i for i in range(31) if i not in (*self.embedding_idx, Attr["message"])
		]
		self.id_embedding = torch.nn.Embedding(512, 64)
		self.agent_mlp = MLPBlock(64 + 28, hidden_size, hidden_size)
		self.agent_fc = torch.nn.Linear(hidden_size, hidden_size)
		self.my_agent_fc = torch.nn.Linear(hidden_size, input_size)
		self.agent_norm = torch.nn.LayerNorm(hidden_size)
		self.my_agent_norm = torch.nn.LayerNorm(hidden_size)
		for layer in (self.agent_fc, self.my_agent_fc):
			ortho(layer)

	def forward(self, agents, my_id):
		ids = agents[:, :, EntityId]
		mask = ((ids == my_id.unsqueeze(1)) & (ids != 0)).int()
		rows = torch.where(mask.any(1), mask.argmax(1), torch.zeros_like(mask.sum(1)))
		n, a, _ = agents.shape
		emb = self.embedding((agents[:, :, self.embedding_idx].long() + 256).clip(0, 511))
		emb = torch.cat((emb.reshape(n, a, -1), agents[:, :, self.no_embedding_idx]), -1).float()
		emb = F.relu(self.agent_mlp(emb))
		me = emb[torch.arange(n), rows]
		return F.relu(self.agent_norm(self.agent_fc(emb))), F.relu(
			self.my_agent_norm(self.my_agent_fc(me))
		)


class ItemEncoder(torch.nn.Module):
	def __init__(self, input_size, hidden_size):
		super().__init__()
		self.embedding = torch.nn.Embedding(256, 32)
		self.item_mlp = MLPBlock(76, hidden_size, hidden_size)
		self.item_norm = torch.nn.LayerNorm(hidden_size)
		self.discrete_idxs = [1, 14]
		self.discrete_offset = torch.Tensor([2, 0])
		self.continuous_idxs = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15]
		self.continuous_scale = torch.Tensor(
			[0.1, 0.1, 0.1, 0.01, 0.01, 0.01, 0.025, 0.025, 0.025, 0.01, 0.01, 0.01]
		)

	def forward(self, items):
		if self.discrete_offset.device != items.device:
			self.discrete_offset = self.discrete_offset.to(items.device)
			self.continuous_scale = self.continuous_scale.to(items.device)
		discrete = self.embedding(
			(items[:, :, self.discrete_idxs] + self.discrete_offset).long().clip(0, 255)
		)
		discrete = discrete.view(items.shape[0], items.shape[1], -1)
		continuous = items[:, :, self.continuous_idxs] / self.continuous_scale
		emb = torch.cat([discrete, continuous], -1).float()
		return F.relu(self.item_norm(self.item_mlp(emb)))


class InventoryEncoder(torch.nn.Module):
	def __init__(self, input_size, hidden_size):
		super().__init__()
		self.fc = torch.nn.Linear(12 * hidden_size, input_size)
		self.norm = torch.nn.LayerNorm(input_size)
		ortho(self.fc)

	def forward(self, inventory):
		return F.relu(self.norm(self.fc(inventory.view(inventory.shape[0], -1))))


class MarketEncoder(torch.nn.Module):
	def __init__(self, input_size, hidden_size):
		super().__init__()
		self.fc = torch.nn.Linear(hidden_size, input_size)
		self.norm = torch.nn.LayerNorm(input_size)
		ortho(self.fc)

	def forward(self, market):
		return F.relu(self.norm(self.fc(market).mean(-2)))


class TaskEncoder(torch.nn.Module):
	def __init__(self, input_size, hidden_size, task_size):
		super().__init__()
		self.fc = torch.nn.Linear(task_size, input_size)
		self.norm = torch.nn.LayerNorm(input_size)
		ortho(self.fc)

	def forward(self, task):
		return F.relu(self.norm(self.fc(task.clone().float())))


_ACTION_LAYERS = (
	("attack_style", 3, None, ("Attack", "Style")),
	("attack_target", 256, "players", ("Attack", "Target")),
	("market_buy", 256, "market", ("Buy", "MarketItem")),
	("inventory_destroy", 256, "items", ("Destroy", "InventoryItem")),
	("inventory_give_item", 256, "items", ("Give", "InventoryItem")),
	("inventory_give_player", 256, "players", ("Give", "Target")),
	("gold_quantity", 99, None, ("GiveGold", "Price")),
	("gold_target", 256, "players", ("GiveGold", "Target")),
	("move", 5, None, ("Move", "Direction")),
	("inventory_sell", 256, "items", ("Sell", "InventoryItem")),
	("inventory_price", 99, None, ("Sell", "Price")),
	("inventory_use", 256, "items", ("Use", "InventoryItem")),
)


class ActionDecoder(torch.nn.Module):
	def __init__(self, input_size, hidden_size):
		super().__init__()
		self.layers = torch.nn.ModuleDict(
			{key: torch.nn.Linear(hidden_size, size) for key, size, _, _ in _ACTION_LAYERS}
		)
		for layer in self.layers.values():
			ortho(layer, gain=0.1)

	def forward(self, hidden, lookup):
		players, items, market, targets = lookup
		emb = {"players": players, "items": items, "market": market}
		hidden = F.relu(hidden)
		actions = []
		for key, _, emb_name, path in _ACTION_LAYERS:
			layer, mask = self.layers[key], targets[path[0]][path[1]]
			e = emb[emb_name] if emb_name else None
			if e is not None and e.shape[1] != mask.shape[1]:
				zero = torch.zeros(e.shape[0], 1, e.shape[2], dtype=e.dtype, device=e.device)
				e = torch.cat([e, zero], 1)
			out = layer(hidden)
			if e is not None:
				out = torch.matmul(e, out.unsqueeze(-1)).squeeze(-1)
			actions.append(out.masked_fill(mask == 0, -1e9))
		return actions
