"""ID-based event differ tests."""

from types import SimpleNamespace

from memory_layer import AgentMemory, FakeEmbedder, MemoryConfig, MemoryStore
from memory_layer.events import observations_from_snapshot
from memory_layer.protocols import ChatResult


def _entity(entity_id, *, kind="npc", dr=1, dc=2, health=50, dmg_in=0):
	return SimpleNamespace(
		entity_id=entity_id,
		kind=kind,
		dr=dr,
		dc=dc,
		health=health,
		dmg_in=dmg_in,
	)


def _snap(*, tick, health=80, food=50, water=50, entities=(), inventory=(), history=(), **kwargs):
	return SimpleNamespace(
		tick=tick,
		agent_id=1,
		health=health,
		food=food,
		water=water,
		gold=0,
		task_text="Eat food.",
		task_progress=0.0,
		task_completed=False,
		entities=tuple(entities),
		inventory=tuple(inventory),
		history=tuple(history),
		**kwargs,
	)


def test_first_tick_emits_unprefixed_start_line():
	lines = observations_from_snapshot(None, _snap(tick=1))
	assert len(lines) == 1
	assert not lines[0].startswith("[t")
	assert "starts" in lines[0]


def test_entity_tracked_by_id_not_relative_coords():
	prev = _snap(tick=1, entities=[_entity(42, dr=1, dc=1)])
	curr = _snap(tick=2, entities=[_entity(42, dr=3, dc=4)])  # moved
	lines = observations_from_snapshot(prev, curr)
	assert not any("appeared" in line for line in lines)
	assert not any("entered view" in line for line in lines)


def test_new_and_gone_entities_emit_transitions():
	prev = _snap(tick=1, entities=[_entity(7, kind="npc")])
	curr = _snap(tick=2, entities=[_entity(9, kind="player")])
	lines = observations_from_snapshot(prev, curr)
	joined = "\n".join(lines)
	assert "npc#7 left view or died" in joined
	assert "player#9 appeared" in joined


def test_damage_and_vital_threshold():
	prev = _snap(tick=1, health=80, food=60)
	curr = _snap(tick=2, health=70, food=20)
	lines = observations_from_snapshot(prev, curr)
	joined = "\n".join(lines)
	assert "took 10 damage" in joined
	assert "food 60->20" in joined
	# At most one food threshold line (lowest crossed among 50/25; 10 not crossed at 20).
	food_threshold_lines = [ln for ln in lines if "food dropped" in ln]
	assert len(food_threshold_lines) == 1
	assert "25 or below" in food_threshold_lines[0]
	assert "food dropped to 50" not in joined


def test_none_coords_do_not_crash():
	prev = _snap(tick=1, entities=[])
	curr = _snap(tick=2, entities=[_entity(3, dr=None, dc=None)])
	lines = observations_from_snapshot(prev, curr)
	assert any("appeared" in line for line in lines)


class _RecordingChat:
	def __init__(self) -> None:
		self.user = ""

	def complete(self, *, system: str, user: str) -> ChatResult:
		del system
		self.user = user
		return ChatResult(text="insight: keep moving\n", usage={})


def test_identical_events_merge_and_prompt_keeps_tick_prefix():
	prev = _snap(tick=5, history=("move:west", "move:stay"))
	curr = _snap(tick=6, history=("move:east", "move:stay"))
	lines = observations_from_snapshot(prev, curr)
	assert lines == ["last action: move:stay"]

	store = MemoryStore()
	for tick in (5.0, 6.0):
		store.add_observation(lines[0], tick=tick, tags=("nmmo",))
	assert len(store.observations) == 1
	assert store.observations[0].count == 2
	assert store.observations[0].text == "last action: move:stay (x2)"

	chat = _RecordingChat()
	mem = AgentMemory(
		config=MemoryConfig(bundle_size=1),
		store=store,
		embedder=FakeEmbedder(),
		chat=chat,
		name="merger",
	)
	mem.maybe_synthesize()
	assert mem.flush(timeout=5.0)
	assert "[t6] last action: move:stay (x2)" in chat.user
