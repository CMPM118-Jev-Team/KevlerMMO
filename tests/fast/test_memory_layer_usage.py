"""Tests for insight-chat usage aggregation and USD estimate."""

from memory_layer.usage import UsageTotals, add_usage, estimate_usd


def test_add_usage_accumulates_anthropic_fields_across_jobs():
	totals = UsageTotals()
	add_usage(
		totals,
		{
			"input_tokens": 100,
			"output_tokens": 20,
			"cache_creation_input_tokens": 800,
			"cache_read_input_tokens": 0,
		},
	)
	add_usage(
		totals,
		{
			"input_tokens": 50,
			"output_tokens": 10,
			"cache_creation_input_tokens": 0,
			"cache_read_input_tokens": 800,
		},
	)
	assert totals.jobs == 2
	assert totals.input_tokens == 150
	assert totals.output_tokens == 30
	assert totals.cache_creation_input_tokens == 800
	assert totals.cache_read_input_tokens == 800


def test_add_usage_accepts_openai_prompt_completion_keys():
	totals = UsageTotals()
	add_usage(totals, {"prompt_tokens": 40, "completion_tokens": 7})
	assert totals.jobs == 1
	assert totals.input_tokens == 40
	assert totals.output_tokens == 7


def test_estimate_usd_includes_cache_write_and_read():
	totals = UsageTotals(
		jobs=2,
		input_tokens=1000,
		output_tokens=200,
		cache_creation_input_tokens=8000,
		cache_read_input_tokens=16000,
	)
	# (1000*1 + 8000*1*1.25 + 16000*1*0.1 + 200*5) / 1e6 = 0.0136
	assert estimate_usd(totals, input_per_m=1.0, output_per_m=5.0) == 0.0136


def test_usage_totals_add_merges_agents():
	a = UsageTotals(jobs=1, input_tokens=10, output_tokens=2)
	b = UsageTotals(jobs=3, input_tokens=5, cache_read_input_tokens=100)
	merged = a.add(b)
	assert merged.jobs == 4
	assert merged.input_tokens == 15
	assert merged.cache_read_input_tokens == 100
