# Allowance and model-selection helpers for the review bot workflow
# (.github/workflows/review-bot.yml). Sourced by the preflight step; the
# functions run in the calling step's shell.
#
# Depends on the environment: BAYLEAF_API_KEY, BAYLEAF_USAGE_URL, PRO_MODELS,
# FLASH_MODELS, RUNNER_TEMP, and curl/jq/awk on PATH.
#
# allowance() prints a number: the minimum of the openrouter USD budget
# remainder and the usage-API session remainder. It assumes the usage API
# returns:
#   .budgets[] = { provider, unit, remaining, status }
#   .meters.session = { limit, used, status }
# If that schema changes, allowance() returns 0 and choose() falls back to
# flash-only rather than failing loudly; check the "Allowance ..." log line
# when the bot reviews with flash unexpectedly.

allowance() {
  curl -fsS --retry 2 --retry-all-errors \
    -H "Authorization: Bearer $BAYLEAF_API_KEY" -H 'User-Agent: review-bot/1.0' \
    "$BAYLEAF_USAGE_URL" > "$RUNNER_TEMP/usage.json" || return 1
  jq -r '
    def n: if type == "number" then . else null end;
    ([.budgets[]? | select(.provider == "openrouter" and .unit == "usd") | (.remaining | n)]
      | map(select(. != null)) | min) as $daily
    | ((.meters.session.limit | n) as $l | (.meters.session.used | n) as $u
      | if $l == null or $u == null then null else $l - $u end) as $session
    | ([$daily, $session] | map(select(. != null))
      | if length == 0 then 0 else min end)' "$RUNNER_TEMP/usage.json"
}

choose() {
  local a
  a=$(allowance) || { echo "Could not read allowance; using flash." >&2; echo "$FLASH_MODELS"; return; }
  if jq -e '([.budgets[]? | select(.provider == "openrouter" and .unit == "usd") | .status]
    | index("exhausted")) or .meters.session.status == "exhausted"' "$RUNNER_TEMP/usage.json" > /dev/null; then
    a=0
  fi
  echo "Allowance \$$a; stage minimum \$$1" >&2
  if awk -v a="$a" -v t="$1" 'BEGIN { exit !(a >= t) }'; then
    echo "$PRO_MODELS $FLASH_MODELS"
  else
    echo "$FLASH_MODELS"
  fi
}
