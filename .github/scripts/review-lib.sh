# Allowance and model-selection helpers for the review bot workflow
# (.github/workflows/review-bot.yml). Sourced by the preflight step; the
# functions run in the calling step's shell.
#
# Depends on the environment: BAYLEAF_API_KEY, BAYLEAF_API_KEY_*,
# BAYLEAF_USAGE_URL, PRO_MODELS, FLASH_MODELS, RUNNER_TEMP, and curl/jq/awk
# on PATH.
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
  allowance_for_key "$BAYLEAF_API_KEY"
}

# Like allowance() but takes the API key as an argument so the preflight step
# can probe each teammate key and pick the highest remaining balance.
allowance_for_key() {
  local key="$1"
  curl -fsS --retry 2 --retry-all-errors \
    -H "Authorization: Bearer ${key}" -H 'User-Agent: review-bot/1.0' \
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

# True when either the openrouter USD budget or the usage session is
# exhausted. Takes the usage JSON file path as its only argument.
is_exhausted() {
  jq -e '([.budgets[]? | select(.provider == "openrouter" and .unit == "usd") | .status] | any(. == "exhausted"))
    or .meters.session.status == "exhausted"' "$1" > /dev/null
}

# Probe every BAYLEAF_API_KEY* env var, set BEST_NAME / BEST_KEY /
# BEST_ALLOWANCE to the highest-balance key. Returns 1 if no valid key
# was found. Logs only the env var name and numeric balance; never
# prints a key value.
choose_best_key() {
  BEST_NAME="" BEST_KEY="" BEST_ALLOWANCE=-1
  local name val bal
  for name in BAYLEAF_API_KEY BAYLEAF_API_KEY_1 BAYLEAF_API_KEY_2 BAYLEAF_API_KEY_3 BAYLEAF_API_KEY_4 BAYLEAF_API_KEY_5; do
    val="${!name}"
    [ -z "$val" ] && continue
    case "$val" in
      sk-bayleaf-grant-*) ;;
      *) echo "Key $name: not an app token (expected sk-bayleaf-grant-...); skipping" >&2; continue ;;
    esac
    if bal=$(allowance_for_key "$val"); then
      if is_exhausted "$RUNNER_TEMP/usage.json"; then
        bal=0
      fi
      echo "Key $name: remaining \$$bal" >&2
    else
      echo "Key $name: usage query failed; treating as -1" >&2
      bal=-1
    fi
    if awk -v a="$bal" -v b="$BEST_ALLOWANCE" 'BEGIN { exit !(a > b) }'; then
      BEST_NAME="$name"
      BEST_KEY="$val"
      BEST_ALLOWANCE="$bal"
    fi
  done
  [ -n "$BEST_KEY" ]
}

choose() {
  local a
  a=$(allowance) || { echo "Could not read allowance; using flash." >&2; echo "$FLASH_MODELS"; return; }
  if is_exhausted "$RUNNER_TEMP/usage.json"; then
    a=0
  fi
  echo "Allowance \$$a; review minimum \$$1" >&2
  if awk -v a="$a" -v t="$1" 'BEGIN { exit !(a >= t) }'; then
    echo "$PRO_MODELS $FLASH_MODELS"
  else
    echo "$FLASH_MODELS"
  fi
}

# Read text on stdin and write it to stdout with likely credentials replaced.
# CI logs pass through this before they enter a model prompt: GitHub's log
# masking only covers registered secrets, so a token echoed by a test or a
# third-party tool could otherwise leave the repository via the model API.
# Covers sk-* API keys, GitHub tokens (ghp_/gho_/ghu_/ghs_/ghr_, github_pat_),
# AWS access key IDs, bearer headers, and NAME=value pairs whose name ends in
# KEY, TOKEN, SECRET or PASSWORD.
redact_secrets() {
  sed -E \
    -e 's/sk-[A-Za-z0-9_-]{16,}/[REDACTED]/g' \
    -e 's/gh[pousr]_[A-Za-z0-9]{30,}/[REDACTED]/g' \
    -e 's/github_pat_[A-Za-z0-9_]{20,}/[REDACTED]/g' \
    -e 's/AKIA[0-9A-Z]{16}/[REDACTED]/g' \
    -e 's/([Bb]earer )[A-Za-z0-9._~+\/=-]{8,}/\1[REDACTED]/g' \
    -e 's/([A-Za-z0-9_]*(KEY|TOKEN|SECRET|PASSWORD)[A-Za-z0-9_]*[=:] *)[^[:space:]"'"'"']+/\1[REDACTED]/g'
}
