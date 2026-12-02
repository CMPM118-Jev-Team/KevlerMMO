# Colorized tracebacks (Python 3.10 lacks the 3.13+ colored traceback feature).
# Auto-imported by Python since this file sits next to the entry-point scripts.
try:
	import rich.traceback

	rich.traceback.install(show_locals=False)
except ImportError:
	pass

# Load repo-root .env into os.environ without overriding existing vars.
# Scripts such as play_systemone.py then see TYPESAFE_API_KEY automatically.
try:
	import os
	from pathlib import Path

	_env_path = Path(__file__).resolve().parent / ".env"
	if _env_path.is_file():
		for _raw in _env_path.read_text(encoding="utf-8").splitlines():
			_line = _raw.strip()
			if not _line or _line.startswith("#") or "=" not in _line:
				continue
			_key, _, _value = _line.partition("=")
			_key = _key.strip()
			if not _key or _key in os.environ:
				continue
			_value = _value.strip()
			if len(_value) >= 2 and _value[0] == _value[-1] and _value[0] in "\"'":
				_value = _value[1:-1]
			os.environ[_key] = _value
except OSError:
	pass
