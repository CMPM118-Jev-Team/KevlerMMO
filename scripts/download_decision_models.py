#!/usr/bin/env python3
"""Sync the shared Kev models from Google Drive into DecisionModels/.

The Drive folder is shared view-only with anyone who has the link, so this
script reads its public folder listing and downloads each file directly; no
API key or third-party package is needed. Files already present with the
remote size are skipped, so re-running after an interrupted download is safe.
"""

import argparse
import re
import sys
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = REPO_ROOT / "DecisionModels"
DEFAULT_FOLDER_ID = "19asBraEbJU1G_lpkb8Cmw1V1EBH2yCyU"
LIST_URL = "https://drive.google.com/embeddedfolderview?id={folder_id}#list"
DOWNLOAD_URL = (
	"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
)
USER_AGENT = "Mozilla/5.0 (compatible; KevlerMMO DecisionModels downloader)"
CHUNK_SIZE = 1024 * 1024
FILE_LINK = re.compile(r"https://drive\.google\.com/file/d/([-\w]{25,})/view")
FOLDER_LINKS = (
	re.compile(r"https://drive\.google\.com/drive/folders/([-\w]{25,})"),
	re.compile(r"https://drive\.google\.com/folderview\?id=([-\w]{25,})"),
)


@dataclass(frozen=True)
class Entry:
	"""One file or subfolder listed in a public Google Drive folder."""

	name: str
	entry_id: str
	is_folder: bool


class _AnchorParser(HTMLParser):
	"""Collect anchor hrefs and their visible text from a folder page."""

	def __init__(self) -> None:
		super().__init__(convert_charrefs=True)
		self.anchors: list[tuple[str, str]] = []
		self._href: str | None = None
		self._text: list[str] = []

	def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
		if tag == "a":
			href = dict(attrs).get("href")
			if href:
				self._href = href
				self._text = []

	def handle_data(self, data: str) -> None:
		if self._href is not None:
			self._text.append(data)

	def handle_endtag(self, tag: str) -> None:
		if tag == "a" and self._href is not None:
			self.anchors.append((self._href, "".join(self._text).strip()))
			self._href = None
			self._text = []


class _DownloadFormParser(HTMLParser):
	"""Read the confirmation form Drive returns before a large file download."""

	def __init__(self) -> None:
		super().__init__(convert_charrefs=True)
		self.action = ""
		self.fields: dict[str, str] = {}

	def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
		values = dict(attrs)
		if tag == "form" and values.get("id") == "download-form":
			self.action = values.get("action") or ""
		elif tag == "input" and self.action:
			name = values.get("name")
			if name:
				self.fields[name] = values.get("value") or ""


def parse_folder_html(html_text: str) -> list[Entry]:
	"""Extract files and subfolders from an embedded folder view page."""
	parser = _AnchorParser()
	parser.feed(html_text)
	parser.close()
	entries: list[Entry] = []
	seen: set[str] = set()
	for href, name in parser.anchors:
		if not name:
			continue
		file_match = FILE_LINK.match(href)
		if file_match:
			entry_id = file_match.group(1)
			is_folder = False
		else:
			is_folder = True
			entry_id = next(
				(match.group(1) for pattern in FOLDER_LINKS if (match := pattern.match(href))),
				"",
			)
		if not entry_id or entry_id in seen:
			continue
		seen.add(entry_id)
		entries.append(Entry(name=name, entry_id=entry_id, is_folder=is_folder))
	return entries


def _open(url: str, timeout: int = 60):
	"""Open a public Drive URL with a browser-like user agent."""
	request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
	return urllib.request.urlopen(request, timeout=timeout)


def list_folder(folder_id: str) -> list[Entry]:
	"""Return the files and subfolders of a public Google Drive folder."""
	url = LIST_URL.format(folder_id=urllib.parse.quote(folder_id))
	try:
		with _open(url) as response:
			body = response.read().decode("utf-8", errors="replace")
	except OSError as exc:
		raise RuntimeError(
			f"could not list Drive folder {folder_id}: {exc}; "
			"check the link is shared as 'Anyone with the link'"
		) from exc
	if "flip-entries" not in body:
		raise RuntimeError(
			f"unexpected Drive page for folder {folder_id}; "
			"check the link is shared as 'Anyone with the link'"
		)
	return parse_folder_html(body)


def safe_name(name: str) -> str:
	"""Return a single safe path component for a Drive entry name."""
	if not name or name in {".", ".."} or any(sep in name for sep in ("/", "\\", "\0")):
		raise ValueError(f"unsafe Drive entry name: {name!r}")
	return name


def _confirmation_url(body: str) -> str | None:
	"""Return the download URL from Drive's virus-scan warning form, if present."""
	parser = _DownloadFormParser()
	parser.feed(body)
	parser.close()
	if not parser.action:
		return None
	query = urllib.parse.urlencode(parser.fields)
	if not query:
		return parser.action
	separator = "&" if "?" in parser.action else "?"
	return f"{parser.action}{separator}{query}"


def _matches(dest: Path, remote_size: int) -> bool:
	return dest.is_file() and dest.stat().st_size == remote_size


def _write_atomic(dest: Path, write) -> None:
	"""Write through a sibling .part file and rename only once complete."""
	dest.parent.mkdir(parents=True, exist_ok=True)
	part = dest.with_name(f"{dest.name}.part")
	with part.open("wb") as handle:
		write(handle)
	part.replace(dest)


def download_file(file_id: str, dest: Path, *, force: bool = False) -> bool:
	"""Download one Drive file to ``dest``; return False when it is already current."""
	url = DOWNLOAD_URL.format(file_id=urllib.parse.quote(file_id))
	for _ in range(2):
		with _open(url) as response:
			content_type = response.headers.get("Content-Type", "")
			if content_type.lower().startswith("text/html"):
				body = response.read()
				form_url = _confirmation_url(body.decode("utf-8", errors="replace"))
				if form_url is not None:
					url = form_url
					continue
				if not force and _matches(dest, len(body)):
					return False
				_write_atomic(dest, lambda handle, data=body: handle.write(data))
				return True
			length_header = response.headers.get("Content-Length")
			remote_size = int(length_header) if length_header and length_header.isdigit() else None
			if not force and remote_size is not None and _matches(dest, remote_size):
				return False

			def stream(handle) -> None:
				while chunk := response.read(CHUNK_SIZE):
					handle.write(chunk)

			_write_atomic(dest, stream)
			return True
	raise RuntimeError(f"Drive download did not start for file {file_id}")


def sync_folder(
	folder_id: str,
	dest: Path,
	*,
	force: bool = False,
	list_entries: Callable[[str], list[Entry]] = list_folder,
	fetch_file: Callable[..., bool] = download_file,
) -> tuple[int, int]:
	"""Mirror a Drive folder tree into ``dest`` and return (downloaded, skipped)."""
	downloaded = 0
	skipped = 0
	visited: set[str] = set()

	def walk(current_id: str, target: Path) -> None:
		nonlocal downloaded, skipped
		if current_id in visited:
			return
		visited.add(current_id)
		for entry in list_entries(current_id):
			name = safe_name(entry.name)
			path = target / name
			if entry.is_folder:
				path.mkdir(parents=True, exist_ok=True)
				walk(entry.entry_id, path)
				continue
			path.parent.mkdir(parents=True, exist_ok=True)
			if fetch_file(entry.entry_id, path, force=force):
				print(f"downloaded {path}")
				downloaded += 1
			else:
				print(f"up to date {path}")
				skipped += 1

	dest.mkdir(parents=True, exist_ok=True)
	walk(folder_id, dest)
	return downloaded, skipped


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--dest",
		type=Path,
		default=DEFAULT_DEST,
		help=f"destination directory (default: {DEFAULT_DEST})",
	)
	parser.add_argument(
		"--folder-id",
		default=DEFAULT_FOLDER_ID,
		help=f"shared Google Drive folder id (default: {DEFAULT_FOLDER_ID})",
	)
	parser.add_argument(
		"--force", action="store_true", help="redownload files even when sizes already match"
	)
	return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
	args = parse_args(argv)
	print(f"Syncing Google Drive folder {args.folder_id} -> {args.dest}")
	try:
		downloaded, skipped = sync_folder(args.folder_id, args.dest, force=args.force)
	except (OSError, RuntimeError, ValueError) as exc:
		print(f"download_decision_models: {exc}", file=sys.stderr)
		return 1
	print(f"{downloaded} downloaded, {skipped} up to date")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
