"""The DecisionModels downloader parses the public Drive folder and syncs safely."""

import io
import urllib.parse

import pytest

from scripts import download_decision_models as downloader
from scripts.devcli import TASKS

FILE_ID = "a" * 25
FOLDER_ID = "b" * 25
FORM_HTML = """
<form id="download-form" action="https://drive.usercontent.google.com/download">
	<input type="hidden" name="id" value="fid">
	<input type="hidden" name="export" value="download">
	<input type="hidden" name="confirm" value="t">
	<input type="hidden" name="uuid" value="u-123">
</form>
"""


class FakeResponse:
	def __init__(self, body: bytes, *, content_type: str = "application/octet-stream", length=None):
		self._body = io.BytesIO(body)
		self.headers = {"Content-Type": content_type}
		if length is not None:
			self.headers["Content-Length"] = str(length)

	def __enter__(self):
		return self

	def __exit__(self, *exc):
		return False

	def read(self, size: int = -1) -> bytes:
		return self._body.read(size)


def test_task_is_wired_through_mmo():
	assert TASKS["download_models"] == ["scripts/download_decision_models.py"]


def test_parse_folder_html_reads_files_and_folders():
	page = f"""
	<html><head><title>KevlerModels</title></head><body>
	<div class="flip-entries">
		<div class="flip-entry" id="entry-{FILE_ID}">
			<div class="flip-entry-icon"><img alt="" src="icon.png"></div>
			<a href="https://drive.google.com/file/d/{FILE_ID}/view?usp=drive_web">Kev-ft-plan-r13</a>
		</div>
		<div class="flip-entry" id="entry-{FOLDER_ID}">
			<a href="https://drive.google.com/drive/folders/{FOLDER_ID}?usp=drive_web">Kev &amp; friends</a>
		</div>
		<a href="https://support.google.com/drive">Help</a>
	</div>
	</body></html>
	"""

	entries = downloader.parse_folder_html(page)

	assert entries == [
		downloader.Entry(name="Kev-ft-plan-r13", entry_id=FILE_ID, is_folder=False),
		downloader.Entry(name="Kev & friends", entry_id=FOLDER_ID, is_folder=True),
	]


def test_list_folder_rejects_a_private_or_changed_page(monkeypatch):
	monkeypatch.setattr(
		downloader,
		"_open",
		lambda url, timeout=60: FakeResponse(b"<html>sign in</html>", content_type="text/html"),
	)

	with pytest.raises(RuntimeError, match="Anyone with the link"):
		downloader.list_folder("folder")


def test_safe_name_rejects_paths():
	assert downloader.safe_name("Kev-base") == "Kev-base"

	for name in ("", ".", "..", "../x", "a/b", "a\\b", "bad\0name"):
		with pytest.raises(ValueError, match="unsafe"):
			downloader.safe_name(name)


def test_confirmation_url_carries_form_fields():
	url = downloader._confirmation_url(FORM_HTML)

	assert url is not None
	parts = urllib.parse.urlsplit(url)
	assert f"{parts.scheme}://{parts.netloc}{parts.path}" == (
		"https://drive.usercontent.google.com/download"
	)
	assert urllib.parse.parse_qs(parts.query)["uuid"] == ["u-123"]


def test_download_file_skips_matching_size_unless_forced(tmp_path, monkeypatch):
	dest = tmp_path / "head.pt"
	dest.write_bytes(b"old!!")
	monkeypatch.setattr(
		downloader,
		"_open",
		lambda url, timeout=60: FakeResponse(b"newer", length=5),
	)

	assert downloader.download_file("fid", dest) is False
	assert dest.read_bytes() == b"old!!"

	assert downloader.download_file("fid", dest, force=True) is True
	assert dest.read_bytes() == b"newer"


def test_download_file_follows_drive_confirmation_form(tmp_path, monkeypatch):
	dest = tmp_path / "adapter_model.safetensors"
	responses = [
		FakeResponse(FORM_HTML.encode(), content_type="text/html"),
		FakeResponse(b"weights", length=7),
	]
	urls = []

	def fake_open(url, timeout=60):
		urls.append(url)
		return responses.pop(0)

	monkeypatch.setattr(downloader, "_open", fake_open)

	assert downloader.download_file("fid", dest) is True
	assert dest.read_bytes() == b"weights"
	assert "uuid=u-123" in urls[1]


def test_sync_folder_recurses_and_handles_cycles(tmp_path):
	root_id = "root"
	tree = {
		root_id: [
			downloader.Entry("Kev-base", "base-folder", True),
			downloader.Entry("README.txt", "readme", False),
		],
		"base-folder": [
			downloader.Entry("head.pt", "head", False),
			downloader.Entry("root-again", root_id, True),
		],
	}
	downloads = []

	def fake_fetch(file_id, path, *, force=False):
		downloads.append((file_id, path.relative_to(tmp_path), force))
		path.write_bytes(file_id.encode())
		return file_id != "readme"

	downloaded, skipped = downloader.sync_folder(
		root_id,
		tmp_path / "DecisionModels",
		list_entries=lambda folder_id: tree[folder_id],
		fetch_file=fake_fetch,
	)

	assert (downloaded, skipped) == (1, 1)
	assert (tmp_path / "DecisionModels/Kev-base/head.pt").read_bytes() == b"head"
	assert sorted(file_id for file_id, _, _ in downloads) == ["head", "readme"]


def test_sync_folder_rejects_unsafe_names(tmp_path):
	with pytest.raises(ValueError, match="unsafe"):
		downloader.sync_folder(
			"root",
			tmp_path,
			list_entries=lambda folder_id: [
				downloader.Entry("../escape", "file", False),
			],
			fetch_file=lambda *args, **kwargs: True,
		)
