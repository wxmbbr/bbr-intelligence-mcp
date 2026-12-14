"""The controlled tag list (``bbr-taxonomy.json``): groups, tags, labels, aliases.

The manager copies the default list to ``BBR_DATA_DIR/bbr-taxonomy.json`` the first time;
edit that file (any text editor) and the page picks up the changes on its next refresh.
``BBR_TAXONOMY`` points to another file. Aliases are words or phrases looked for in file
names to suggest tags; ``implies`` adds related tags (``cmi`` -> ``cmx``). Tags outside the
list still work, but the page flags them so the list stays the single source.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
from pathlib import Path
from typing import Any

DEFAULT = Path(__file__).parent / "bbr-taxonomy.json"


def _norm(text: str) -> str:
    return " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "


class Taxonomy:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else DEFAULT
        self.lock = threading.Lock()
        self._mtime: float | None = None
        self.data: dict[str, Any] = {"groups": [], "tags": {}}
        self.error = ""
        self.reload()

    @classmethod
    def for_data_dir(cls, data_dir: Path, override: str = "") -> "Taxonomy":
        if override:
            return cls(Path(override).expanduser())
        path = Path(data_dir) / "bbr-taxonomy.json"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(DEFAULT, path)
        return cls(path)

    def reload(self) -> None:
        """Read the file again if it changed (a broken edit keeps the last good list)."""
        with self.lock:
            try:
                mtime = self.path.stat().st_mtime
                if mtime == self._mtime:
                    return
                data = json.loads(self.path.read_text("utf-8"))
                tags = {str(k).strip().lower(): v for k, v in (data.get("tags") or {}).items()}
                for tag, entry in tags.items():
                    entry.setdefault("label", tag)
                    entry.setdefault("group", "other")
                    entry["aliases"] = [a.lower() for a in entry.get("aliases") or []]
                    entry["implies"] = [i.lower() for i in entry.get("implies") or []]
                data["tags"] = tags
                data.setdefault("groups", [])
                self.data, self._mtime, self.error = data, mtime, ""
            except (OSError, ValueError, AttributeError) as exc:
                self.error = f"{self.path.name}: {exc}"

    @property
    def tags(self) -> dict[str, dict[str, Any]]:
        return self.data["tags"]

    def known(self, tag: str) -> bool:
        return tag in self.tags

    def unknown(self, tags: list[str]) -> list[str]:
        return [t for t in tags if t not in self.tags] if self.tags else []

    def suggest(self, filename: str) -> list[str]:
        """Tags whose aliases appear in the file name (folder names are ignored), in list
        order, with implied tags after them."""
        name = _norm(filename.rsplit("/", 1)[-1].rsplit(".", 1)[0])
        joined = name.replace(" ", "")

        def hit(alias: str) -> bool:
            words = _norm(alias)
            if words in name:
                return True  # whole words or phrase
            return len(words.strip()) >= 5 and " " not in words.strip() and words.strip() in joined

        found: list[str] = []
        for tag, entry in self.tags.items():
            if any(hit(alias) for alias in entry["aliases"] + [tag]):
                found.append(tag)
        for tag in found:  # grows while it runs: implied tags can imply more (cmi -> cmx -> pt)
            for implied in self.tags.get(tag, {}).get("implies", []):
                if implied not in found:
                    found.append(implied)
        return found

    def summary(self) -> dict[str, Any]:
        groups = [dict(g) for g in self.data["groups"]]
        known_groups = {g["id"] for g in groups}
        for tag, entry in self.tags.items():
            if entry["group"] not in known_groups:
                groups.append({"id": entry["group"], "label": entry["group"].title()})
                known_groups.add(entry["group"])
        for group in groups:
            group["tags"] = [{"id": t, "label": e["label"], "aliases": e["aliases"], "implies": e["implies"]}
                             for t, e in self.tags.items() if e["group"] == group["id"]]
        return {"file": str(self.path), "error": self.error, "groups": groups,
                "portal_tools": self.data.get("portal_tools", {})}
