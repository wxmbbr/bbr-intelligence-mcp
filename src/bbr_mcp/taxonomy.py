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
import time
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


SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")


def clean_list(value: Any) -> list[str]:
    if value is None:
        return []
    items = value.split(",") if isinstance(value, str) else list(value)
    out: list[str] = []
    for item in items:
        item = str(item).strip().lower()
        if item and item not in out:
            out.append(item)
    return out


class TaxonomyEditor:
    """Changes to the tag list file, each one validated and saved with a backup of the
    previous version in ``taxonomy-backups/`` next to it."""

    def __init__(self, taxonomy: Taxonomy):
        self.taxonomy = taxonomy

    def _load(self) -> dict[str, Any]:
        self.taxonomy.reload()
        return json.loads(json.dumps(self.taxonomy.data))  # a copy to change

    def save(self, data: dict[str, Any]) -> None:
        groups = {g["id"] for g in data.get("groups", [])}
        for tag, entry in data["tags"].items():
            if not SLUG.match(tag):
                raise ValueError(f"Tag '{tag}': use lowercase letters, digits and hyphens (e.g. supply-chain)")
            if entry.get("group") not in groups:
                raise ValueError(f"Tag '{tag}': unknown group '{entry.get('group')}'")
            for implied in entry.get("implies") or []:
                if implied not in data["tags"]:
                    raise ValueError(f"Tag '{tag}' adds '{implied}', which is not in the list")
                if implied == tag:
                    raise ValueError(f"Tag '{tag}' cannot add itself")
        path = self.taxonomy.path
        if path == DEFAULT:
            raise ValueError("The built-in list is read-only; the manager edits its copy in the data folder")
        if path.exists():
            backups = path.parent / "taxonomy-backups"
            backups.mkdir(exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            shutil.copyfile(path, backups / f"bbr-taxonomy-{stamp}-{time.time_ns() % 1_000_000:06d}.json")
        for entry in data["tags"].values():  # keep the file tidy: drop empty fields
            for key in ("aliases", "implies", "description"):
                if not entry.get(key):
                    entry.pop(key, None)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", "utf-8")
        tmp.replace(path)
        self.taxonomy._mtime = None
        self.taxonomy.reload()

    def upsert(self, tag: str, label: str | None = None, group: str | None = None,
               aliases: Any = None, implies: Any = None, new: bool = False) -> None:
        tag = str(tag or "").strip().lower()
        data = self._load()
        if new and tag in data["tags"]:
            raise ValueError(f"'{tag}' is already in the list")
        if not new and tag not in data["tags"]:
            raise ValueError(f"'{tag}' is not in the list")
        entry = data["tags"].setdefault(tag, {"group": group or (data["groups"][0]["id"] if data["groups"] else "")})
        if label is not None:
            entry["label"] = str(label).strip() or tag
        entry.setdefault("label", tag)
        if group is not None:
            entry["group"] = str(group)
        if aliases is not None:
            entry["aliases"] = clean_list(aliases)
        if implies is not None:
            entry["implies"] = clean_list(implies)
        self.save(data)

    def add_group(self, label: str) -> str:
        label = str(label or "").strip()
        if not label:
            raise ValueError("Give the group a name")
        gid = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-") or "group"
        data = self._load()
        if any(g["id"] == gid for g in data["groups"]):
            raise ValueError(f"Group '{label}' exists already")
        data["groups"].append({"id": gid, "label": label})
        self.save(data)
        return gid

    def rename_group(self, gid: str, label: str) -> None:
        data = self._load()
        group = next((g for g in data["groups"] if g["id"] == gid), None)
        if group is None:
            raise ValueError("Unknown group")
        group["label"] = str(label or "").strip() or group["label"]
        self.save(data)

    def delete_group(self, gid: str) -> None:
        data = self._load()
        if any(e.get("group") == gid for e in data["tags"].values()):
            raise ValueError("Move or delete the group's tags first")
        data["groups"] = [g for g in data["groups"] if g["id"] != gid]
        self.save(data)

    def replace(self, old: str, new: str | None) -> None:
        """Rename ``old`` to ``new`` (merge, if ``new`` exists), or delete it (``new`` None)."""
        data = self._load()
        if old not in data["tags"]:
            raise ValueError(f"'{old}' is not in the list")
        entry = data["tags"].pop(old)
        if new:
            if not SLUG.match(new):
                raise ValueError(f"'{new}': use lowercase letters, digits and hyphens")
            target = data["tags"].get(new)
            if target is None:
                data["tags"][new] = entry
                if old not in entry.get("aliases", []):
                    entry.setdefault("aliases", []).append(old)  # file names that said 'old' still match
            else:  # merge: the target keeps its label and group, and gains the aliases
                target["aliases"] = clean_list((target.get("aliases") or []) + (entry.get("aliases") or []) + [old])
                target["implies"] = [i for i in clean_list((target.get("implies") or []) + (entry.get("implies") or []))
                                     if i != new]
        for other_id, other in data["tags"].items():
            implies = [new if i == old else i for i in other.get("implies") or [] if new or i != old]
            other["implies"] = [i for i in clean_list(implies) if i and i != other_id]
        tools = data.get("portal_tools") or {}
        for tool, tags in tools.items():
            tools[tool] = clean_list([new if t == old else t for t in tags if new or t != old])
        self.save(data)
