"""business.py - Phase 3, step 3.1: load a business profile from its folder.

The engine is the same for every business; WHAT the agent knows and who it speaks
for comes from a folder:

    businesses/
      saffron_lane/
        profile.yaml          <- name, description, agent name, languages
        knowledge/*.md        <- the documents the agent answers from (RAG, steps 3.2+)

Which business a call is for: --business on the command line, or DEFAULT_BUSINESS
in .env. In Phase 5 it will come from the phone number the caller dialled.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
BUSINESSES_DIR = ROOT / "businesses"
DEFAULT_BUSINESS = os.getenv("DEFAULT_BUSINESS", "saffron_lane")

REQUIRED = ("id", "name", "description", "agent_name", "languages")


class BusinessError(Exception):
    """A profile is missing or broken - raised BEFORE the call starts, with a clear reason."""


@dataclass(frozen=True)
class Business:
    id: str
    name: str                 # "Saffron Lane"
    description: str          # "an online store in India that sells ..."
    agent_name: str           # "Sneha"
    languages: tuple[str, ...]
    folder: Path
    # Words the voice says badly -> how to write them so it says them well.
    # Only the AUDIO changes (phase2/voice.py fix_pronunciation). Optional.
    pronunciations: dict[str, str] = field(default_factory=dict)

    @property
    def knowledge_dir(self) -> Path:
        return self.folder / "knowledge"

    def knowledge_files(self) -> list[Path]:
        return sorted(self.knowledge_dir.glob("*.md")) + sorted(self.knowledge_dir.glob("*.txt"))


def available_businesses() -> list[str]:
    return sorted(p.parent.name for p in BUSINESSES_DIR.glob("*/profile.yaml"))


def load_business(business_id: str | None = None) -> Business:
    business_id = (business_id or DEFAULT_BUSINESS).strip()
    folder = BUSINESSES_DIR / business_id
    profile = folder / "profile.yaml"
    if not profile.exists():
        raise BusinessError(f"no business '{business_id}' (expected {profile}). "
                            f"Available: {', '.join(available_businesses()) or 'none'}")

    try:
        data = yaml.safe_load(profile.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise BusinessError(f"{profile} is not valid YAML: {e}") from e

    missing = [k for k in REQUIRED if not data.get(k)]
    if missing:
        raise BusinessError(f"{profile} is missing: {', '.join(missing)}")
    if data["id"] != business_id:
        raise BusinessError(f"{profile}: id '{data['id']}' must match its folder name '{business_id}'")

    from languages import LANGUAGES          # phase1/languages.py
    langs = tuple(str(c).lower() for c in data["languages"])
    unknown = [c for c in langs if c not in LANGUAGES]
    if unknown:
        raise BusinessError(f"{profile}: unsupported language(s) {unknown}. "
                            f"Supported: {', '.join(LANGUAGES)}")

    business = Business(
        id=business_id,
        name=str(data["name"]).strip(),
        description=" ".join(str(data["description"]).split()),
        agent_name=str(data["agent_name"]).strip(),
        languages=langs,
        folder=folder,
        pronunciations={str(k): str(v) for k, v in (data.get("pronunciations") or {}).items()},
    )
    if not business.knowledge_files():
        raise BusinessError(f"{business.knowledge_dir} has no .md or .txt documents")
    return business


if __name__ == "__main__":
    # Quick check:  python phase3/business.py [business_id]
    import sys
    sys.path.insert(0, str(ROOT / "phase1"))
    sys.stdout.reconfigure(encoding="utf-8")
    b = load_business(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"🏢 {b.name} ({b.id}) - {b.description}")
    print(f"   agent: {b.agent_name} | languages: {', '.join(b.languages)}")
    for f in b.knowledge_files():
        print(f"   📄 {f.name:28s} {len(f.read_text(encoding='utf-8').split()):4d} words")
