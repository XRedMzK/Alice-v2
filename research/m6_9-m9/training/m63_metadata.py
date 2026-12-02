"""Typed, provenance-preserving M6.3 metadata; no text or genre inference.

An attributed original author, another credited creative agent, declared source
form, and a previously qualified genre are different fields. This adapter does
not parse names out of titles/attribution prose or upgrade Unknown from format.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
import hashlib
import json


UNKNOWN = "Unknown/unclassified"
GENRES = ("Narrative", "Education", "Explanatory", "Dialogue-like CLM",
          "Encyclopedic", "Code", UNKNOWN)
GENRE_MAP = {"narrative": "Narrative", "human_fiction": "Narrative",
             "encyclopedic": "Encyclopedic", "cached_new_wikipedia": "Encyclopedic",
             "education_technical": "Education", "historical_education_science": "Education",
             "structured_dialogue_clm": "Dialogue-like CLM",
             "historical_literary_drama": "Dialogue-like CLM"}


def require(value, message):
    if not value:
        raise ValueError(message)


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def valid_name(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 4096


def typed_attributes(metadata, domain, source_id):
    """Map exact preserved fields, retaining roles and evidence for every claim.

    ``original_creator_keys`` in qualified PG metadata was derived from the
    publisher RDF's direct dc:creator nodes, while creative_agents contains all
    roles. Only matching keys (or explicit role=author) are original authors.
    Source-local short labels are not merged with canonical identities.
    """
    require(isinstance(metadata, dict) and domain in ("ru", "en", "code"), "Invalid metadata/domain")
    authors, agents, seen = [], [], set()

    def add(identity, name, field, evidence=None):
        require(valid_name(identity), "Invalid author identity")
        if identity not in seen:
            seen.add(identity)
            authors.append({"identity": identity, "name": name, "field": field, "evidence": evidence})

    synthetic = bool(metadata.get("synthetic_generator")) or "tinystories" in source_id.casefold() or "tiny-v2" in source_id.casefold()
    creators = metadata.get("creators", [])
    require(isinstance(creators, list), "creators is not a list")
    qualified_names = set()
    for creator in creators:
        require(isinstance(creator, dict), "Invalid creators entry")
        name = creator.get("name")
        role = str(creator.get("role", "")).casefold()
        primary = creator.get("captured_primary_author")
        is_author = role in ("author", "original_author", "aut") or (
            creator.get("full_identity_observed") is True and isinstance(primary, dict)
            and valid_name(primary.get("path")) and valid_name(primary.get("sha256")))
        agents.append({"name": name, "identity": creator.get("publisher_url"),
                       "role": "author" if is_author else role or "unspecified_creator",
                       "field": "creators", "evidence": primary})
        if is_author and valid_name(name):
            qualified_names.add(name.strip())
    canonical = metadata.get("author_canonical")
    if not synthetic and valid_name(canonical):
        canonical = canonical.strip()
        add("canonical:" + canonical, canonical, "author_canonical",
            metadata.get("creator_qualification") or metadata.get("creator_alias_qualification"))
        for name in sorted(qualified_names - {canonical}):
            add("canonical:" + name, name, "creators.captured_primary_author")
    elif not synthetic:
        for name in sorted(qualified_names):
            add("canonical:" + name, name, "creators.captured_primary_author")

    original = metadata.get("original_creator_keys", [])
    require(isinstance(original, list) and all(valid_name(x) for x in original), "Invalid original creator keys")
    original = set(original)
    creative = metadata.get("creative_agents", [])
    require(isinstance(creative, list), "creative_agents is not a list")
    matched = set()
    for agent in creative:
        require(isinstance(agent, dict), "Invalid creative_agents entry")
        ident, name = agent.get("publisher_agent_uri"), agent.get("name")
        role = str(agent.get("role", "")).casefold()
        is_author = ident in original or role in ("author", "original_author", "aut")
        agents.append({"name": name, "identity": ident, "role": "author" if is_author else role or "unspecified_creative_agent",
                       "field": "creative_agents", "evidence": "original_creator_keys" if ident in original else None})
        if not synthetic and is_author and valid_name(ident) and valid_name(name):
            add("pg-agent:" + ident, name.strip(), "creative_agents+original_creator_keys",
                {"RDF_record_sha256": metadata.get("RDF_record_sha256"), "RDF_catalog_key": metadata.get("RDF_catalog_key")})
            matched.add(ident)
    if not synthetic and not valid_name(canonical):
        for key in sorted(original - matched):
            # The original qualified alias is retained as an identity, never a
            # guessed matching member of the mixed creative_agents list.
            add("qualified-original-key:" + key, None, "original_creator_keys")

    assertion = metadata.get("publisher_public_domain_assertion", {})
    require(isinstance(assertion, dict), "Invalid publisher author assertion")
    if not synthetic and not authors:
        name = assertion.get("author_full") or assertion.get("author")
        if valid_name(name):
            # A short publisher label is source-local; do not claim that all
            # publishers' spelling variants are distinct or merged people.
            add("publisher-label:" + source_id + ":" + name.strip(), name.strip(),
                "publisher_public_domain_assertion.author_full" if assertion.get("author_full") else "publisher_public_domain_assertion.author")
    if not synthetic and not authors:
        value = metadata.get("author") or metadata.get("authors")
        values = [value] if isinstance(value, str) else value if isinstance(value, list) else []
        if all(valid_name(x) for x in values):
            for name in values:
                add("explicit-label:" + source_id + ":" + name.strip(), name.strip(), "author/authors")

    raw_form = metadata.get("source_declared_form") or metadata.get("declared_source_form")
    form_field = "source_declared_form" if metadata.get("source_declared_form") else "declared_source_form" if raw_form else None
    if raw_form in ("synthetic short story", "synthetic_short_story"):
        form = "synthetic_short_story"
    elif isinstance(raw_form, str) and raw_form.strip():
        form = raw_form.strip()
    else:
        form = UNKNOWN
    raw_genre = metadata.get("verified_genre")
    genre_field = "verified_genre" if raw_genre else None
    if not raw_genre:
        raw_genre = metadata.get("genre") or metadata.get("bucket")
        genre_field = "genre" if metadata.get("genre") else "bucket" if raw_genre else None
    genre = raw_genre if raw_genre in GENRES else GENRE_MAP.get(raw_genre, UNKNOWN)
    if domain == "code":
        genre = "Code"
        genre_basis = "qualified_code_domain"
    else:
        genre_basis = "explicit_qualified_metadata:" + genre_field if genre != UNKNOWN and genre_field else "unqualified_or_absent"
    if synthetic and not form_field:
        # A source identity is not sufficient to invent an explicit format.
        form = UNKNOWN
    return {"authors": authors, "credited_agents": agents, "original_creator_keys": sorted(original),
            "author": compact([a["identity"] for a in authors]) if authors else UNKNOWN,
            "author_known": int(bool(authors)), "author_scope": "attributed identities; not globally deduplicated human people",
            "source_declared_form": form, "source_form_field": form_field,
            "source_declared_form_literal": raw_form, "genre": genre,
            "genre_basis": genre_basis, "original_genre_attribute": raw_genre,
            "genre_is_full_text_independently_verified": False,
            "synthetic_source": synthetic}


def metadata_leaf(source, index):
    require(type(index) is int and 0 <= index < len(source), "Metadata index outside role")
    if hasattr(source, "parent") and hasattr(source, "ends") and not hasattr(source, "windows"):
        origin = bisect_right(source.ends, index)
        if origin == 0:
            return metadata_leaf(source.parent, index)
        return metadata_leaf(source.segments[origin - 1], index - source.ends[origin - 1])
    if hasattr(source, "parent") and hasattr(source, "ends"):
        if index < len(source.windows):
            parent, count = map(int, source.windows[index])
            leaf, row = metadata_leaf(source.parent, parent)
            require(int(row[2]) == count, "Selected M62 count differs")
            return leaf, row
        origin = bisect_right(source.ends, index)
        return metadata_leaf(source.segments[origin - 1], index - source.ends[origin - 1])
    if hasattr(source, "selection") and hasattr(source, "source"):
        parent = index if source.selection is None else int(source.selection[index, 0])
        leaf, row = metadata_leaf(source.source, parent)
        if source.selection is not None:
            require(int(row[2]) == int(source.selection[index, 1]), "Historical selection differs")
        return leaf, row
    if hasattr(source, "ends") and hasattr(source, "segments"):
        origin = bisect_right(source.ends, index)
        return metadata_leaf(source.segments[origin], index - (source.ends[origin - 1] if origin else 0))
    if hasattr(source, "segments"):
        if source.split != "train":
            return metadata_leaf(source.segments[1], index)
        origin, parent, count = map(int, source.windows[index])
        leaf, row = metadata_leaf(source.segments[origin], parent)
        require(int(row[2]) == count, "Historical virtual count differs")
        return leaf, row
    return source, source.windows[index]


class MetadataAttributes:
    """Bounded cache: metadata-only SQL, no token/text payload SELECT."""
    def __init__(self):
        self.cache, self.columns = OrderedDict(), {}

    def get(self, source, index):
        leaf, row = metadata_leaf(source, index)
        no, _, count = map(int, row)
        connection = leaf.connection
        key = leaf.manifest_sha256, leaf.split, no
        if key not in self.cache:
            if id(connection) not in self.columns:
                self.columns[id(connection)] = {r[1] for r in connection.execute("PRAGMA table_info(documents)")}
            fields = [x for x in ("doc_id", "domain", "source_id", "metadata_json") if x in self.columns[id(connection)]]
            require(set(fields) == {"doc_id", "domain", "source_id", "metadata_json"}, "Missing source metadata columns")
            raw = connection.execute("SELECT " + ",".join(fields) + " FROM documents WHERE doc_no=?", (no,)).fetchone()
            require(raw is not None, "Missing original document")
            doc = dict(zip(fields, raw))
            metadata = json.loads(doc["metadata_json"] or "{}")
            attributes = typed_attributes(metadata, doc["domain"], doc["source_id"])
            identity = hashlib.sha256((leaf.manifest_sha256 + ":" + leaf.split + ":" + str(no)).encode()).hexdigest()
            self.cache[key] = {**attributes, "doc_key": identity, "doc_id": doc["doc_id"], "domain": doc["domain"],
                               "source_id": doc["source_id"], "leaf_manifest_sha256": leaf.manifest_sha256, "doc_no": no,
                               "canonical_metadata_sha256": hashlib.sha256(compact(metadata).encode()).hexdigest()}
            if len(self.cache) > 8192:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return {**self.cache[key], "window_index": index, "target_count": count}
