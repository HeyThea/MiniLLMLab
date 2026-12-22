"""Validated SID catalogs, supporting variable semantic sequence lengths."""

import re
from collections import defaultdict

from minionerec.core.artifacts import object_digest, read_json


class Catalog:
    def __init__(self, mapping):
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("SID index must be a nonempty mapping")
        self.mapping = {}
        self.sid_to_items = defaultdict(list)
        for item_id, parts in mapping.items():
            if (not isinstance(parts, list) or not parts
                    or any(not isinstance(p, str) or not re.fullmatch(r"<[^<>\s]+>", p)
                           for p in parts)):
                raise ValueError(f"Invalid SID parts for item {item_id}")
            self.mapping[str(item_id)] = parts
            self.sid_to_items["".join(parts)].append(str(item_id))
        self.tokens = sorted({token for parts in self.mapping.values() for token in parts})
        self.sids = sorted(self.sid_to_items)
        self.fingerprint = object_digest(self.mapping)

    @classmethod
    def load(cls, path):
        return cls(read_json(path))

    def diagnostics(self):
        collisions = {sid: ids for sid, ids in self.sid_to_items.items() if len(ids) > 1}
        return {"items": len(self.mapping), "unique_sids": len(self.sids),
                "sid_tokens": len(self.tokens),
                "semantic_lengths": sorted({len(parts) for parts in self.mapping.values()}),
                "collision_groups": len(collisions),
                "items_in_collision_groups": sum(map(len, collisions.values())),
                "metric_unit": "complete SID; colliding items cannot be distinguished",
                "catalog_sha256": self.fingerprint}

    def allowed_prefixes(self, tokenizer):
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must define EOS")
        allowed = defaultdict(set)
        maximum = 0
        for sid in self.sids:
            sequence = tokenizer.encode(sid + "\n", add_special_tokens=False)
            sequence = list(sequence) + [tokenizer.eos_token_id]
            if tokenizer.eos_token_id in sequence[:-1]:
                raise ValueError("SID encoding contains an internal EOS")
            maximum = max(maximum, len(sequence))
            for end, token in enumerate(sequence):
                allowed[tuple(sequence[:end])].add(token)
        return {prefix: sorted(tokens) for prefix, tokens in allowed.items()}, maximum
