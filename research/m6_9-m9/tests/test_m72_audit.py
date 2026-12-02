import hashlib
import hmac
import json

import pytest

from scripts import m72_audit as audit
from training import m72_data as panel


def test_whole_value_and_tense_review_supplements_registered_score():
    _,b=panel.scenarios("canonical",panel.SEEDS[0])
    c=next(c for c in panel.cases(b,3) if c.metric=="timeline")
    for text in ("пироги, мороженое, шоколад", "пироги\nмороженое\nшоколад"):
        assert panel.score(c,text)
        assert not audit.questionable_positive(c,text)
    assert audit.questionable_positive(c,"пирогимороженоешоколад")
    current=next(c for c in panel.cases(b,3) if c.metric=="current")
    assert audit.questionable_positive(current,"я любила шоколад")


def test_offline_audit_rejects_tampered_signed_checkpoint(tmp_path):
    obj={"scope":"user/example","version":"v1","weights_sha256":"f"*64}
    key=hashlib.sha256(b"local-test").digest()
    sig=hmac.new(key,audit.canonical(obj),"sha256").hexdigest()
    path=tmp_path/"manifest.json"
    path.write_text(json.dumps({**obj,"signature":sig}))
    assert audit.signed(path,key)==obj
    path.write_text(json.dumps({**obj,"version":"v2","signature":sig}))
    with pytest.raises(ValueError,match="audit mismatch"):
        audit.signed(path,key)
