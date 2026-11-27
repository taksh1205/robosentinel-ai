import pytest
from robot_attention.evidence import review_evidence

def test_review_priority_and_provenance():
    rows=review_evidence({'threshold':.2,'frames':[{'frame':0,'seconds':0,'novelty':.1,'objects':[]},{'frame':1,'seconds':.1,'novelty':.3,'objects':[{'track_id':4,'displacement':.1}]}]})
    assert rows[0]['priority']==2 and rows[0]['evidence'][1]['track_id']==4
    assert rows[1]['priority']==0 and 'unknown' in rows[1]['interpretation']

def test_invalid_score():
    with pytest.raises(ValueError):
        review_evidence({'threshold':.2,'frames':[{'novelty':float('nan')}]})
