"""Offline HTTP protocol tests: no live Groq/Ollama keys or servers required."""
from __future__ import annotations
import json
import httpx
from revenue_risk.llm import LLMClient


def test_ollama_nonstreaming_json_mode(monkeypatch,toy):
    outbound=[]
    def fake_post(url,**kwargs):
        outbound.append((url,kwargs))
        return httpx.Response(200,request=httpx.Request('POST',url),json={
           'message':{'content':'{"reviews":[]}'},'done':True})
    monkeypatch.setattr(httpx,'post',fake_post)
    client=LLMClient('ollama',model='qwen2.5:7b')
    assert client.json([{'role':'user','content':'Return JSON'}],toy)=={'reviews':[]}
    assert outbound[0][0].endswith('/api/chat')
    assert outbound[0][1]['json']['format']=='json'
    assert outbound[0][1]['json']['stream'] is False


def test_transport_failure_keeps_rows_pending(monkeypatch,toy):
    from revenue_risk.extract import run_extract
    from revenue_risk.llm import LLMError
    class Gone:
        model='mock'
        def json(self,*args,**kwargs):raise LLMError('Provider unavailable')
    before=toy.one("SELECT COUNT(*) n FROM extractions WHERE status='llm'")['n']
    report=run_extract(toy,'ollama',llm=Gone(),limit=2,batch_size=1,pause=0,overwrite=True)
    assert report['processed']==0
    assert 'stopped_reason' in report
    after=toy.one("SELECT COUNT(*) n FROM extractions WHERE status='llm'")['n']
    assert after==before

def test_schema_500_retries_plain_json(monkeypatch, toy):
    formats = []
    def post(url, **kwargs):
        fmt = kwargs['json']['format']
        formats.append(fmt)
        req = httpx.Request('POST', url)
        if fmt != 'json':
            return httpx.Response(500, request=req, json={'error':'schema failure'})
        return httpx.Response(200, request=req, json={'message':{'content':'{"reviews":[]}'}})
    monkeypatch.setattr(httpx, 'post', post)
    client = LLMClient()
    schema = {'type':'object'}
    assert client.json([], toy, schema=schema) == {'reviews':[]}
    assert formats == [schema,'json']
