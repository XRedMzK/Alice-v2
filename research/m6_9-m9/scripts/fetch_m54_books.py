"""Finite official Project Gutenberg mirror subset, with per-book rights metadata.

The publisher's US public-domain statement is not generalized worldwide.
Every creative agent (including translators/editors) must have a recorded death
at/before1920; preparation separately requires dated old-edition front matter.
No generated book content or web crawling is used. All source bytes retained.
"""
from __future__ import annotations
import argparse,hashlib,json,re,sys,tarfile,time,urllib.error,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.fetch_m54_sources import Fetcher,dump,sha
NS={'dc':'http://purl.org/dc/terms/','pg':'http://www.gutenberg.org/2009/pgterms/','rdf':'http://www.w3.org/1999/02/22-rdf-syntax-ns#'}
ATTR='{'+NS['rdf']+'}about';LIMIT=2500;PG_CAP=3*1024**3

def text(e,path):return (e.findtext(path,namespaces=NS) or '').strip()
def eligible_metadata(raw):
 r=ET.fromstring(raw);book=r.find('pg:ebook',NS)
 if book is None:return None
 ident=book.attrib.get(ATTR,'');m=re.search(r'(\d+)$',ident)
 if not m:return None
 language=text(book,'dc:language/rdf:Description/rdf:value');rights=text(book,'dc:rights');title=text(book,'dc:title')
 if language not in ('en','ru') or rights.casefold()!='public domain in the usa.':return None
 agents=[]
 for agent in book.findall('.//pg:agent',NS):
  name=text(agent,'pg:name');died=text(agent,'pg:deathdate');born=text(agent,'pg:birthdate');uri=agent.attrib.get(ATTR)
  if not re.fullmatch(r'-?\d+',died) or int(died)>1920 or not uri or not name:return None
  agents.append({'name':name,'birth':born,'death':int(died),'publisher_agent_uri':uri})
 if not agents or book.find('dc:creator',NS) is None:return None
 # Distinct source editions of one title remain a related author/work group.
 authors=sorted({a['publisher_agent_uri'] for a in agents});group='pg-author:'+hashlib.sha256('\n'.join(authors).encode()).hexdigest()[:24]
 return {'id':int(m[1]),'title':title,'domain':language,'publisher_rights':rights,'creative_agents':agents,'group':group,'publisher_issued':text(book,'dc:issued'),'publisher_rdf_sha256':hashlib.sha256(raw).hexdigest(),'jurisdiction_scope':'Publisher public-domain-US assertion plus all credited creative agents died≤1920; not a blanket worldwide license. Dated old source-edition evidence required separately before training.'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--sources',type=Path,default=ROOT/'data/m5_4/sources-v1');p.add_argument('--limit',type=int,default=LIMIT);a=p.parse_args()
 if not 1<=a.limit<=LIMIT:raise ValueError('Declared finite2500book maximum')
 f=Fetcher(a.sources);policy={'kind':'alice.m54.per-book-curation-policy.v1','created_unix':time.time(),'maximum_books':LIMIT,'maximum_book_source_payload_bytes':PG_CAP,'creative_agent_death_maximum':1920,'required_publisher_rights':'Public domain in the USA.','required_source_edition_evidence':'Copyright/imprint edition-year evidence≤1920 in book front matter, checked before literal training data accepted; unknown evidence rejected.','publisher_metadata':'Official complete RDF snapshot; cached RDF + exact book text SHA retained.','mirror':'https://gutenberg.pglaf.org (listed by publisher MIRRORS.ALL)','mirror_discovery_source':'https://www.gutenberg.org/MIRRORS.ALL','access_scope':'One-request-at-a-time finite mirror subset, not human website search/page crawling.','model_metrics_used':False};policypath=a.sources/'book_curation_policy.json'
 if not policypath.exists():dump(policypath,policy)
 f.file('rdf-files.tar.bz2','https://www.gutenberg.org/cache/epub/feeds/rdf-files.tar.bz2',limit=512*1024**2)
 candidates=[]
 with tarfile.open(a.sources/'rdf-files.tar.bz2','r|bz2') as t:
  for item in t:
   if item.isfile() and item.name.endswith('.rdf') and item.size<1000000:
    meta=eligible_metadata(t.extractfile(item).read())
    if meta:candidates.append(meta)
 candidates.sort(key=lambda r:(0 if r['domain']=='ru' else 1,hashlib.sha256(f'5450:{r["id"]}'.encode()).hexdigest()))
 dump(a.sources/'book_candidate_manifest.json',{'policy_sha256':sha(policypath),'eligible_metadata_count':len(candidates),'selected_candidate_count':min(a.limit,len(candidates)),'selected':candidates[:a.limit],'RDF_source_sha256':sha(a.sources/'rdf-files.tar.bz2'),'no_model_results_used':True})
 records=[];book_bytes=0;fails=[];start_payload=f.state['payload_bytes']
 for record in candidates[:a.limit]:
  f.guard()
  if f.state['payload_bytes']-start_payload>=PG_CAP:break
  ident=record['id'];key=f'books/pg{ident}.txt';url=f'https://gutenberg.pglaf.org/cache/epub/{ident}/pg{ident}.txt'
  try:
   receipt=f.file(key,url,limit=16*1024**2);book_bytes+=receipt['bytes'];records.append({**record,'key':key,'source':receipt,'RDF_catalog_key':'rdf-files.tar.bz2','curation_policy_sha256':sha(policypath)})
  except (urllib.error.HTTPError,TimeoutError,ValueError) as e:
   if isinstance(e,TimeoutError):raise
   fails.append({'id':ident,'type':type(e).__name__,'HTTP_status':getattr(e,'code',None)})
  dump(a.sources/'book_sources.json',{'kind':'alice.m54.pinned-book-sources.v1','policy_sha256':sha(policypath),'records':records,'failed_candidates':fails,'actual_book_payload_bytes':f.state['payload_bytes']-start_payload,'actual_complete_book_bytes':book_bytes,'candidate_count':len(candidates),'selected_limit':a.limit,'complete':False})
  time.sleep(.2)
 dump(a.sources/'book_sources.json',{'kind':'alice.m54.pinned-book-sources.v1','policy_sha256':sha(policypath),'records':records,'failed_candidates':fails,'actual_book_payload_bytes':f.state['payload_bytes']-start_payload,'actual_complete_book_bytes':book_bytes,'candidate_count':len(candidates),'selected_limit':a.limit,'complete':True})
 print(json.dumps({'books_complete':len(records),'failed':len(fails),'book_bytes':book_bytes,'elapsed_s':time.time()-f.state['first_bulk_unix']}),flush=True)
if __name__=='__main__':main()
