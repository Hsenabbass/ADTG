"""Reproduce the expanded AIT audit. Standard library; raw data stays in --cache-dir.

python3 docs/data/audit_ait_corpus.py --cache-dir /tmp/ait-audit --download --output /tmp/ait-audit/audit.json

Downloads the 96 MB ADS archive, archive directories, and selected raw members.
It does not download the multi-GB raw archives. LANL is a documentation-only alternative.
"""
import argparse, bisect, collections, datetime as dt, hashlib, io, json, re, sys
import urllib.request, zipfile
from pathlib import Path
sys.dont_write_bytecode = True
from inspect_ait_sample import RangeReader

RECORDS = ('5789064', '19483937', '8263181', '13168643')
RAW_FILES = {
 'vpn.sample': ('gather/vpn/logs/openvpn.log', None),
 'audit.sample': ('gather/intranet_server/logs/audit/audit.log', None),
 'dns.full': ('gather/inet-dns/logs/dnsmasq.log', None),
 'dns_internal.full': ('gather/inet-firewall/logs/dnsmasq.log', None),
 'suricata.sample': ('gather/intranet_server/logs/suricata/eve.json', 262144),
 'exim.sample': ('gather/mail/logs/exim4/mainlog.2', None),
 'horde.sample': ('gather/mail/logs/horde/horde-error.log', None),
 'ssh_old.sample': ('gather/intranet_server/logs/auth.log.1', None),
 'ssh_new.sample': ('gather/intranet_server/logs/auth.log', None),
 'mail_raw.sample': ('gather/mail/logs/mail.log', None),
}
for rotation in range(1, 5):
 member = f'gather/intranet_server/logs/apache2/intranet.smith.russellmitchell.com-access.log.{rotation}'
 RAW_FILES['http_' + member.rsplit('/', 1)[1]] = (member, None)
FAMILIES = {
 'authentication': r'/auth\.log', 'mail': r'/mail\.(log|info)',
 'suricata_eve': r'/suricata/eve\.json', 'dns': r'/dnsmasq\.log',
 'vpn': r'/openvpn/|openvpn\.log', 'audit': r'/audit/',
 'http': r'/apache2/|/nginx/', 'samba': r'/samba/|/(log\.smbd|smbd\.log)',
 'exim': r'/exim4/', 'horde': r'horde', 'syslog': r'/syslog',
}

def require_download(enabled):
 if not enabled: raise ValueError('Cache incomplete; use --download for public source retrieval')

def metadata(cache, enabled):
 result = {}
 for record in RECORDS:
  path = cache / (record + '.json')
  if not path.exists():
   require_download(enabled)
   with urllib.request.urlopen('https://zenodo.org/api/records/' + record, timeout=60) as r:
    data = json.load(r)
   path.write_text(json.dumps(data, indent=2))
  result[record] = json.loads(path.read_text())
 return result

def inventory(cache, meta, enabled):
 result = {}
 for f in sorted(meta['19483937']['files'], key=lambda x:x['key']):
  if not f['key'].endswith('_no-pcaps.zip'): continue
  scenario = f['key'].replace('_no-pcaps.zip', ''); path = cache / (scenario + '_members.json')
  if not path.exists():
   require_download(enabled)
   with zipfile.ZipFile(RangeReader(f['links']['self'], f['size'])) as z:
    members = [dict(name=i.filename, bytes=i.file_size, compressed=i.compress_size) for i in z.infolist() if not i.is_dir()]
   path.write_text(json.dumps(members, indent=2))
  members = json.loads(path.read_text())
  logs = [m for m in members if m['name'].startswith('gather/') and '/logs/' in m['name']]
  families = {}
  for family, pattern in FAMILIES.items():
   items = [m for m in logs if re.search(pattern,m['name'])]
   families[family] = dict(files=len(items),nonempty_files=sum(m['bytes']>0 for m in items),
    bytes=sum(m['bytes'] for m in items),hosts=sorted({m['name'].split('/')[1] for m in items}))
  result[scenario] = dict(archive=f['key'],archive_bytes=f['size'],archive_checksum=f['checksum'],
   member_bytes=sum(m['bytes'] for m in members),log_bytes=sum(m['bytes'] for m in logs),
   log_hosts=sorted({m['name'].split('/')[1] for m in logs}),families=families)
 return result

def raw_samples(cache, meta, enabled):
 missing = [name for name in RAW_FILES if not (cache/name).exists()]
 f = next(f for f in meta['19483937']['files'] if f['key']=='russellmitchell_no-pcaps.zip')
 if missing:
  require_download(enabled)
  with zipfile.ZipFile(RangeReader(f['links']['self'],f['size'])) as z:
   for name in missing:
    member, prefix = RAW_FILES[name]
    with z.open(member) as r: data = r.read(prefix) if prefix else r.read()
    if prefix: data=data.rsplit(b'\n',1)[0]+b'\n'
    (cache/name).write_bytes(data)
 return {name:dict(member=member,archive=f['key'],source_record='19483937',
  full_member=prefix is None,bytes=(cache/name).stat().st_size,
  sha256=hashlib.sha256((cache/name).read_bytes()).hexdigest())
  for name,(member,prefix) in RAW_FILES.items()}

def ads_archive(cache, meta, enabled):
 path=cache/'ait_ads.zip'; f=next(f for f in meta['8263181']['files'] if f['key']=='ait_ads.zip')
 if not path.exists():
  require_download(enabled); partial=path.with_suffix('.part')
  with urllib.request.urlopen(f['links']['self'],timeout=120) as r,partial.open('wb') as w:
   while block:=r.read(1024*1024): w.write(block)
  partial.replace(path)
 if path.stat().st_size!=f['size'] or 'md5:'+hashlib.md5(path.read_bytes()).hexdigest()!=f['checksum']:
  raise ValueError('ADS archive size/checksum mismatch; retrieve a clean archive')

def nds_schema(cache, meta, enabled):
 path=cache/'nds_schema.json'
 if not path.exists():
  require_download(enabled); f=next(f for f in meta['13168643']['files'] if f['key']=='russellmitchell_netflows.zip')
  rows={}
  with zipfile.ZipFile(RangeReader(f['links']['self'],f['size'])) as z:
   for name in ('tcp_complete.csv','tcp_nocomplete.csv','udp_complete.csv'):
    with z.open(name) as r: header=r.readline().decode().strip(); sample=r.readline().decode().strip()
    rows[name]=dict(header=header,sample=sample)
  path.write_text(json.dumps(dict(record='13168643',archive=f['key'],checksum=f['checksum'],members=rows),indent=2))
 return json.loads(path.read_text())

def audit_alerts(out):
 p=out/'ait_ads.zip'
 def time(s):return dt.datetime.fromisoformat(s.replace('Z','+00:00'))
 results={};total=collections.Counter();signatures=set()
 with zipfile.ZipFile(p) as z:
  for scenario in sorted({n.split('_')[0] for n in z.namelist()}):
   auth={'mail':{},'ssh':{}};net=[];programs=collections.Counter();rules=collections.Counter();hosts=collections.defaultdict(set);missing=collections.Counter();n=0
   with z.open(scenario+'_wazuh.json') as raw:
    for line,b in enumerate(raw,1):
     a=json.loads(b);n+=1;d=a.get('data',{});r=a.get('rule',{});pre=a.get('predecoder',{});ip=a.get('agent',{}).get('ip');host=pre.get('hostname');text=a.get('full_log','');prog=pre.get('program_name','(none)');programs[prog]+=1
     if host and ip:hosts[host].add(ip)
     if 'suricata' in r.get('groups',[]) and d.get('event_type')=='alert':
      if all(d.get(k) for k in ('timestamp','src_ip','dest_ip')):
       net.append((time(d['timestamp']),d['src_ip'],d['dest_ip'],line));signatures.add(d.get('alert',{}).get('signature_id'))
      else:missing['network']+=1
     if r.get('id') in ('9701','9705'):
      m=re.search(r'user=<([^>]*)>',text);rules[r['id']]+=1
      if m and m[1] and host and ip:auth['mail'].setdefault((host,text),(time(a['@timestamp']),ip,host,m[1],line))
      else:missing['mail']+=1
     if prog=='sshd':
      m=re.search(r': (Accepted|Failed) (?:publickey|password) for (?:invalid user )?(\S+) from (\S+) port (\d+)',text)
      if m and host and ip:auth['ssh'].setdefault((host,text),(time(a['@timestamp']),ip,host,m[2],line))
   with z.open(scenario+'_aminer.json') as raw:aminer=sum(1 for l in raw if l.strip())
   coverage={}
   for kind,events in auth.items():
    h=collections.defaultdict(list)
    for e in events.values():h[e[1]].append(e)
    for eventsip in h.values():eventsip.sort()
    times={ip:[e[0] for e in es] for ip,es in h.items()};c=collections.Counter();byhost=collections.Counter()
    for t,src,dst,line in net:
     prev=[]
     for ip in {src,dst}:
      j=bisect.bisect_right(times.get(ip,[]),t-dt.timedelta(seconds=1))
      if j:prev.append(h[ip][j-1])
     if prev:
      b=max(prev);c['prior']+=1;byhost[b[2]]+=1
      if (t-b[0]).total_seconds()<=3600:c['within1h']+=1
    coverage[kind]={'unique_events':len(events),'hosts':len(h),'accounts':len({(a[2],a[3]) for a in events.values()}),'prior':c['prior'],'within1h':c['within1h'],'by_host':dict(byhost)}
   results[scenario]={'alerts':n+aminer,'wazuh_non_suricata':n-len(net),'suricata':len(net),'aminer':aminer,'mail_notifications':sum(rules.values()),'coverage':coverage,'programs':dict(programs),'missing':dict(missing),'host_ip_pairs':{k:sorted(v) for k,v in hosts.items()},'network_first':min(a[0] for a in net).isoformat(),'network_last':max(a[0] for a in net).isoformat()}
   total.update({'alerts':n+aminer,'wazuh_non_suricata':n-len(net),'suricata':len(net),'aminer':aminer})
   print(scenario, n+aminer, 'alerts', flush=True)
 summary={'archive_md5':'43db6b1f0996e0024befd617706c50e9','archive_bytes':96202946,'totals':dict(total),'suricata_signatures':len(signatures),'coverage_rule':'same endpoint IP, auth time + 1 second <= network time; detector-selected authentication outcomes only','scenarios':results}
 return summary

def audit_raw_links(p):
 start=dt.datetime(2022,1,21);end=dt.datetime(2022,1,25)
 results={};allqueries={}
 for key in ('dns','dns_internal'):
  q=[];lines=(p/(key+'.full')).read_text().splitlines()
  for n,l in enumerate(lines,1):
   m=re.match(r'(Jan\s+\d+ \d+:\d+:\d+) .*query\[([^]]+)\] (\S+) from (\S+)',l)
   if m:
    t=dt.datetime.strptime('2022 '+m[1],'%Y %b %d %H:%M:%S')
    if start<=t<end:q.append(dict(line=n,time=t,query_type=m[2],domain=m[3],client=m[4]))
  allqueries[key]=q
  results[key]={'member':'gather/'+('inet-dns' if key=='dns' else 'inet-firewall')+'/logs/dnsmasq.log','full_member':True,'bytes':(p/(key+'.full')).stat().st_size,'sha256':hashlib.sha256((p/(key+'.full')).read_bytes()).hexdigest(),'all_lines':len(lines),'in_period_query_records':len(q),'clients':len({r['client'] for r in q}),'domains':len({r['domain'] for r in q}),'first':min(r['time'] for r in q).isoformat(),'last':max(r['time'] for r in q).isoformat()}
 http=[]
 for file in sorted(p/name for name in RAW_FILES if name.startswith('http_')):
  for n,l in enumerate(file.read_text().splitlines(),1):
   m=re.match(r'(\S+) \S+ \S+ \[([^]]+)\] "(\S+) (\S+) ([^"]+)" (\d+) (\S+)',l)
   if m:
    t=dt.datetime.strptime(m[2],'%d/%b/%Y:%H:%M:%S %z').replace(tzinfo=None)
    if start<=t<end:http.append(dict(file=file.name,line=n,time=t,client=m[1],method=m[3],path=m[4],status=m[6]))
 q=allqueries['dns_internal'];h=collections.defaultdict(list)
 for r in q:
  if r['domain']=='intranet.smith.russellmitchell.com':h[r['client']].append(r)
 for v in h.values():v.sort(key=lambda x:(x['time'],x['line']))
 times={ip:[r['time'] for r in rows] for ip,rows in h.items()};counts=collections.Counter();examples=[]
 for r in sorted(http,key=lambda x:(x['time'],x['file'],x['line'])):
  j=bisect.bisect_right(times.get(r['client'],[]),r['time']-dt.timedelta(seconds=1))
  if j:
   prev=h[r['client']][j-1];gap=(r['time']-prev['time']).total_seconds();counts['prior_same_domain']+=1
   if gap<=3600:counts['within1h']+=1
   if gap<=3600 and len(examples)<3 and r['client'] not in {x['client'] for x in examples}:examples.append({'dns_line':prev['line'],'dns_time':prev['time'].isoformat(),'dns_domain':prev['domain'],'dns_client':prev['client'],'http_member':r['file'],'http_line':r['line'],'http_time':r['time'].isoformat(),'client':r['client'],'method':r['method'],'path':r['path'],'status':r['status'],'gap_seconds':gap})
 results['http_join']={'members':'all four nonempty intranet vhost access-log rotations','http_records':len(http),'clients':len({r['client'] for r in http}),'first':min(r['time'] for r in http).isoformat(),'last':max(r['time'] for r in http).isoformat(),'target':'intranet.smith.russellmitchell.com','prior_same_domain':counts['prior_same_domain'],'within1h':counts['within1h'],'examples':examples,'join_rule':'same client IP, same server domain, DNS time + 1 second <= HTTP time; recorded raw clocks assumed UTC'}
 return results

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--cache-dir',type=Path,required=True)
 parser.add_argument('--download',action='store_true')
 parser.add_argument('--output',type=Path,required=True)
 args=parser.parse_args(); cache=args.cache_dir; cache.mkdir(parents=True,exist_ok=True)
 meta=metadata(cache,args.download); catalog=inventory(cache,meta,args.download)
 members=raw_samples(cache,meta,args.download); ads_archive(cache,meta,args.download)
 alerts=audit_alerts(cache); links=audit_raw_links(cache)
 with zipfile.ZipFile(cache/'ait_ads.zip') as z:
  with z.open('russellmitchell_aminer.json') as r: aminer_example=json.loads(r.readline())
 old={f['key']:(f['size'],f['checksum']) for f in meta['5789064']['files']}
 new={f['key']:(f['size'],f['checksum']) for f in meta['19483937']['files']}
 vpn=(cache/'vpn.sample').read_text().splitlines(); assignments=[]
 for n,line in enumerate(vpn,1):
  m=re.search(r'^(\S+ \S+) (\S+)/(\d+\.\d+\.\d+\.\d+):(\d+) MULTI: primary virtual IP .*: (\d+\.\d+\.\d+\.\d+)$',line)
  if m:assignments.append(dict(line=n,time=m[1],identity=m[2],remote_ip=m[3],virtual_ip=m[5]))
 audit_types=collections.Counter(re.search(r'type=([^ ]+)',l)[1] for l in (cache/'audit.sample').read_text().splitlines())
 http_lines=sum(len((cache/name).read_text().splitlines()) for name in RAW_FILES if name.startswith('http_'))
 result=dict(
  sources={r:dict(url='https://zenodo.org/records/'+r,files=[dict(name=f['key'],bytes=f['size'],checksum=f['checksum']) for f in m['files']]) for r,m in meta.items()},
  original_archive_metadata_matches={name:old[name]==new.get(name) for name in sorted(old)},
  raw_inventory=catalog,ads=alerts,raw_members=members,raw_links=links,
  aminer_schema_example=dict(member='russellmitchell_aminer.json',line=1,record=aminer_example),
  vpn=dict(peer_connection_lines=sum('Peer Connection Initiated' in l for l in vpn),
   assignment_records=len(assignments),identities=sorted({a['identity'] for a in assignments}),
   virtual_ips=sorted({a['virtual_ip'] for a in assignments}),example_assignments=assignments[:3]),
  audit_record_types=dict(audit_types),http_total_lines=http_lines,
  http_unparsed_or_requestless_lines=http_lines-links['http_join']['http_records'],
  nds_schema=nds_schema(cache,meta,args.download))
 args.output.parent.mkdir(parents=True,exist_ok=True)
 args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
 print('Wrote',args.output)

if __name__=='__main__': main()
