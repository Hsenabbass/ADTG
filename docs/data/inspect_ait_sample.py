"""Reproduce issue 2.1 checks using only Python's standard library.

python3 docs/data/inspect_ait_sample.py --cache-dir /tmp/adtg-21 --download \
    --output /tmp/adtg-21/checks.json

Downloads selected ZIP members via HTTP ranges; raw data stays in the cache.
"""

import argparse
import bisect
import collections
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.request
import zipfile


SOURCES = {
    "alerts": ("8263181", "ait_ads.zip", 96202946),
    "logs": ("5789064", "russellmitchell.zip", 7132670599),
}
FILES = {
    "russellmitchell_wazuh.json": (
        "alerts", "russellmitchell_wazuh.json",
        "da4b882de7df765d4fbedd772a5bf892e7a440580d3654c585d6d124bfb94832",
    ),
    "mail.log.1": (
        "logs", "gather/mail/logs/mail.log.1",
        "19ce87a8db86effb561cc8b8c7272800799ffea5b4759ea81b1c83cbaacf246f",
    ),
    "mail.log": (
        "logs", "gather/mail/logs/mail.log",
        "1f2f21f1c5183657974dfbefe48255de841e8feb006b1e4d2e8c93f67a08bbf3",
    ),
}


class RangeReader(io.RawIOBase):
    """Seekable remote ZIP input; reject full-file responses and large transfers."""

    def __init__(self, url, size):
        self.url, self.size, self.position, self.transferred = url, size, 0, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if self.position < 0:
            raise ValueError("Negative ZIP offset")
        return self.position

    def read(self, size=-1):
        size = min(self.size - self.position, size if size >= 0 else self.size)
        if size <= 0:
            return b""
        if self.transferred + size > 32 * 1024 * 1024:
            raise ValueError("32 MiB sample transfer limit exceeded")
        end = self.position + size - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-{end}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            expected = f"bytes {self.position}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("Server did not return the requested archive range")
            data = response.read(size + 1)
        if len(data) != size:
            raise ValueError("Unexpected range length")
        self.position += size
        self.transferred += size
        return data


def samples(cache, download):
    cache.mkdir(parents=True, exist_ok=True)
    for source, (record, archive, size) in SOURCES.items():
        missing = [name for name, item in FILES.items() if item[0] == source and not (cache / name).exists()]
        if missing:
            if not download:
                raise ValueError(f"Missing {missing}; use --download to fetch selected members")
            url = f"https://zenodo.org/api/records/{record}/files/{archive}/content"
            with zipfile.ZipFile(RangeReader(url, size)) as remote:
                for name in missing:
                    member = FILES[name][1]
                    if remote.getinfo(member).file_size > 64 * 1024 * 1024:
                        raise ValueError("Sample member exceeds 64 MiB")
                    data = remote.read(member)  # zipfile also validates the member CRC.
                    if hashlib.sha256(data).hexdigest() != FILES[name][2]:
                        raise ValueError(f"Unexpected source checksum: {member}")
                    (cache / name).write_bytes(data)
    manifest = []
    for name, (source, member, expected) in FILES.items():
        data = (cache / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Cached source checksum mismatch: {name}")
        record, archive, _ = SOURCES[source]
        manifest.append(dict(record=f"https://zenodo.org/records/{record}", archive=archive,
                             member=member, bytes=len(data), sha256=expected))
    return manifest


def timestamp(value):
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def inspect(cache, manifest):
    rows = [(line, json.loads(text)) for line, text in
            enumerate((cache / "russellmitchell_wazuh.json").read_text().splitlines(), 1)]
    auth, network, mapping = [], [], collections.defaultdict(set)
    missing_auth = missing_network = network_time_mismatches = 0
    locations = collections.Counter()
    for line, row in rows:
        host, ip = row.get("predecoder", {}).get("hostname"), row.get("agent", {}).get("ip")
        if host and ip:
            mapping[host].add(ip)
        rule, data = row.get("rule", {}), row.get("data", {})
        if rule.get("id") in {"9701", "9705"}:  # Actual Dovecot login outcomes only.
            user = re.search(r"user=<([^>]*)>", row.get("full_log", ""))
            if not (host and ip and user and user[1] and row.get("@timestamp")):
                missing_auth += 1
                continue
            locations[row["location"]] += 1
            auth.append(dict(line=line, time=timestamp(row["@timestamp"]), host=host, ip=ip,
                             user=user[1], outcome="success" if rule["id"] == "9701" else "failure",
                             raw=row["full_log"]))
        if "suricata" in rule.get("groups", []) and data.get("event_type") == "alert":
            if not (ip and all(data.get(k) for k in ("timestamp", "src_ip", "dest_ip", "proto", "alert"))):
                missing_network += 1
                continue
            event_time = timestamp(data["timestamp"])
            network_time_mismatches += event_time != timestamp(row["@timestamp"])
            network.append(dict(line=line, time=event_time, sensor=ip, src=data["src_ip"],
                                dst=data["dest_ip"], data=data))
    ambiguous = {host: sorted(ips) for host, ips in mapping.items() if len(ips) != 1}
    reverse = collections.defaultdict(set)
    for host, ips in mapping.items():
        for ip in ips:
            reverse[ip].add(host)
    if ambiguous or any(len(hosts) != 1 for hosts in reverse.values()):
        raise ValueError("Ambiguous host/IP mapping; inspect before joining")
    unique_auth = {}
    for item in auth:
        unique_auth.setdefault((item["host"], item["raw"]), item)
    history = collections.defaultdict(list)
    for item in sorted(unique_auth.values(), key=lambda a: (a["time"], a["line"])):
        history[item["ip"]].append(item)
    times = {ip: [a["time"] for a in items] for ip, items in history.items()}
    raw_refs = collections.defaultdict(list)
    for name in ("mail.log.1", "mail.log"):
        for line, text in enumerate((cache / name).read_text().splitlines(), 1):
            raw_refs[text].append(dict(member=FILES[name][1], line=line))
    coverage, days, traces = collections.Counter(), collections.defaultdict(collections.Counter), []
    covered_hosts, traced_days = collections.Counter(), set()
    for event in sorted(network, key=lambda a: (a["time"], a["line"])):
        day = event["time"].date().isoformat()
        days[day]["network"] += 1
        candidates = []
        for ip in {event["src"], event["dst"]}:  # Join actual endpoints, never the sensor alone.
            index = bisect.bisect_right(times.get(ip, []), event["time"] - dt.timedelta(seconds=1))
            if index:
                candidates.append(history[ip][index - 1])
        if not candidates:
            continue
        prior = max(candidates, key=lambda a: (a["time"], a["line"]))
        gap = (event["time"] - prior["time"]).total_seconds()
        coverage["any_earlier"] += 1
        days[day]["covered"] += 1
        covered_hosts[prior["host"]] += 1
        for seconds, label in ((3600, "within_1h"), (86400, "within_24h")):
            coverage[label] += gap <= seconds
        if day not in traced_days and gap <= 3600 and len(traces) < 3:
            traced_days.add(day)
            traces.append(dict(network_line=event["line"], network_time=event["time"].isoformat(),
                               src_ip=event["src"], dest_ip=event["dst"], sensor_ip=event["sensor"],
                               signature_id=event["data"]["alert"]["signature_id"],
                               auth_line=prior["line"], auth_time=prior["time"].isoformat(),
                               host=prior["host"], host_ip=prior["ip"], user=prior["user"],
                               outcome=prior["outcome"], gap_seconds=gap,
                               raw_auth_refs=raw_refs[prior["raw"]]))
    network_keys = {(a["sensor"], json.dumps(a["data"], sort_keys=True)) for a in network}
    mail_auth = [a for a in unique_auth.values() if a["host"] == "mail"]
    return dict(
        scenario="russellmitchell", sources=manifest,
        rule_selection={"auth": ["9701", "9705"], "network": "suricata group and data.event_type=alert"},
        scope=dict(alert_rows=len(rows), first=rows[0][1]["@timestamp"], last=rows[-1][1]["@timestamp"],
                   excludes="AMiner; other scenarios; all unalerted activity"),
        counts=dict(auth_rows=len(auth), unique_auth=len(unique_auth),
                    repeated_auth_notifications=len(auth)-len(unique_auth), network=len(network),
                    repeated_network_payloads=len(network)-len(network_keys),
                    duplicate_alert_ids=len(rows)-len({a["id"] for _, a in rows}),
                    missing_required_auth=missing_auth, missing_required_network=missing_network,
                    network_timestamp_disagreements=network_time_mismatches,
                    timestamp_inversions=sum(timestamp(a["@timestamp"]) > timestamp(b["@timestamp"])
                                             for (_, a), (_, b) in zip(rows, rows[1:])),
                    sensors_not_endpoints=sum(a["sensor"] not in (a["src"],a["dst"]) for a in network)),
        auth_locations=dict(locations), host_ip_mapping={k: sorted(v)[0] for k,v in sorted(mapping.items())},
        auth_by_host={host: dict(collections.Counter(a["outcome"] for a in items))
                      for host in sorted({a["host"] for a in unique_auth.values()})
                      for items in [[a for a in unique_auth.values() if a["host"] == host]]},
        host_scoped_accounts=len({(a["host"],a["user"]) for a in unique_auth.values()}),
        raw_mail_verification=dict(unique_auth=len(mail_auth),matched=sum(a["raw"] in raw_refs for a in mail_auth)),
        coverage=dict(denominator=len(network), rule="shared endpoint IP; auth timestamp + 1 second <= network timestamp",
                      **coverage, by_day={k:dict(v) for k,v in sorted(days.items())}, by_host=dict(covered_hosts)),
        traces=traces,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inspect(args.cache_dir, samples(args.cache_dir, args.download))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"counts":result["counts"], "coverage":result["coverage"], "traces":result["traces"]}, indent=2))
