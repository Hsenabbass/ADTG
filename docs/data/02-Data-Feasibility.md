# Milestone 02 — Data feasibility

**Updated:** 26 October 2026. **2.1:** Expanded inspection complete; ready for team review. **2.2:** Pending.

**Finding:** AIT provides raw activity logs and a smaller collection of detector notifications derived from those environments. We verified enough shared DNS/web history to justify a two-relation pilot. Whether it supports a trustworthy attack-detection evaluation still depends on label coverage and resources, to be checked in [2.2](https://github.com/Hsenabbass/ADTG/issues/16). Dataset selection remains open.

## Reading the data correctly

AIT starts with **eight simulated enterprise environments**, called scenarios. Scripted users perform ordinary work while planned attacks run; the systems produce logs and network traffic. The releases expose different views of that activity:

- **LDS: raw activity logs**, such as DNS queries, web requests and logins, plus packet captures in the original archives.
- **ADS: detector notifications** produced by Wazuh, Suricata and AMiner watching those environments. These are selected observations, not every underlying action.
- **NDS: network-flow tables** derived from packet captures, describing communications between endpoints.

The **2,655,821 records belong to ADS**, in a **96.20 MB ZIP**. The **6.44 GB** figure belongs to the **eight LDS no-pcap archives combined**; it is not a file containing those 2.6 million records. Raw log-line counts, detector-notification counts and graph-event counts are different.

### What are the three detector groups?

They identify **which monitoring tool produced a notification**, not whether it is normal or malicious, and not a train/validation/test split.

| Detector source | Notifications | What it watches and stores |
|---|---:|---|
| **Wazuh, excluding Suricata** | 2,293,628 | Host/application logs: for example, login outcomes or a security-rule match. Records include the host agent, rule, decoder, original log and timestamp. |
| **Suricata** | 306,635 | Network traffic: for example, a connection matching a signature or a protocol warning. Records include endpoints, protocol, signature and flow details. |
| **AMiner** | 55,558 | Log patterns: for example, a new message pattern or unusual frequency. Records include the detector component, relevant raw lines, source/detection times and log-resource paths. |

A notification can describe ordinary activity, a false alarm or attack-related activity. Several notifications can concern the same action. Calling them “alerts” or “warnings” does **not** make them confirmed attacks. The files also have different schemas: each scenario's `*_wazuh.json` contains Wazuh **and forwarded Suricata** records; `*_aminer.json` holds AMiner records. Separate extraction and deduplication are needed. See the [ADS release](https://zenodo.org/records/8263181) and [reproduced counts/examples](02-1-Dataset-Audit.json).

## 1. What is actually available?

Sizes below use decimal MB/GB. Archive size, unpacked bytes and event counts are different quantities; repeated files and dataset versions must not be added as independent observations.

| Release | Available scale and contents | What we verified |
|---|---|---|
| [AIT-ADS v1](https://zenodo.org/records/8263181) | **2,655,821 alerts:** 2,293,628 Wazuh, 306,635 Suricata, 55,558 AMiner. Eight scenarios; 16 JSON-lines files in a **96.20 MB ZIP**. `*_wazuh.json` includes both Wazuh and Suricata; `*_aminer.json` is separate. | Read the complete archive; all eight scenario counts reproduce the published totals. These are detector-selected observations, not all underlying activity. |
| [AIT-LDS V2.0](https://zenodo.org/records/5789064), also present in [V2.1](https://zenodo.org/records/19483937) | Eight enterprise testbeds, **4–6 simulated days each**. Original archives total **130.64 GB compressed**, including packet captures. | All eight original filenames, sizes and published MD5 checksums match between V2.0 and V2.1. The versions do not provide additional scenarios or longer histories. |
| AIT-LDS V2.1, `*_no-pcaps.zip` | Same eight scenario names; **6.44 GB compressed / 77.69 GB unpacked** from ZIP directories, including **74.13 GB under log paths**. This includes binary journals and monitoring records, not just modeling events. | Inventoried all eight archives, covering **22–36 host log directories per scenario**; read selected raw records in russellmitchell. Its sampled `mail.log` is byte-identical to the V2.0 copy. Other raw members were not systematically compared between versions. |
| [AIT-NDS v2](https://zenodo.org/records/13168643) | About **273.7 MB** of release files, principally eight netflow ZIPs generated from LDS V2.0 packet captures. Each scenario separates complete TCP, incomplete TCP and UDP flows. | Inspected the russellmitchell CSV headers/examples: endpoints/ports, times, duration, packet/byte statistics and annotations. **138/52/28 columns** respectively; full flow-row counts and joins were not measured. |

The [official ADS generation code](https://github.com/ait-aecid/alert-data-set/blob/ce927ddaeaa674f6909e1de676fa7dc293e393bd/README.md) identifies LDS V2.0 as its source. The matching original-archive checksums resolve the earlier version warning for those archives; no-pcap log/label alignment still needs care. NDS, EVE and ADS can describe the same traffic at different levels; their records are not independent datasets to concatenate blindly.

The earlier **14–39 GB** figures are the publisher's per-scenario unpacked estimates for the original releases, including packet captures. They were never event counts or the size of the small inspected subset.

**Inspection scope:** complete ADS; directory inventories for all eight no-pcap archives; selected raw files in one scenario; NDS schema examples. Full multi-GB raw archives and LANL were not downloaded. Exact source URLs, archive checksums, member hashes, counts and trace references are in the [expanded audit](02-1-Dataset-Audit.json).

## 2. Behaviors, graph relations and possible extensions

The eight rows below are **candidate behavior families**, not eight established relation types. Eight scenarios, three detector sources and graph relation types are separate concepts. A behavior family may yield more than one relation; the relation names below are **proposed graph mappings**. “Records verified” means actual records were read; file counts come from all eight archive inventories and include rotations, not independent sources.

| Data that exists | Candidate relation and actual fields | Potential use and remaining limit |
|---|---|---|
| **Authentication:** 172 nonempty `auth.log*` files; mail-login records also occur in mail logs. Records verified. | `AUTHENTICATES_TO`: host-scoped account → host. Time, account, service, outcome; SSH records also contain remote IP/port. Mail outcomes expose `user=<…>` in original text. | Initial auth/network option; later adds user context to web/network activity. Most sampled PAM sessions are cron/service activity, not human logins. The ADS selection is narrower than raw authentication. |
| **Network activity:** 64 nonempty Suricata `eve.json` files; NDS supplies TCP/UDP tables. EVE flow records and NDS examples verified. | `CONNECTS_TO`: host/address → host/address. Source/destination ports, protocol, flow start/end, packet/byte counts. ADS instead supports `NETWORK_ALERT`, with signature and severity. | Broader behavioral history than an alert queue. A completed flow's duration/totals are unavailable at its start; scoring time must reflect availability. Stats records are not interactions. |
| **DNS:** 16 nonempty `dnsmasq.log` files, two resolvers per scenario. Both russellmitchell logs read in full. | `QUERIES_DNS`: client address → domain. Recorded time, client IP, query name and type. | Strong candidate alongside web requests; third relation alongside authentication/network activity. Internal and upstream resolvers see different identities because of NAT. Repeated query records need a defined treatment. |
| **HTTP/web:** 379 nonempty files under Apache/nginx log paths, plus Horde logs. Four intranet access-log rotations verified. | `HTTP_REQUEST`: client address → web service/domain. Explicit-offset timestamp, method, path, status, bytes and user-agent. | A second initial relation with DNS; later adds application context. The inspected access logs do not establish a user identity for each request. Error/access logs are different records. |
| **VPN:** eight nonempty OpenVPN logs. One full log verified. | `VPN_SESSION`: VPN identity → gateway. Connection time, remote IP/port, certificate/common name and assigned tunnel IP. Sample: **66 initiations/assignments, three identities, five assigned addresses**. | A useful third relation linking remote access to subsequent activity. Session boundaries and time-valid address mappings are needed. Common names are not automatically mail/OS usernames; gateway traffic does not identify an individual VPN user. |
| **Mail transport:** 181 nonempty Exim log files; records verified. | Potential `MAIL_DELIVERY`: sender account → recipient account. Queue ID, sender/recipient addresses, delivery action, host/IP and time. | Can connect login behavior to mail sending/delivery. Requires joining acceptance/delivery records by queue ID and resolving mail-domain accounts; that parser/join was not validated. |
| **Audit/admin activity:** 56 nonempty audit files; one full audit log verified. | Possible authentication/privilege-command relations using account, UID, PID, executable, command and audit time. | Adds local administrative context. The inspected file is mostly credentials/sessions; only four `SYSCALL` records and no `EXECVE`/`PATH` records. A complete process/file provenance graph is **not established**. |
| **File-share operations:** Samba deployment configuration exists. | Potential account/process → file `READS`/`WRITES`. | No standalone Samba access-log files were found under the eight archives' log paths. Journals and SMB network traffic may contain evidence, but user/file-operation reconstruction is **unverified**. |

### How the logs become a temporal graph

For example, a DNS record becomes `client → QUERIES_DNS → domain`, and a web request becomes `client → HTTP_REQUEST → web service/domain`, each with its recorded time and attributes. Shared client/domain identities connect the two relation histories. A raw line may need parsing or joining with other lines before it becomes an event; the releases do not supply one ready-made graph table.

Sort extracted events by time and score each event using only information available before it. History length, equal-timestamp handling and availability rules remain decisions for milestone 03. Preserve original timestamps/offsets and source references; the recording dates are not the release dates.

Node identities must be scoped by scenario. Keep accounts, hosts/addresses, domains/services and VPN identities distinct until a mapping is verified. A provisional event carries `event_id, src, dst, relation, event_time, available_time, attributes, provenance`; availability may remain unknown. Success/failure, detector names and reverse edges do not automatically create independent behavior relations.

## 3. What do the broader checks show?

### Authentication plus network alerts: uneven coverage

We inspected **all eight ADS scenarios**, not an extrapolated sample. Dovecot rules `9701/9705` yield **277,958 notifications / 92,663 distinct `(hostname, full_log)` observations**, deduplicated within each scenario. Direct publickey/password SSH accepted/failed-message parsing yields only **46** distinct ADS observations; this is not a count of all raw SSH activity.

For each Suricata observation, join either actual endpoint IP to earlier mail-login history. Require **login time + 1 second ≤ alert time** because login timestamps have second precision. Do not join solely through the sensor address or infer NAT aliases.

| Scenario | All ADS alerts | Suricata observations | Distinct mail outcomes | With earlier mail context |
|---|---:|---:|---:|---:|
| fox | 473,104 | 11,084 | 9,381 | 6 (**0.05%**) |
| harrison | 593,948 | 67,384 | 10,782 | 5,667 (**8.41%**) |
| russellmitchell | 45,544 | 9,186 | 4,844 | 2,075 (**22.59%**) |
| santos | 130,779 | 44,112 | 9,881 | 3,752 (**8.51%**) |
| shaw | 70,782 | 16,692 | 9,438 | 0 (**0%**) |
| wardbeck | 91,257 | 24,510 | 10,835 | 1,795 (**7.32%**) |
| wheeler | 616,161 | 68,629 | 15,291 | 27,446 (**39.99%**) |
| wilson | 634,246 | 65,038 | 22,211 | 41,642 (**64.03%**) |

All these mail-history joins use the internal `mail` host. More alerts do not fix that concentration. This pair remains an alert-triage candidate, but is a weak basis for claiming broad cross-relation coverage. The [original narrow checks](02-1-Sample-Checks.json) remain valid only for their stated subset.

### Raw DNS plus web requests: a stronger observed link

In russellmitchell, restricting DNS records to **21–24 January 2022** gives **81,277 internal-resolver query records from 15 client addresses**, and **60,898 upstream query records from 11**. These are log-record counts, not deduplicated independent actions. The upstream prefix starts before the simulation; using it alone would misrepresent the study data.

Across all four nonempty intranet access-log rotations, **11,130 complete requests from six client addresses** are parsed. Another **54/11,184 lines** have no complete request or do not match that request format and are excluded from this diagnostic. **11,006/11,130 (98.89%)** have an earlier query by the same client for the same intranet domain; **10,629 (95.50%)** have one within an hour. These diagnostics use recorded UTC alignment and a one-second ordering guard; clock synchronization was not independently measured.

Three examples for `intranet.smith.russellmitchell.com`, all on 21 January:

| Client | DNS time / internal `dnsmasq.log` line | HTTP time / intranet `access.log.4` line |
|---|---|---|
| `10.143.3.65` | 05:55:17 / **11,877** | 05:55:22 / **1** |
| `10.143.2.4` | 05:55:22 / **12,165** | 05:55:27 / **8** |
| `172.19.131.174` | 07:25:23 / **17,999** | 07:25:28 / **50** |

Each HTTP event is `GET /`, status 200, five seconds after the recorded query. This verifies usable shared history across several client addresses. It does **not** establish anomaly-detection benefit, attack coverage, or equivalent coverage for every service/scenario. Browsers may cache DNS, and one page produces many requests.

## 4. Labels, training and trustworthy evaluation

**Self-supervision removes the need for attack labels during model fitting; it does not establish attack-detection accuracy without ground truth.** An unusual event is not necessarily malicious, and a detector's severity, signature or attack-technique tag is not a verified attack label.

### Which annotations exist?

| Source | What is available | What it does not establish yet |
|---|---|---|
| [ADS `labels.csv`](https://zenodo.org/records/8263181/files/labels.csv?download=1) | Separate attack-phase intervals with columns `scenario, attack, start, end`. The notification JSON has no ready uniform binary normal/attack target. | An attack interval does not make every concurrent notification malicious; ordinary work continues during attacks. |
| [LDS annotation files](https://zenodo.org/records/5789064) | Attack annotations referring to original log files and line numbers, with labeling rules. The release protocol permits treating unannotated lines as normal. | We must verify coverage and alignment for our chosen event sources before adopting that convention. An unmatched extracted event is not automatically verified benign. |
| [NDS annotations](https://zenodo.org/records/13168643) | CSVs include `label` and endpoint/role annotations. | Their meanings, coverage and mapping to our scored events still need checking. Attacker-role names must not leak into model features. |

The [official ADS analysis code](https://github.com/ait-aecid/alert-data-set/blob/ce927ddaeaa674f6909e1de676fa7dc293e393bd/analyze.py) contains optional event-labeling logic using LDS/NDS; its presence does not mean our event-to-label joins have been validated. We have **not measured the normal/attack proportions** for the candidate DNS/web population. Mostly normal activity with a smaller labeled attack subset is a suitable target, not a verified property of our extracted data.

### What would training, validation and testing use?

| Stage | Intended use | Role of labels |
|---|---|---|
| **Training** | Learn from observed events and preceding history. The hypothesis proposes comparing actual event/history pairings against constructed mismatches. | No attack labels are required for that objective. Mismatches supply a learning signal; they are not confirmed attacks. Observed training data can also contain attacks. |
| **Validation** | Use separate, later data to choose settings and assess the model before testing. | Reliable attack annotations help select for attack detection. Without them, proxy-task quality is weaker evidence and cannot show detection quality. |
| **Testing** | Freeze choices and score held-out future observed events using only permitted prior history. | Attack-detection metrics require reliable annotations at the evaluated unit. Success at detecting constructed mismatches alone does not demonstrate detection of real attacks. |

This describes the intended separation, not a finalized split or training protocol. In **2.2**, check whether annotations can be attached reliably to the selected event relations and whether their coverage supports evaluation. If they cannot, synthetic sensitivity tests remain possible, but do not provide independently validated real attack-detection performance. Final split/history rules and metrics belong to milestone 03.

## 5. Which route is useful for our project?

- **Two-relation AIT pilot:** consider `QUERIES_DNS` + `HTTP_REQUEST` first, subject to 2.2's event-label checks. Their client/domain correspondence is directly verified. Alternatively, use raw authentication + raw network activity/NDS if user behavior is central; its coverage must be measured rather than borrowing the alert-only result.
- **Extend to three or more relations:** add `VPN_SESSION`, then authentication and/or network flows. Use verified gateway/tunnel mappings and account/service mappings. Mail delivery is another supported source with a proposed parser. Do not presume a complete login → VPN → request chain for each user.
- **Larger authentication-centered alternative:** [LANL's multi-source release](https://csr.lanl.gov/data/cyber1/) reports **1,648,275,307 total events across sources**, 58 days and about 12 GB compressed. It provides authentication, process start/stop, DNS and network-flow records, with consistent de-identified users/computers across files. Red-team records are a label source, not a fifth behavior relation. This gives a credible auth + flow starting pair and process/DNS extensions. It has one-second timestamps, missing fields and restricted authentication compromise labels; AIT-style HTTP/VPN/file-operation streams are not listed. Only its official schemas/examples were reviewed here; sample joins and processing costs remain unmeasured.

**Sufficiency:** AIT's volume and verified DNS/web links justify a pilot, not a claim that the final study is already feasible. Eight short simulated scenarios are limited independent evidence despite many records. LANL offers much larger real-enterprise scope if authentication remains the focus. Choose in 2.2 using label usefulness, achievable history joins and resources.

## 6. What remains unavailable or unverified?

AIT is a simulated testbed collection, not production SOC evidence or months of history per environment. We have not established complete attack labels for every proposed relation, global user identity, all NAT/DHCP aliases, real-time observation latency, or complete process/file reconstruction. Inventory presence proves that files exist; it does not prove usable events or labels.

NDS includes annotation columns such as `role_cli`, `role_serv` and `label`—including attacker-role names. Treat these as evaluation/identity-audit metadata, not automatic model features. Completed-flow statistics and retrospective IDS outputs also need an availability policy. Source identifiers, repeated collector observations and synthetic naming can create shortcuts. These issues carry into 2.2/03; the [approved hypothesis](../research/01-2-Main-Hypothesis.md) and mechanism remain provisional.

## Reproduction and review

The [expanded audit](02-1-Dataset-Audit.json) is the evidence record; the [audit script](audit_ait_corpus.py) reproduces its corpus counts, inventory, DNS/web joins and schema checks using Python's standard library:

```sh
python3 docs/data/audit_ait_corpus.py --cache-dir /tmp/ait-audit --download --output /tmp/ait-audit/audit.json
```

It retrieves the compact ADS archive, raw-archive directories and selected raw members. Raw files stay outside Git. The [earlier script](inspect_ait_sample.py) reproduces the narrow mail example only. **Team review pending:** check the source/mapping tables, scenario counts, three DNS/web traces, label distinctions and the boundary between verified findings and proposed work before closing [2.1](https://github.com/Hsenabbass/ADTG/issues/15).
