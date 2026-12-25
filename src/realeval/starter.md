# Where the starter tasks come from

`starter.jsonl` holds 128 tasks. The passages are excerpts of the public technical documents below, copied in December 2026; markup was simplified and links were removed. The questions, answers and wrong answers were written for realeval. Each task names its document in `source`. realeval changes the passages to build traps: it adds lines and removes others.

| Documents | License |
|---|---|
| Kubernetes, © The Kubernetes Authors | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| GitHub Docs, © GitHub, Inc. | CC BY 4.0 |
| etcd, © etcd Authors | CC BY 4.0 |
| Go (go.dev), © The Go Authors | CC BY 4.0 |
| Docker, Prometheus, Alertmanager, OpenTelemetry specification, Envoy, Apache Kafka, uv | Apache 2.0 |
| nginx | BSD 2-Clause |
| PostgreSQL | PostgreSQL License |
| Node.js | MIT |
| SQLite | public domain |

The license texts and notices are in [starter.licenses.txt](starter.licenses.txt). None of these projects has endorsed realeval.

Software changes. The tasks test whether a model reads the text it is given; don't use them to learn what a tool does today.
